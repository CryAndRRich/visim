from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from ..processing.snapshot import PROJECT_ROOT
from .common import (CSV_ENCODING, N_BOOT, RESULTS_DIR, SEED, dev_to_corpus_ids, load_corpus, load_dev,
                     paired_bootstrap, round_scores, run_info, task_dir, write_results)
from .sentiment_models import CLASSES, index_macro_f1, sopmi_oof, tfidf_fit, tfidf_oof, visobert_proba

TASK = "sentiment"
PROBA_COLS = [f"p_{c}" for c in CLASSES]
RESULT_DIR = RESULTS_DIR / TASK
KAGGLE_RESULT_DIR = RESULT_DIR / "kaggle"
CJK_RE = re.compile(r"[一-鿿]")


def load_dev_xy() -> tuple[pd.DataFrame, np.ndarray]:
    dev = load_dev(TASK)
    bad = set(dev["label"]) - set(CLASSES)
    if bad:
        raise ValueError(f"unexpected labels in dev.csv: {bad}")
    return dev, dev["label"].map(CLASSES.index).to_numpy()


def dev_labels_sha() -> str:
    dev = load_dev(TASK)
    return hashlib.sha256("\n".join(dev["id"] + "," + dev["label"]).encode()).hexdigest()[:12]


def find_scores(name: str) -> Path:
    for f in (Path(name), RESULT_DIR / name, KAGGLE_RESULT_DIR / name):
        if f.is_file():
            return f
    raise FileNotFoundError(f"{name} not found in {RESULT_DIR} or {KAGGLE_RESULT_DIR}")


def read_scores(f: Path, ids) -> pd.DataFrame:
    s = pd.read_csv(f, dtype={"id": str}, encoding=CSV_ENCODING)
    if len(s) != len(ids) or set(s["id"]) != set(ids):
        raise ValueError(f"{f.name}: item ids do not match")
    return s.set_index("id").loc[list(ids)].reset_index()


def evaluate(y: np.ndarray, proba: np.ndarray, is_reply: np.ndarray | None = None) -> dict:
    pred = proba.argmax(1)
    f1s = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    rng = np.random.default_rng(SEED)
    boot = [index_macro_f1(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))]
    out = {
        "macro_f1": round(index_macro_f1(y, pred), 3),
        "macro_f1_ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        **{f"f1_{c}": round(float(f), 3) for c, f in zip(CLASSES, f1s)},
        "accuracy": round(float(accuracy_score(y, pred)), 3),
        **{f"pred_share_{c}": round(float((pred == k).mean()), 3) for k, c in enumerate(CLASSES)},
    }
    if is_reply is not None:
        out["macro_f1_top_level"] = round(index_macro_f1(y[~is_reply], pred[~is_reply]), 3)
        out["macro_f1_reply"] = round(index_macro_f1(y[is_reply], pred[is_reply]), 3)
    out["confusion"] = confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()
    return out


def scores_frame(ids, proba: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"id": list(ids), "pred": [CLASSES[k] for k in proba.argmax(1)]})
    for k, col in enumerate(PROBA_COLS):
        df[col] = round_scores(proba[:, k])
    return df


def proba_of(scores: pd.DataFrame) -> np.ndarray:
    return scores[PROBA_COLS].to_numpy(float)


def run(skip_visobert: bool = False) -> dict:
    dev, y = load_dev_xy()
    is_reply = (dev["parent_text"] != "").to_numpy()
    corpus = load_corpus(TASK)
    rows, per_config, extra = [], {}, {}

    def add(level, config, proba, train, inp, info=None):
        proba = round_scores(proba)
        r = {"level": level, "config": config, "train": train, "input": inp, **evaluate(y, proba, is_reply)}
        if info:
            r["info"] = info
        rows.append(r)
        per_config[f"dev_scores_{config}.csv"] = scores_frame(dev["id"], proba)
        print(f"  {config}: macro-F1 {r['macro_f1']} {r['macro_f1_ci95']}", flush=True)

    print("baselines", flush=True)
    majority = np.bincount(y, minlength=3).argmax()
    add("baseline", "majority", np.eye(3)[np.full(len(y), majority)], "-", "text")
    proba, info = sopmi_oof(dev, y, corpus)
    extra["sopmi"] = info
    add("baseline", "sopmi_oof", proba, "corpus (unlabelled) + dev thresholds (oof)", "text", info)

    print("classical (nested CV, a few minutes)", flush=True)
    for use_parent in (False, True):
        proba, chosen = tfidf_oof(dev, y, use_parent)
        inp = "text+parent" if use_parent else "text"
        add("classical", f"tfidf_lr_{'ctx' if use_parent else 'text'}_oof", proba, "dev (oof)", inp,
            {"params_per_fold": [{k: str(v) for k, v in p.items()} for p in chosen]})

    if not skip_visobert:
        print("pretrained ViSoBERT (no training)", flush=True)
        add("deep_learning", "visobert_pre_text", visobert_proba(dev["text"]), "none (pretrained)", "text")
        add("deep_learning", "visobert_pre_ctx", visobert_proba(dev["text"], dev["parent_text"]),
            "none (pretrained)", "text+parent")

    table = pd.DataFrame(rows)
    payload = {**run_info(), "task": TASK, "eval_set": "data/tasks/sentiment/dev.csv", "dev_labels_sha": dev_labels_sha(),
               "dev_n": int(len(y)), "dev_label_counts": dict(Counter(dev["label"])), "dev_reply_share": round(float(is_reply.mean()), 3),
               "corpus_n": int(len(corpus)), "corpus_reply_share": round(float((corpus["parent_text"] != "").mean()), 3),
               "extra": extra, "results": table.to_dict(orient="records")}
    write_results(TASK, payload, {"ladder.csv": table.drop(columns=["confusion", "info"], errors="ignore"), **per_config})
    return payload


def collect() -> pd.DataFrame:
    dev, y = load_dev_xy()
    is_reply = (dev["parent_text"] != "").to_numpy()
    sha = dev_labels_sha()
    local_meta = {}
    if (RESULT_DIR / "metrics.json").exists():
        m = json.loads((RESULT_DIR / "metrics.json").read_text(encoding="utf-8"))
        local_meta = {r["config"]: (r["level"], m.get("dev_labels_sha")) for r in m["results"]}
    rows = []
    files = sorted(RESULT_DIR.glob("dev_scores_*.csv")) + sorted(KAGGLE_RESULT_DIR.glob("dev_scores_*.csv"))
    for f in files:
        s = read_scores(f, dev["id"])
        config = f.stem[len("dev_scores_"):]
        level, trained_sha = local_meta.get(config, ("llm" if config.startswith("qwen") else "deep_learning", None))
        rows.append({"level": level, "config": config, "source": f.parent.name,
                     "trained_on": "-" if not config.endswith("oof") else (trained_sha or "see notebook"),
                     **evaluate(y, proba_of(s), is_reply)})
    full = pd.DataFrame(rows)
    full.insert(0, "dev_labels_sha", sha)
    full.to_csv(RESULT_DIR / "ladder_full.csv", index=False, encoding=CSV_ENCODING)
    return full


def cot_language_check() -> dict:
    out = {}
    for f in sorted(KAGGLE_RESULT_DIR.glob("*_cot_outputs.jsonl")):
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        out[f.name] = {"n": len(rows), "with_chinese": sum(bool(CJK_RE.search(r["output"] or "")) for r in rows)}
    return out


def compare(a: str, b: str) -> dict:
    dev, y = load_dev_xy()
    pred = {c: proba_of(read_scores(find_scores(f"dev_scores_{c}.csv"), dev["id"])).argmax(1) for c in (a, b)}
    return {"a": a, "b": b, "dev_labels_sha": dev_labels_sha(), "n": int(len(y)),
            "macro_f1_a": round(index_macro_f1(y, pred[a]), 3), "macro_f1_b": round(index_macro_f1(y, pred[b]), 3),
            "delta_macro_f1": paired_bootstrap(y, pred[a], pred[b], index_macro_f1)}


LOCAL_CONFIGS = ["visobert_pre_text", "visobert_pre_ctx", "tfidf_lr_text_oof", "tfidf_lr_ctx_oof"]


def corpus_scores(config: str) -> Path:
    if config not in LOCAL_CONFIGS:
        raise ValueError(f"unknown config {config}; use one of {LOCAL_CONFIGS}")
    corpus = load_corpus(TASK)
    use_parent = "_ctx" in config
    if config.startswith("visobert_pre"):
        proba = visobert_proba(corpus["text"], corpus["parent_text"] if use_parent else None)
    else:
        dev, y = load_dev_xy()
        model, _ = tfidf_fit(dev[["text", "parent_text"]], y, use_parent)
        proba = model.predict_proba(corpus[["text", "parent_text"]])
    out = RESULT_DIR / f"corpus_scores_{config.removesuffix('_oof')}.csv"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    scores_frame(corpus["id"], proba).to_csv(out, index=False, encoding=CSV_ENCODING)
    return out


def final(scores_file: Path) -> dict:
    corpus = load_corpus(TASK)
    p = proba_of(read_scores(scores_file, corpus["id"]))
    k = pd.Series(p.argmax(1), index=corpus["id"])
    dev = dev_to_corpus_ids(TASK).set_index("corpus_id")["label"].map(CLASSES.index)
    n_overridden = int((k.loc[dev.index] != dev).sum())
    k.loc[dev.index] = dev
    k = k.to_numpy()
    labels = np.array(CLASSES)[k]
    out = pd.DataFrame({"id": corpus["id"], "label": labels, "score": round_scores(p[np.arange(len(k)), k])})
    for j, col in enumerate(PROBA_COLS):
        out[col] = round_scores(p[:, j])
    path = task_dir(TASK) / "corpus_labels.csv"
    out.to_csv(path, index=False, encoding=CSV_ENCODING)
    agreement = {}
    for f in sorted(RESULT_DIR.glob("corpus_scores_*.csv")) + sorted(KAGGLE_RESULT_DIR.glob("corpus_scores_*.csv")):
        if f.resolve() != scores_file.resolve():
            other = np.array(CLASSES)[proba_of(read_scores(f, corpus["id"])).argmax(1)]
            agreement[f.stem[len("corpus_scores_"):]] = round(float((other == labels).mean()), 3)
    shown = str(path.relative_to(PROJECT_ROOT)) if PROJECT_ROOT in path.parents else str(path)
    summary = {**run_info(), "task": TASK, "file": shown, "scores_file": str(scores_file), "n": int(len(out)),
               "dev_items": int(len(load_dev(TASK))), "corpus_rows_with_dev_label": int(len(dev)),
               "dev_label_differs_from_model": n_overridden,
               "label_share": out["label"].value_counts(normalize=True).round(3).to_dict(),
               "label_agreement_with": agreement}
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "final.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Sentiment classifiers on the dev set and final corpus labels")
    sub = parser.add_subparsers(dest="action")
    p = sub.add_parser("ladder", help="run the local model levels on dev")
    p.add_argument("--skip-visobert", action="store_true", help="skip the pretrained ViSoBERT (slowest level)")
    sub.add_parser("collect", help="re-score every saved dev_scores_*.csv (local and kaggle/) on the current labels")
    p = sub.add_parser("compare", help="paired bootstrap of macro-F1 between two configs (A - B)")
    p.add_argument("a", help="config name, e.g. visobert_ft_text_oof")
    p.add_argument("b", help="config name, e.g. tfidf_lr_text_oof")
    p = sub.add_parser("final", help="write data/tasks/sentiment/corpus_labels.csv")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("config", nargs="?", choices=LOCAL_CONFIGS, help="local model, scored on the corpus first")
    g.add_argument("--from-file", help="a corpus_scores_<name>.csv (e.g. from the Kaggle notebook)")
    args = parser.parse_args(argv)

    if args.action == "ladder":
        payload = run(args.skip_visobert)
        cols = ["level", "config", "input", "macro_f1", "macro_f1_ci95", "f1_neg", "f1_neu", "f1_pos",
                "macro_f1_top_level", "macro_f1_reply"]
        print("dev labels", payload["dev_labels_sha"])
        print(pd.DataFrame(payload["results"])[cols].to_string(index=False))
    elif args.action == "collect":
        cols = ["config", "source", "trained_on", "macro_f1", "macro_f1_ci95", "f1_neg", "f1_neu", "f1_pos",
                "macro_f1_top_level", "macro_f1_reply", "confusion"]
        full = collect()
        print("dev labels", full["dev_labels_sha"].iloc[0])
        print(full[cols].sort_values("macro_f1", ascending=False).to_string(index=False))
        cot = cot_language_check()
        if cot:
            print("CoT outputs with Chinese characters:", json.dumps(cot))
    elif args.action == "compare":
        print(json.dumps(compare(args.a, args.b), indent=2))
    elif args.action == "final":
        f = find_scores(args.from_file) if args.from_file else corpus_scores(args.config)
        print(json.dumps(final(f), indent=2, ensure_ascii=False))
    else:
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
