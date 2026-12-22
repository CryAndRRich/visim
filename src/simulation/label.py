from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..classifiers.common import (CSV_ENCODING, RESULTS_DIR, dev_to_corpus_ids, load_corpus, load_dev, prefer_ipv4,
                                  run_info, task_dir)
from ..classifiers.finetune import predict_saved
from ..classifiers.transformer import free_memory, load_tokenizer, predict_proba, train_classifier
from ..processing.anonymize import generic_mentions
from ..processing.snapshot import PROCESSED_DIR
from .blind_checks import (CHECK, CHECK_KEY, CLASSES, DEFAULT_RUNS, EVAL_DIR, TYPES_KEY, TYPES_SHEET, check_sample,
                           check_score, types_sample, types_score)
from .prompts import GENERATED, SIM_DIR
from .thread_table import simulated_texts

SENTIMENT_MODEL = "5CD-AI/Vietnamese-Sentiment-visobert"
SEEDS = [42, 43, 44]
EPOCHS, LR, BATCH, MAX_LEN = 4, 2e-5, 16, 256
INCIVILITY_CONFIG = "tfidf_lr_dev_comment_tf1"
FINAL_CLICKBAIT = "hand_tfidf_lr"


def non_dev_agreement(task: str, ids: pd.Series, labels: np.ndarray) -> dict:
    old = pd.read_csv(task_dir(task) / "corpus_labels.csv", dtype=str, encoding=CSV_ENCODING)
    dev_ids = set(dev_to_corpus_ids(task)["corpus_id"].astype(str))
    new = pd.DataFrame({"id": ids.astype(str).to_numpy(), "new": np.asarray(labels).astype(str)})
    m = new.merge(old, on="id")
    m = m[~m["id"].isin(dev_ids)]
    return {"non_dev_comments": len(m), "agreement": round(float((m["new"] == m["label"]).mean()), 4)}


def incivility(runs: list[str], weights: str | None = None, skip_real: bool = False) -> dict:
    from ..classifiers import incivility as inc

    final_path = RESULTS_DIR / "incivility" / "final.json"
    final = json.loads(final_path.read_text()) if final_path.exists() else {}
    config = final.get("config", INCIVILITY_CONFIG)
    corpus = load_corpus("incivility")
    if weights:
        scorer = lambda frame: predict_saved(weights, frame["text"].tolist())[:, 1]
        info = {"weights": weights}
    else:
        if not config.startswith("tfidf_lr_dev_comment"):
            raise ValueError(f"final incivility model {config} is not a TF-IDF dev configuration; pass --weights")
        dev = load_dev("incivility")
        train, _ = inc.public_training(dev)
        fitted = inc.fit_tfidf(train, dev, "dev", False)
        scorer = lambda frame: inc.tfidf_scores(fitted, frame.assign(parent_text=""), False)
        info = dict(fitted[2])
    threshold = final.get("details", {}).get("decision_threshold") or info.get("threshold_f1", 0.5)
    report = {"config": config, **info, "decision_threshold": threshold}
    if not skip_real:
        real_score = scorer(corpus)
        real = corpus[["id"]].assign(label=(real_score >= threshold).astype(int), score=np.round(real_score, 4))
        real.to_csv(GENERATED / "real_incivility_scores.csv", index=False, encoding=CSV_ENCODING)
        report["reproduction"] = non_dev_agreement("incivility", real["id"], real["label"].to_numpy())
    for run in runs:
        sim = simulated_texts(run)
        score = scorer(sim)
        out = sim.drop(columns="text").assign(label=(score >= threshold).astype(int), score=np.round(score, 4))
        out.to_csv(Path(run) / "incivility_scores.csv", index=False, encoding=CSV_ENCODING)
        report[Path(run).name] = {"comments": len(out), "uncivil_share": round(float(out["label"].mean()), 4)}
    return report


def sentiment(runs: list[str], weights: str | None = None, skip_real: bool = False) -> dict:
    import torch
    from transformers import AutoConfig

    prefer_ipv4()
    tok = load_tokenizer(SENTIMENT_MODEL)
    id2label = AutoConfig.from_pretrained(SENTIMENT_MODEL).id2label
    head = [{v.lower(): k for k, v in id2label.items()}[c] for c in CLASSES]

    def predict(model, texts):
        return predict_proba(model, tok, [generic_mentions(t) for t in texts], MAX_LEN)[:, head]

    began = time.time()
    dev = load_dev("sentiment")
    y = dev["label"].map(CLASSES.index).to_numpy()
    corpus = load_corpus("sentiment")
    sims = {run: simulated_texts(run) for run in runs}
    real_p, sim_p = [], {run: [] for run in runs}
    seed_dirs = sorted(Path(weights).glob("seed*")) if weights else []
    if weights:
        if not skip_real:
            real_p.append(predict_saved(weights, corpus["text"].tolist()))
        for run, sim in sims.items():
            sim_p[run].append(predict_saved(weights, sim["text"].tolist()))
    for seed in ([] if weights else SEEDS):
        model = train_classifier(SENTIMENT_MODEL, tok, [generic_mentions(t) for t in dev["text"]],
                                 [head[k] for k in y], seed, EPOCHS, LR, BATCH, MAX_LEN)
        real_p.append(predict(model, corpus["text"].tolist()))
        for run, sim in sims.items():
            sim_p[run].append(predict(model, sim["text"].tolist()))
        del model
        free_memory()
        print(f"seed {seed} done, {time.time() - began:.0f} s", flush=True)

    def table(frame, probs):
        p = np.mean(probs, 0)
        out = frame.assign(label=[CLASSES[k] for k in p.argmax(1)])
        for k, c in enumerate(CLASSES):
            out[f"p_{c}"] = p[:, k].round(4)
        return out

    report = {"model": SENTIMENT_MODEL, "weights": weights, "seeds": [str(x) for x in (seed_dirs or SEEDS)],
              "epochs": EPOCHS, "lr": LR, "batch": BATCH,
              "max_len": MAX_LEN, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    if real_p:
        real = table(corpus[["id"]], real_p)
        real.to_csv(GENERATED / "real_sentiment_scores.csv", index=False, encoding=CSV_ENCODING)
        report["reproduction"] = non_dev_agreement("sentiment", real["id"], real["label"].to_numpy())
    for run, sim in sims.items():
        out = table(sim.drop(columns="text"), sim_p[run])
        out.to_csv(Path(run) / "sentiment_scores.csv", index=False, encoding=CSV_ENCODING)
        report[Path(run).name] = {"comments": len(out), **out["label"].value_counts(normalize=True).round(4).to_dict()}
    report["minutes"] = round((time.time() - began) / 60, 1)
    return report


def titles(path: Path) -> dict:
    from ..classifiers import clickbait as cb

    dev, yd = cb.load_dev_y()
    xd = cb.text_of(dev, False)
    tuned = cb.tune_in_domain(FINAL_CLICKBAIT, xd, yd, None, None)
    model = cb.fit_in_domain(FINAL_CLICKBAIT, xd, yd, None, None, tuned["C"])
    new = pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title"])
    arts["article_id"] = arts["article_id"].astype(str)
    d = new.merge(arts.rename(columns={"title": "original"}), on="article_id", how="left")
    if d["original"].isna().any():
        raise ValueError(f"unknown article ids in {path}")
    for col, name in (("original", "score_original"), ("title", "score_rewritten")):
        d[name] = np.round(model.predict_proba(d[col].fillna("").astype(str))[:, 1], 4)
    d["lower"] = d["score_rewritten"] < d["score_original"]
    d["below_threshold"] = d["score_rewritten"] < tuned["threshold"]
    d.to_csv(path.with_name(path.stem + "_check.csv"), index=False, encoding=CSV_ENCODING)
    return {"model": FINAL_CLICKBAIT, "threshold": round(tuned["threshold"], 4), "titles": len(d),
            "lower_than_original": int(d["lower"].sum()), "below_threshold": int(d["below_threshold"].sum()),
            "higher_than_original": int((d["score_rewritten"] > d["score_original"]).sum()),
            "original_below_threshold": int((d["score_original"] < tuned["threshold"]).sum()),
            "mean_original": round(float(d["score_original"].mean()), 4),
            "mean_rewritten": round(float(d["score_rewritten"].mean()), 4)}


def write_report(task: str, report: dict) -> None:
    path = GENERATED / f"{task}_labels.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(report)
    path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Label simulated comments with the final classifiers")
    p.add_argument("task", choices=["incivility", "sentiment", "titles", "check-sample", "check-score",
                                    "types-sample", "types-score"])
    p.add_argument("--titles", default=str(SIM_DIR / "rewritten_neutral.csv"), help="for `titles`")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="run folders holding threads.jsonl")
    p.add_argument("--weights", help="folder with seed*/ models from src.classifiers.finetune (GPU server)")
    p.add_argument("--skip-real", action="store_true", help="label the runs only; keep the real-comment scores")
    p.add_argument("--n", type=int, default=200, help="for the samples: comments per side")
    p.add_argument("--sheet", help="sheet CSV (check: data/simulation/label_check.csv, types: "
                                   "data/simulation/comment_types.csv)")
    p.add_argument("--key", help="key CSV (check: data/simulation/label_check_key.csv, types: "
                                 "data/simulation/comment_types_key.csv)")
    a = p.parse_args(argv)
    if a.task == "titles":
        print(json.dumps(titles(Path(a.titles)), indent=2, ensure_ascii=False))
        return 0
    if a.task in ("check-sample", "types-sample"):
        try:
            if a.task == "check-sample":
                sheet_path, key_path = Path(a.sheet or CHECK), Path(a.key or CHECK_KEY)
                sheet = check_sample(a.n, a.runs[0], sheet_path, key_path)
            else:
                sheet_path, key_path = Path(a.sheet or TYPES_SHEET), Path(a.key or TYPES_KEY)
                sheet = types_sample(a.n, a.runs[0], sheet_path, key_path)
        except FileExistsError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"wrote {sheet_path} ({len(sheet)} rows; key {key_path}); label it blind")
        return 0
    if a.task == "check-score":
        sheet_path = Path(a.sheet or CHECK)
        out = None if sheet_path == CHECK else EVAL_DIR / f"label_check_{sheet_path.stem}.json"
        print(json.dumps(check_score(a.runs[0], sheet_path, Path(a.key or CHECK_KEY), out), indent=2,
                         ensure_ascii=False))
        return 0
    if a.task == "types-score":
        _, summary = types_score(Path(a.sheet or TYPES_SHEET), Path(a.key or TYPES_KEY))
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
        return 0
    report = {**run_info(), **(incivility(a.runs, a.weights, a.skip_real) if a.task == "incivility"
                                else sentiment(a.runs, a.weights, a.skip_real))}
    write_report(a.task, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
