"""Annotation sheets for the held-out test sets and the dev extensions, and test-set scoring.

The three dev sets were drawn from the first collection period and corrected with the help of the models, and
every score so far is a cross-validation on dev. A random sample of the second collection period, labelled blind
and never used to choose a model, gives an honest estimate and shows how the models carry over to later news.
Labels are written by an annotator who sees only the sheet and the annotation guide (no model score, no
dev label, no selection reason).

    python -m src.classifiers.annotate test-sample <task> [--n N]
        data/tasks/<task>/test.csv: id (corpus id), content columns, empty label; a random sample of the items of
        period p2 that are not in dev (seed 42). Refuses to overwrite a file that already has labels.
    python -m src.classifiers.annotate test-score <task> [--scores FILE ...]
        scores the final labels (corpus_labels.csv, model labels: test items are never in dev) and any corpus
        score files (id + score / pred, or p_neg, p_neu, p_pos) on test.csv, with 95% bootstrap intervals and a
        paired bootstrap of the first two sources; writes results/<task>/test.json and test_scores.csv
    python -m src.classifiers.annotate extend-sample <task> --n-random N --n-focus M
        data/tasks/<task>/extend.csv (id, content columns, empty label) and extend_key.csv (id, corpus_id,
        stratum): N random items of period p2 (ids N001...) and M items the current model is least sure about or,
        for clickbait, scores highest (ids U001...), outside dev and test.csv; rows shuffled.
    python -m src.classifiers.annotate extend-merge <task>
        appends the labelled extend.csv rows to dev.csv (after which the ladder and `final` use them).

Default sizes (TEST_SIZE) follow the expected positive rates: clickbait 400 headlines, sentiment 400 comments,
incivility 800 comments.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from ..processing.snapshot import PROCESSED_DIR
from .common import (CONTENT, CSV_ENCODING, LABEL_VALUES, N_BOOT, RESULTS_DIR, SEED, binary_metrics, load_corpus,
                     load_dev, paired_bootstrap, run_info, task_dir)

TEST_SIZE = {"clickbait": 400, "sentiment": 400, "incivility": 800}
CLASSES = LABEL_VALUES["sentiment"]


def item_period(task: str, corpus: pd.DataFrame) -> pd.Series:
    """Collection period of each corpus item (via its article)."""
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "period"])
    period = a.assign(article_id=a["article_id"].astype(str)).set_index("article_id")["period"]
    if task == "clickbait":
        return corpus["id"].map(period)
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id"])
    art = c.assign(comment_id=c["comment_id"].astype(str), article_id=c["article_id"].astype(str)
                   ).set_index("comment_id")["article_id"]
    return corpus["id"].map(art).map(period)


def dev_corpus_ids(task: str, corpus: pd.DataFrame) -> set:
    keys = CONTENT[task]
    dev = load_dev(task)
    return set(dev[keys].merge(corpus[["id", *keys]], on=keys)["id"])


def has_labels(path) -> bool:
    if not path.exists():
        return False
    old = pd.read_csv(path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    return bool((old["label"].str.strip() != "").any())


def pool(task: str, period: str = "p2") -> pd.DataFrame:
    """Corpus items of `period` that are not in dev and not in test.csv."""
    corpus = load_corpus(task)
    keep = item_period(task, corpus).eq(period).to_numpy() & ~corpus["id"].isin(dev_corpus_ids(task, corpus)).to_numpy()
    test = task_dir(task) / "test.csv"
    if test.exists():
        keep &= ~corpus["id"].isin(set(pd.read_csv(test, dtype=str, encoding=CSV_ENCODING)["id"])).to_numpy()
    if task != "clickbait":
        keep &= corpus["text"].str.split().str.len().fillna(0).to_numpy() >= 1
    return corpus[keep].reset_index(drop=True)


def test_sample(task: str, n: int | None = None) -> pd.DataFrame:
    out = task_dir(task) / "test.csv"
    if has_labels(out):
        raise FileExistsError(f"{out} already has labels; delete it by hand to draw a new sample")
    if out.exists():
        out.unlink()
    p = pool(task)
    n = min(n or TEST_SIZE[task], len(p))
    sheet = p.sample(n=n, random_state=SEED)[["id", *CONTENT[task]]].assign(label="")
    sheet.to_csv(out, index=False, encoding=CSV_ENCODING)
    return sheet


def read_test(task: str) -> pd.DataFrame:
    t = pd.read_csv(task_dir(task) / "test.csv", dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    t["label"] = t["label"].str.strip()
    bad = t.loc[~t["label"].isin(LABEL_VALUES[task]), "id"]
    if len(bad):
        raise ValueError(f"{len(bad)} test rows without a valid label, e.g. ids {list(bad[:5])}")
    return t


def source_scores(task: str, path) -> pd.DataFrame:
    """id, pred (label string), score (P(1); for sentiment the probability columns p_neg, p_neu, p_pos)."""
    s = pd.read_csv(path, dtype={"id": str, "label": str, "pred": str}, encoding=CSV_ENCODING)
    if task == "sentiment":
        if {"p_neg", "p_neu", "p_pos"} <= set(s.columns):
            s["pred"] = np.array(CLASSES)[s[["p_neg", "p_neu", "p_pos"]].to_numpy(float).argmax(1)]
        elif "label" in s:
            s["pred"] = s["label"]
        return s
    if "pred" not in s:
        s["pred"] = s["label"]
    s["pred"] = s["pred"].astype(float).astype(int).astype(str)
    return s


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0))


def metrics(task: str, y: np.ndarray, s: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    if task == "sentiment":
        pred = s["pred"].to_numpy()
        out = {"macro_f1": round(macro_f1(y, pred), 3), "macro_f1_ci95": ci([macro_f1(y[i], pred[i]) for i in idx]),
               **{f"f1_{c}": round(float(f), 3) for c, f in
                  zip(CLASSES, f1_score(y, pred, labels=CLASSES, average=None, zero_division=0))},
               "label_share": {c: round(float((y == c).mean()), 3) for c in CLASSES},
               "pred_share": {c: round(float((pred == c).mean()), 3) for c in CLASSES}}
        if "p_neg" in s:
            out["mean_p_neg"] = round(float(s["p_neg"].astype(float).mean()), 3)
        return out
    yy, score, pred = y.astype(int), s["score"].to_numpy(float), s["pred"].astype(int).to_numpy()
    m = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in binary_metrics(yy, score, pred).items()}
    ok = [i for i in idx if yy[i].sum() > 0]
    m["f1_ci95"] = ci([f1_score(yy[i], pred[i], zero_division=0) for i in ok])
    m["pr_auc_ci95"] = ci([average_precision_score(yy[i], score[i]) for i in ok])
    m["label_positive_share"] = round(float(yy.mean()), 3)
    m["positives"] = int(yy.sum())
    return m


def test_score(task: str, files: list[str] | None = None) -> dict:
    test = read_test(task)
    sources = {"final": task_dir(task) / "corpus_labels.csv"}
    sources.update({f: f for f in files or []})
    y = test["label"].to_numpy()
    result = {"task": task, "n": int(len(test)), **run_info(), "sources": {}}
    aligned = {}
    for name, path in sources.items():
        s = source_scores(task, path).set_index("id").reindex(test["id"])
        if s["pred"].isna().any():
            raise ValueError(f"{path}: {int(s['pred'].isna().sum())} test items have no score")
        aligned[name] = s.reset_index()
        result["sources"][str(name)] = metrics(task, y, aligned[name])
    names = list(aligned)
    if len(names) >= 2:
        a, b = aligned[names[0]], aligned[names[1]]
        if task == "sentiment":
            result["paired"] = {"metric": "macro_f1", "a": names[0], "b": str(names[1]),
                                **paired_bootstrap(y, a["pred"].to_numpy(), b["pred"].to_numpy(), macro_f1)}
        else:
            yy = y.astype(int)
            result["paired"] = {"a": names[0], "b": str(names[1]),
                                "f1": paired_bootstrap(yy, a["pred"].astype(int).to_numpy(),
                                                       b["pred"].astype(int).to_numpy(),
                                                       lambda t, p: f1_score(t, p, zero_division=0)),
                                "pr_auc": paired_bootstrap(yy, a["score"].to_numpy(float), b["score"].to_numpy(float),
                                                           average_precision_score)}
    out = RESULTS_DIR / task
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    rows = pd.concat([d.assign(source=str(k))[["source", "id", "pred"] + [c for c in ("score", "p_neg", "p_neu", "p_pos")
                                                                            if c in d]]
                      for k, d in aligned.items()], ignore_index=True)
    rows.merge(test[["id", "label"]], on="id").to_csv(out / "test_scores.csv", index=False, encoding=CSV_ENCODING)
    return result


def focus_items(task: str, p: pd.DataFrame, n: int) -> pd.DataFrame:
    """Items the current model is least sure about (incivility, sentiment) or, for clickbait, half the highest
    scores (to add positives) and half the closest to the decision threshold."""
    lab = pd.read_csv(task_dir(task) / "corpus_labels.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    s = p.merge(lab, on="id", how="left")
    if task == "sentiment":
        probs = s[["p_neg", "p_neu", "p_pos"]].to_numpy(float)
        top2 = np.sort(probs, 1)[:, -2:]
        s["margin"] = top2[:, 1] - top2[:, 0]
        return s.nsmallest(n, "margin")
    final = json.loads((RESULTS_DIR / task / "final.json").read_text())
    threshold = final.get("threshold") or final.get("details", {}).get("decision_threshold", 0.5)
    s["gap"] = (s["score"].astype(float) - float(threshold)).abs()
    if task == "clickbait":
        high = s.nlargest(n // 2, "score")
        return pd.concat([high, s.drop(high.index).nsmallest(n - len(high), "gap")])
    return s.nsmallest(n, "gap")


def extend_sample(task: str, n_random: int, n_focus: int) -> pd.DataFrame:
    path, key = task_dir(task) / "extend.csv", task_dir(task) / "extend_key.csv"
    if has_labels(path):
        raise FileExistsError(f"{path} already has labels; merge it (extend-merge) or delete it by hand")
    p = pool(task)
    rnd = p.sample(n=min(n_random, len(p)), random_state=SEED)
    focus = focus_items(task, p.drop(rnd.index), n_focus)
    rows = pd.concat([rnd.assign(stratum="random", id_new=[f"N{i:03d}" for i in range(1, len(rnd) + 1)]),
                      focus[p.columns].assign(stratum="focus",
                                              id_new=[f"U{i:03d}" for i in range(1, len(focus) + 1)])])
    rows = rows.sample(frac=1, random_state=SEED + 1)
    used = set(load_dev(task)["id"])
    if used & set(rows["id_new"]):
        raise ValueError("dev.csv already has N... or U... ids; extend once per task")
    rows[["id_new", "id", "stratum"]].rename(columns={"id_new": "id", "id": "corpus_id"}).to_csv(
        key, index=False, encoding=CSV_ENCODING)
    sheet = rows[["id_new", *CONTENT[task]]].rename(columns={"id_new": "id"}).assign(label="")
    sheet.to_csv(path, index=False, encoding=CSV_ENCODING)
    return sheet


def extend_merge(task: str) -> dict:
    path = task_dir(task) / "extend.csv"
    sheet = pd.read_csv(path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    sheet["label"] = sheet["label"].str.strip()
    bad = sheet.loc[~sheet["label"].isin(LABEL_VALUES[task]), "id"]
    if len(bad):
        raise ValueError(f"{len(bad)} rows without a valid label, e.g. {list(bad[:5])}")
    dev = load_dev(task)
    if set(dev["id"]) & set(sheet["id"]):
        raise ValueError("extend.csv ids are already in dev.csv")
    merged = pd.concat([dev, sheet[dev.columns]], ignore_index=True)
    merged.to_csv(task_dir(task) / "dev.csv", index=False, encoding=CSV_ENCODING)
    return {"task": task, "added": int(len(sheet)), "dev_rows": int(len(merged)),
            "added_label_share": sheet["label"].value_counts(normalize=True).round(3).to_dict()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Held-out test sets and dev extensions")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("test-sample")
    s.add_argument("task", choices=list(CONTENT))
    s.add_argument("--n", type=int)
    s = sub.add_parser("test-score")
    s.add_argument("task", choices=list(CONTENT))
    s.add_argument("--scores", nargs="*", default=[], help="extra corpus score files to compare with the final labels")
    s = sub.add_parser("extend-sample")
    s.add_argument("task", choices=list(CONTENT))
    s.add_argument("--n-random", type=int, default=300)
    s.add_argument("--n-focus", type=int, default=300)
    s = sub.add_parser("extend-merge")
    s.add_argument("task", choices=list(CONTENT))
    a = p.parse_args(argv)
    try:
        if a.command == "test-sample":
            sheet = test_sample(a.task, a.n)
            print(f"wrote {task_dir(a.task) / 'test.csv'} ({len(sheet)} rows); label it blind")
        elif a.command == "test-score":
            print(json.dumps(test_score(a.task, a.scores), indent=2, ensure_ascii=False, default=str))
        elif a.command == "extend-sample":
            sheet = extend_sample(a.task, a.n_random, a.n_focus)
            print(f"wrote {task_dir(a.task) / 'extend.csv'} ({len(sheet)} rows); label it blind")
        else:
            print(json.dumps(extend_merge(a.task), indent=2))
    except FileExistsError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
