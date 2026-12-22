from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from ..processing.snapshot import PROCESSED_DIR, PROJECT_ROOT
from .common import (CONTENT, CSV_ENCODING, LABEL_VALUES, RESULTS_DIR, SEED, binary_metrics, dev_to_corpus_ids,
                     evaluate_binary, f1_metric, load_dev, macro_f1, paired_bootstrap)

TASKS = list(CONTENT)
CLASSES = LABEL_VALUES["sentiment"]
PROBS = [f"p_{c}" for c in CLASSES]
ECE_BINS = 10
TRANSFORMER_DEV = {"clickbait": "server/dev_scores_phobert_vc_dev.csv", "incivility": "server/dev_scores_phobert_dev.csv",
                   "sentiment": "server/dev_scores_visobert_ft.csv"}
CLASSICAL_DEV = {"clickbait": "in_domain/dev_scores_hand_tfidf_lr_dev_oof.csv",
                 "incivility": "dev_scores_tfidf_lr_dev_comment_tf1.csv",
                 "sentiment": "dev_scores_tfidf_lr_text_oof.csv"}
MODEL_NAMES = {"clickbait": ("phobert", "hand_tfidf_lr"), "incivility": ("phobert", "tfidf_lr"),
               "sentiment": ("visobert", "tfidf_lr")}


def stratum(ids: pd.Series) -> pd.Series:
    prefix = ids.str.extract(r"^([A-Za-z]*)")[0]
    return prefix.map(lambda p: "random_p1" if p == "" else "random_p2" if p == "N" else f"stratum_{p}")


def corpus_meta(task: str, corpus_ids) -> pd.DataFrame:
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "category", "period"])
    a["article_id"] = a["article_id"].astype(str)
    a = a.set_index("article_id")
    ids = pd.Index([str(i) for i in corpus_ids])
    if task == "clickbait":
        out = pd.DataFrame(index=ids)
        out["article_id"] = ids
    else:
        c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "is_reply"])
        c = c.assign(comment_id=c["comment_id"].astype(str), article_id=c["article_id"].astype(str)).set_index("comment_id")
        out = c.reindex(ids)[["article_id", "is_reply"]]
    out["period"] = out["article_id"].map(a["period"])
    out["category"] = out["article_id"].map(a["category"])
    return out


def dev_meta(task: str) -> pd.DataFrame:
    dev = load_dev(task)
    m = dev_to_corpus_ids(task, ["title"] if task == "clickbait" else None)
    meta = corpus_meta(task, m["corpus_id"])
    m = pd.concat([m.reset_index(drop=True), meta.reset_index(drop=True).drop(columns="article_id")], axis=1)
    m = m.sort_values(["id", "period"]).drop_duplicates("id").set_index("id")
    out = dev[["id", "label"]].copy()
    for col in [c for c in ("period", "category", "is_reply") if c in m]:
        out[col] = out["id"].map(m[col])
    out["stratum"] = stratum(out["id"])
    out["random"] = out["stratum"].isin(["random_p1", "random_p2"])
    return out.reset_index(drop=True)


def read_scores(path: Path, ids) -> pd.DataFrame:
    s = pd.read_csv(path, dtype={"id": str, "pred": str}, encoding=CSV_ENCODING)
    if s["id"].duplicated().any() or set(s["id"]) != set(ids):
        raise ValueError(f"{path}: ids do not match")
    return s.set_index("id").loc[list(ids)].reset_index()


def calibration(y, p, bins: int = ECE_BINS) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        mask = which == b
        if not mask.any():
            continue
        gap = abs(p[mask].mean() - y[mask].mean())
        ece += mask.mean() * gap
        table.append({"bin": [round(edges[b], 2), round(edges[b + 1], 2)], "n": int(mask.sum()),
                      "mean_p": round(float(p[mask].mean()), 4), "share": round(float(y[mask].mean()), 4)})
    return {"mean_p": round(float(p.mean()), 4), "true_share": round(float(y.mean()), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4), "ece": round(float(ece), 4), "bins": table}


def calibration_multiclass(y_idx, probs, bins: int = ECE_BINS) -> dict:
    y_idx, probs = np.asarray(y_idx).astype(int), np.asarray(probs, float)
    onehot = np.eye(probs.shape[1])[y_idx]
    conf, correct = probs.max(1), (probs.argmax(1) == y_idx).astype(int)
    top = calibration(correct, conf, bins)
    return {"brier": round(float(np.mean(((probs - onehot) ** 2).sum(1))), 4), "ece_top_class": top["ece"],
            "mean_confidence": top["mean_p"], "accuracy": top["true_share"],
            "per_class": {c: {"mean_p": round(float(probs[:, k].mean()), 4), "true_share": round(float((y_idx == k).mean()), 4)}
                          for k, c in enumerate(CLASSES)}}


def binary_group(y, score, pred) -> dict:
    y = np.asarray(y).astype(int)
    out = {"n": int(len(y)), "positives": int(y.sum()), "label_positive_share": round(float(y.mean()), 3)}
    if len(np.unique(y)) == 2:
        out.update(evaluate_binary(y, score, pred))
    else:
        out.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in binary_metrics(y, score, pred).items()})
    return out


def sentiment_group(y, pred, n_boot: int = 1000) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(SEED)
    boot = [macro_f1(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return {"n": int(len(y)), "macro_f1": round(macro_f1(y, pred), 3),
            "macro_f1_ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            **{f"f1_{c}": round(float(f), 3) for c, f in
               zip(CLASSES, f1_score(y, pred, labels=CLASSES, average=None, zero_division=0))},
            "label_share": {c: round(float((y == c).mean()), 3) for c in CLASSES},
            "pred_share": {c: round(float((pred == c).mean()), 3) for c in CLASSES}}


def paired(y, a_pred, b_pred, a_score, b_score) -> dict:
    return {"f1": paired_bootstrap(y, a_pred, b_pred, f1_metric),
            "pr_auc": paired_bootstrap(y, a_score, b_score, average_precision_score)}


def final_threshold(task: str) -> float:
    final = json.loads((RESULTS_DIR / task / "final.json").read_text())
    if task == "incivility":
        return float(final["details"]["decision_threshold"])
    src = final.get("source_file")
    sidecar = (PROJECT_ROOT / src).with_suffix(".json") if src else None
    if sidecar and sidecar.exists():
        return float(json.loads(sidecar.read_text())["threshold_f1"])
    return float(final.get("threshold", 0.5))


def random_dev_share(task: str) -> float:
    meta = dev_meta(task)
    return float(meta.loc[meta["random"], "label"].astype(int).mean())
