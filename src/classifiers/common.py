from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from ..processing.snapshot import PROJECT_ROOT

SEED = 42
N_BOOT = 1000
SCORE_DECIMALS = 4
CSV_ENCODING = "utf-8-sig"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"
TASKS_DIR = PROJECT_ROOT / "data" / "tasks"
RESULTS_DIR = PROJECT_ROOT / "results"
CONTENT = {"clickbait": ["title", "sapo"], "sentiment": ["text", "parent_text"], "incivility": ["text", "parent_text"]}
LABEL_VALUES = {"clickbait": ["0", "1"], "sentiment": ["neg", "neu", "pos"], "incivility": ["0", "1"]}


def task_dir(task: str) -> Path:
    if task not in CONTENT:
        raise ValueError(f"unknown task {task}; use one of {list(CONTENT)}")
    return TASKS_DIR / task


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see src/classifiers/data.py")
    return pd.read_csv(path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)


def load_dev(task: str) -> pd.DataFrame:
    return _read(task_dir(task) / "dev.csv")


def load_train(task: str) -> pd.DataFrame:
    return _read(task_dir(task) / "train.csv")


def corpus_path(task: str) -> Path:
    return task_dir(task) / "corpus.csv" if task == "clickbait" else TASKS_DIR / "comments_corpus.csv"


def load_corpus(task: str) -> pd.DataFrame:
    return _read(corpus_path(task))


def binary_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    y, score, pred = np.asarray(y).astype(int), np.asarray(score, float), np.asarray(pred).astype(int)
    one_class = len(np.unique(y)) < 2
    return {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "pr_auc": float("nan") if one_class else float(average_precision_score(y, score)),
        "roc_auc": float("nan") if one_class else float(roc_auc_score(y, score)),
        "predicted_positive_share": float(pred.mean()),
    }


def f1_metric(y, pred) -> float:
    return float(f1_score(y, pred, zero_division=0))


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=LABEL_VALUES["sentiment"], average="macro", zero_division=0))


def bootstrap_ci(y, score, pred, n: int = N_BOOT, seed: int = SEED) -> dict:
    y, score, pred = np.asarray(y).astype(int), np.asarray(score, float), np.asarray(pred).astype(int)
    rng = np.random.default_rng(seed)
    f1s, aps = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        f1s.append(f1_score(y[idx], pred[idx], zero_division=0))
        aps.append(average_precision_score(y[idx], score[idx]))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return {"f1_ci95": q(f1s), "pr_auc_ci95": q(aps)}


def evaluate_binary(y, score, pred) -> dict:
    m = binary_metrics(y, score, pred)
    m.update(bootstrap_ci(y, score, pred))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}


def f1_threshold(y, score) -> float:
    precision, recall, thresholds = precision_recall_curve(np.asarray(y).astype(int), np.asarray(score, float))
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)[:-1]
    best = thresholds[np.isclose(f1, f1.max(), rtol=0, atol=1e-12)]
    return float(min(best, key=lambda t: (abs(t - 0.5), t)))


def cross_fold_threshold(y, score, folds) -> tuple[np.ndarray, list]:
    y, score = np.asarray(y).astype(int), np.asarray(score, float)
    pred, thresholds = np.zeros(len(y), dtype=int), []
    for _, val in folds:
        rest = np.setdiff1d(np.arange(len(y)), val)
        t = f1_threshold(y[rest], score[rest])
        pred[val] = (score[val] >= t).astype(int)
        thresholds.append(round(t, 4))
    return pred, thresholds


def paired_bootstrap(y, pred_a, pred_b, metric, n: int = N_BOOT, seed: int = SEED) -> dict:
    y, a, b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
    return {"delta": round(float(metric(y, a) - metric(y, b)), 3),
            "ci95": [round(float(np.percentile(deltas, 2.5)), 3), round(float(np.percentile(deltas, 97.5)), 3)]}


def round_scores(values, decimals: int = SCORE_DECIMALS) -> np.ndarray:
    return np.round(np.asarray(values, float), decimals)


def dev_to_corpus_ids(task: str, keys: list[str] | None = None) -> pd.DataFrame:
    keys = keys or CONTENT[task]
    dev, corpus = load_dev(task), load_corpus(task)
    m = dev[["id", *keys, "label"]].merge(corpus[["id", *keys]].rename(columns={"id": "corpus_id"}),
                                          on=keys, how="left")
    missing = m.loc[m["corpus_id"].isna(), "id"]
    if len(missing):
        raise ValueError(f"{len(missing)} dev items not found in corpus.csv, e.g. dev ids {list(missing[:5])}")
    conflict = m.groupby("corpus_id")["label"].nunique()
    if (conflict > 1).any():
        raise ValueError(f"conflicting dev labels for corpus ids {list(conflict[conflict > 1].index[:5])}")
    return m[["id", "corpus_id", "label"]].reset_index(drop=True)


def hardware() -> dict:
    return {"platform": platform.platform(), "processor": platform.processor(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "python": platform.python_version()}


def run_info() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=PROJECT_ROOT, check=False).stdout.strip() or None
    except OSError:
        commit = None
    return {"data": "data/tasks", "seed": SEED, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": commit}


def write_results(name: str, payload: dict, tables: dict[str, pd.DataFrame]) -> Path:
    out = RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for fname, df in tables.items():
        df.to_csv(out / fname, index=False, encoding=CSV_ENCODING)
    return out


def prefer_ipv4() -> None:
    original = socket.getaddrinfo

    def ordered(*args, **kwargs):
        return sorted(original(*args, **kwargs), key=lambda a: a[0] != socket.AF_INET)

    socket.getaddrinfo = ordered
