from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from .common import (RESULTS_DIR, SEED, binary_metrics, corpus_path, evaluate_binary, f1_threshold, load_train,
                     round_scores, task_dir)

TASK = "incivility"
DATA = task_dir(TASK)
RESULT = RESULTS_DIR / TASK
FOLDS = 5
C_VALUES = (0.25, 1.0, 4.0)
INPUT_FILES = ("train", "dev", "corpus")
KEYWORDS = re.compile(
    r"\b(?:đọc lại bài đi|có hiểu gì không|có đọc bài không|nói như đúng rồi|"
    r"ngậm miệng|câm miệng|bớt ảo tưởng|không có não|não cá vàng|"
    r"ngu như bò|ngu ngốc|đồ ngu|đồ điên|thằng ngu|con ngu|"
    r"súc vật|cầm thú|chó má|óc chó|óc lợn|mất dạy|vô học|"
    r"đồ dối trá|toàn bịa đặt|bịa chuyện|nói láo|đồ gian dối|"
    r"đéo|đếch|địt|đụ má|đĩ mẹ|đm|đcm|dm|dcm|vcl|vl|clgt)\b"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def public_training(dev: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    train = load_train(TASK)
    duplicate = train["text"].map(normalized).isin(set(dev["text"].map(normalized)))
    return train.loc[~duplicate].reset_index(drop=True), int(duplicate.sum())


def model_input(frame: pd.DataFrame, with_parent: bool) -> pd.Series:
    text = frame["text"].map(normalized)
    if with_parent:
        parent = frame["parent_text"].map(normalized)
        context = parent.map(lambda value: " ".join("parent_" + word for word in value.split()))
        text = (text + " " + context).str.rstrip()
    return text


def labels(frame: pd.DataFrame) -> np.ndarray:
    return frame["label"].to_numpy(dtype=int)


def feature_union() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])


def logistic(c: float) -> LogisticRegression:
    return LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=1000, random_state=SEED)


def fold_splits(y: np.ndarray):
    return StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(y, y)


def training_parts(train: pd.DataFrame, local: pd.DataFrame, source: str) -> pd.DataFrame:
    if source == "victsd":
        return train
    if source == "dev":
        return local
    return pd.concat([train, local], ignore_index=True)


def remove_held_out_parents(frame: pd.DataFrame, held_out: pd.DataFrame) -> pd.DataFrame:
    blocked = set(held_out["text"].map(normalized))
    mask = frame["parent_text"].map(normalized).isin(blocked)
    return frame.assign(parent_text=frame["parent_text"].mask(mask, ""))


def fit_tfidf(train: pd.DataFrame, local: pd.DataFrame, source: str, with_parent: bool):
    tuning = train if source == "victsd" else local
    y = labels(tuning)
    out_of_fold = np.empty((len(C_VALUES), len(y)))
    for fit, val in fold_splits(y):
        subset = tuning.iloc[fit]
        fit_frame = subset if source == "victsd" else training_parts(train, subset, source)
        val_frame = tuning.iloc[val]
        if with_parent and source != "victsd":
            fit_frame = remove_held_out_parents(fit_frame, val_frame)
        features = feature_union()
        x_fit = features.fit_transform(model_input(fit_frame, with_parent))
        x_val = features.transform(model_input(val_frame, with_parent))
        for index, c in enumerate(C_VALUES):
            model = logistic(c).fit(x_fit, labels(fit_frame))
            out_of_fold[index, val] = model.predict_proba(x_val)[:, 1]

    aps = [average_precision_score(y, score) for score in out_of_fold]
    best = int(np.argmax(aps))
    c = C_VALUES[best]
    threshold = f1_threshold(y, out_of_fold[best])
    fitted = training_parts(train, local, source)
    features = feature_union()
    model = logistic(c).fit(features.fit_transform(model_input(fitted, with_parent)), labels(fitted))
    return features, model, {"C": c, "threshold_f1": threshold, "inner_pr_auc": float(aps[best])}


def tfidf_scores(fitted, frame: pd.DataFrame, with_parent: bool) -> np.ndarray:
    features, model, _ = fitted
    return model.predict_proba(features.transform(model_input(frame, with_parent)))[:, 1]


def evaluate_tfidf(train: pd.DataFrame, dev: pd.DataFrame, source: str, with_parent: bool):
    if source == "victsd":
        fitted = fit_tfidf(train, dev.iloc[:0], source, with_parent)
        score = tfidf_scores(fitted, dev, with_parent)
        return score, (score >= fitted[2]["threshold_f1"]).astype(int), [fitted[2]]

    score = np.empty(len(dev))
    tuned_pred = np.empty(len(dev), dtype=int)
    parameters = []
    for fit, val in fold_splits(labels(dev)):
        fit_frame, val_frame = dev.iloc[fit], dev.iloc[val]
        if with_parent:
            fit_frame = remove_held_out_parents(fit_frame, val_frame)
        fitted = fit_tfidf(train, fit_frame, source, with_parent)
        score[val] = tfidf_scores(fitted, val_frame, with_parent)
        tuned_pred[val] = score[val] >= fitted[2]["threshold_f1"]
        parameters.append(fitted[2])
    return score, tuned_pred, parameters


def baseline_scores(name: str, train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    if name == "majority":
        return np.full(len(frame), labels(train).mean())
    hits = frame["text"].map(lambda text: len(KEYWORDS.findall(normalized(text)))).to_numpy()
    return 1.0 - np.exp2(-hits.astype(float))


def prediction_table(frame: pd.DataFrame, score: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"id": frame["id"].to_numpy(), "pred": pred, "score": round_scores(score)})


def group_masks(dev: pd.DataFrame) -> dict[str, np.ndarray]:
    replies = dev["parent_text"].str.strip().ne("").to_numpy()
    ids = dev["id"]
    return {
        "all": np.ones(len(dev), dtype=bool), "root": ~replies, "reply": replies,
        "random": (ids.str.isdigit() | ids.str.startswith("N")).to_numpy(),
        "stratum_E": ids.str.startswith("E").to_numpy(), "stratum_R": ids.str.startswith("R").to_numpy(),
        "stratum_U": ids.str.startswith("U").to_numpy(),
    }


def prevalence_threshold(score: np.ndarray, target_share: float) -> float:
    return float(np.quantile(np.asarray(score, float), 1 - target_share))


def metric_rows(dev: pd.DataFrame, predictions: pd.DataFrame, details: dict) -> list[dict]:
    y = labels(dev)
    score = predictions["score"].to_numpy()
    pred = predictions["pred"].to_numpy()
    rows = []
    for group, mask in group_masks(dev).items():
        if not mask.any():
            continue
        group_y, group_s, group_p = y[mask], score[mask], pred[mask]
        two_classes = len(np.unique(group_y)) == 2
        metrics = evaluate_binary(group_y, group_s, group_p) if two_classes else binary_metrics(group_y, group_s, group_p)
        rows.append({**details, "group": group, "n": int(mask.sum()), "positives": int(group_y.sum()), **metrics})
    return rows


def data_hashes() -> dict[str, str]:
    return {f"{name}_sha256": digest(corpus_path(TASK) if name == "corpus" else DATA / f"{name}.csv")
            for name in INPUT_FILES}
