from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from .common import RESULTS_DIR, SEED, f1_threshold, load_dev, load_train, round_scores

RESULT_DIR = RESULTS_DIR / "clickbait"
EXTRAS_DIR = RESULT_DIR / "extras"
IN_DOMAIN_DIR = RESULT_DIR / "in_domain"
KEYWORDS = [
    r"\?", r"!", r"\bsốc\b", r"bất ngờ", r"\blý do\b", r"\bvì sao\b", r"\btại sao\b", r"\bđiều gì\b",
    r"\bđiều này\b", r"\bngười này\b", r"\bbí mật\b", r"\bsự thật\b", r"\bchấn động\b", r"\brúng động\b",
    r"\bxôn xao\b", r"\bgây bão\b", r"\bai ngờ\b", r"\bhé lộ\b", r"\bngỡ ngàng\b", r"\bchoáng\b",
    r"\brùng mình\b", r"\bbật khóc\b", r"không thể tin", r"\bbí ẩn\b", r"\bcực hot\b", r"\bkhủng\b",
    r"\bnóng bỏng\b", r"\bác mộng\b", r"\btan hoang\b", r"\bđiều bạn cần biết\b",
]
KEYWORD_RE = [re.compile(k, re.IGNORECASE) for k in KEYWORDS]
QUOTES = "'\"‘’“”"


def keyword_score(texts: pd.Series) -> np.ndarray:
    return np.array([sum(bool(r.search(t)) for r in KEYWORD_RE) for t in texts], dtype=float)


def load_viclickbait() -> pd.DataFrame:
    df = load_train("clickbait")
    df["y"] = df["label"].astype(int)
    return df


def load_dev_y() -> tuple[pd.DataFrame, np.ndarray]:
    dev = load_dev("clickbait")
    return dev, dev["label"].astype(int).to_numpy()


def text_of(df: pd.DataFrame, use_sapo: bool) -> pd.Series:
    title = df["title"].fillna("").astype(str)
    return (title + " . " + df["sapo"].fillna("").astype(str)) if use_sapo else title


def features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])


MODELS = {
    "tfidf_lr": (LogisticRegression(max_iter=2000, random_state=SEED), {"clf__C": [0.3, 1, 3, 10]}),
    "tfidf_svm": (LinearSVC(random_state=SEED), {"clf__C": [0.03, 0.1, 0.3, 1]}),
    "tfidf_nb": (ComplementNB(), {"clf__alpha": [0.1, 0.3, 1.0]}),
}


def make_pipe(family: str, balanced: bool = False) -> Pipeline:
    clf = clone(MODELS[family][0])
    if balanced:
        clf.set_params(class_weight="balanced")
    return Pipeline([("feat", features()), ("clf", clf)])


def grid_fit(pipe: Pipeline, grid: dict, x, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=1)
    search.fit(x, y)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def raw_score(model, x) -> np.ndarray:
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(x)


def default_threshold(model) -> float:
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def score_and_pred(model, x) -> tuple[np.ndarray, np.ndarray]:
    s = raw_score(model, x)
    return s, (s >= default_threshold(model)).astype(int)


def dev_folds(y: np.ndarray) -> list:
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def oof_plus_dev(family: str, params: dict, xv, yv, xd, y, frac: float = 1.0):
    score, pred, n_used = np.zeros(len(y)), np.zeros(len(y), dtype=int), []
    for tr, te in dev_folds(y):
        if frac < 1:
            tr, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=SEED)
        n_used.append(len(tr))
        pipe = make_pipe(family).set_params(**params).fit(pd.concat([xv, xd.iloc[tr]]), np.concatenate([yv, y[tr]]))
        score[te], pred[te] = score_and_pred(pipe, xd.iloc[te])
    return score, pred, int(np.mean(n_used))


def scores_frame(ids, pred, score) -> pd.DataFrame:
    return pd.DataFrame({"id": ids, "pred": np.asarray(pred, int), "score": round_scores(score)})


def handcrafted(texts) -> np.ndarray:
    texts = pd.Series(list(texts), dtype=str)
    rows = []
    for t in texts:
        words = t.split()
        rows.append([len(t), len(words), "?" in t, "!" in t, sum(c.isdigit() for c in t),
                     sum(t.count(q) for q in QUOTES), ":" in t,
                     (sum(w[:1].isupper() for w in words) / len(words)) if words else 0.0])
    return np.column_stack([np.array(rows, dtype=float), keyword_score(texts)])


KINDS = ("tfidf_lr", "hand_lr", "hand_tfidf_lr")
C_GRID = [0.3, 1, 3, 10, 30]


def kind_pipe(kind: str, C: float) -> Pipeline:
    hand = Pipeline([("hand", FunctionTransformer(handcrafted)), ("scale", StandardScaler())])
    feat = {"tfidf_lr": features(), "hand_lr": hand,
            "hand_tfidf_lr": FeatureUnion([("tfidf", features()), ("hand", hand)])}[kind]
    return Pipeline([("feat", feat), ("clf", LogisticRegression(C=C, max_iter=3000, random_state=SEED))])


def tune_in_domain(kind: str, xd: pd.Series, yd: np.ndarray, xe: pd.Series | None, ye: np.ndarray | None):
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(xd, yd))
    best = None
    for C in C_GRID:
        s = np.zeros(len(yd))
        for a, b in splits:
            s[b] = fit_in_domain(kind, xd.iloc[a], yd[a], xe, ye, C).predict_proba(xd.iloc[b])[:, 1]
        ap = float(average_precision_score(yd, s))
        if best is None or ap > best[0]:
            best = (ap, C, s)
    return {"C": best[1], "threshold": f1_threshold(yd, best[2]), "inner_pr_auc": round(best[0], 4)}


def fit_in_domain(kind: str, xd, yd, xe, ye, C: float) -> Pipeline:
    x = xd if xe is None else pd.concat([xe, xd])
    y = yd if ye is None else np.concatenate([ye, yd])
    return kind_pipe(kind, C).fit(x, y)
