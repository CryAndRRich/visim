from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ..processing.anonymize import generic_mentions
from .common import SEED
from .transformer import load_tokenizer

CLASSES = ["neg", "neu", "pos"]
VISOBERT = "5CD-AI/Vietnamese-Sentiment-visobert"
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def index_macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))


POS_SEEDS = ["tốt", "hay", "tuyệt vời", "tuyệt", "đẹp", "giỏi", "chúc mừng", "cảm ơn", "ủng hộ", "hạnh phúc",
             "vui", "xuất sắc", "đáng khen", "tự hào"]
NEG_SEEDS = ["tệ", "kém", "xấu", "buồn", "thất vọng", "bức xúc", "chán", "đau lòng", "tội nghiệp", "vô lý",
             "phẫn nộ", "lo ngại", "đáng sợ", "thương tâm"]
SOPMI_MIN_DF = 5


def normalize(text: str) -> str:
    return generic_mentions(text).lower()


def terms(text: str) -> set:
    syl = TOKEN_RE.findall(generic_mentions(text).lower())
    return set(syl) | {f"{a} {b}" for a, b in zip(syl, syl[1:])}


def so_pmi_lexicon(texts) -> dict:
    docs = [terms(t) for t in texts]
    pos, neg = set(POS_SEEDS), set(NEG_SEEDS)
    df, with_pos, with_neg = Counter(), Counter(), Counter()
    n_pos = n_neg = 0
    for d in docs:
        hp, hn = bool(d & pos), bool(d & neg)
        n_pos += hp
        n_neg += hn
        for w in d:
            df[w] += 1
            with_pos[w] += hp
            with_neg[w] += hn
    return {w: math.log2((with_pos[w] + 0.01) * n_neg / ((with_neg[w] + 0.01) * n_pos))
            for w, c in df.items() if c >= SOPMI_MIN_DF}


def so_pmi_score(texts, lexicon: dict) -> np.ndarray:
    return np.array([sum(lexicon.get(w, 0.0) for w in terms(t)) for t in texts])


def _threshold_proba(s: np.ndarray, lo: float, hi: float, scale: float) -> np.ndarray:
    z = np.stack([lo - s, np.minimum(s - lo, hi - s), s - hi], 1) / scale
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_thresholds(s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    grid = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 49)))
    best = (-1.0, 0.0, 0.0)
    for i, lo in enumerate(grid):
        for hi in grid[i:]:
            pred = np.where(s < lo, 0, np.where(s > hi, 2, 1))
            f = index_macro_f1(y, pred)
            if f > best[0]:
                best = (f, lo, hi)
    return best[1], best[2]


def sopmi_oof(dev: pd.DataFrame, y: np.ndarray, corpus: pd.DataFrame) -> tuple[np.ndarray, dict]:
    lexicon = so_pmi_lexicon(corpus["text"])
    s = so_pmi_score(dev["text"], lexicon)
    scale = float(np.std(s)) or 1.0
    proba = np.zeros((len(dev), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(s, y):
        lo, hi = fit_thresholds(s[tr], y[tr])
        proba[te] = _threshold_proba(s[te], lo, hi, scale)
    top = sorted(lexicon.items(), key=lambda kv: kv[1])
    info = {"lexicon_size": len(lexicon), "most_negative": [w for w, _ in top[:15]],
            "most_positive": [w for w, _ in top[-15:][::-1]]}
    return proba, info


def _tfidf_pipeline(use_parent: bool) -> Pipeline:
    blocks = [
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
                                 preprocessor=normalize), "text"),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                 preprocessor=normalize), "text"),
    ]
    if use_parent:
        blocks.append(("parent", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                                 token_pattern=r"(?u)\b\w+\b",
                                                 preprocessor=normalize), "parent_text"))
    return Pipeline([("feat", ColumnTransformer(blocks)),
                     ("clf", LogisticRegression(max_iter=3000, random_state=SEED))])


TFIDF_GRID = {"clf__C": [0.3, 1, 3, 10], "clf__class_weight": [None, "balanced"]}


def tfidf_fit(x: pd.DataFrame, y: np.ndarray, use_parent: bool):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(_tfidf_pipeline(use_parent), TFIDF_GRID, scoring="f1_macro", cv=cv, n_jobs=-1)
    search.fit(x, y)
    return search.best_estimator_, search.best_params_


def tfidf_oof(dev: pd.DataFrame, y: np.ndarray, use_parent: bool) -> tuple[np.ndarray, list]:
    x = dev[["text", "parent_text"]]
    proba, chosen = np.zeros((len(dev), 3)), []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y):
        model, params = tfidf_fit(x.iloc[tr], y[tr], use_parent)
        proba[te] = model.predict_proba(x.iloc[te])
        chosen.append(params)
    return proba, chosen


def visobert_proba(texts, parents=None, batch_size: int = 32) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification

    tok = load_tokenizer(VISOBERT)
    model = AutoModelForSequenceClassification.from_pretrained(VISOBERT).eval()
    order = [{v.lower(): k for k, v in model.config.id2label.items()}[c] for c in CLASSES]
    texts = [generic_mentions(t) for t in texts]
    parents = [generic_mentions(p) if p else None for p in parents] if parents is not None else [None] * len(texts)
    idx = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), 3))
    torch.manual_seed(SEED)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            b = idx[start:start + batch_size]
            first = [texts[i] for i in b]
            second = [parents[i] for i in b]
            if any(second):
                enc = [tok(f, s, truncation=True, max_length=256) if s else tok(f, truncation=True, max_length=256)
                       for f, s in zip(first, second)]
                enc = tok.pad(enc, return_tensors="pt")
            else:
                enc = tok(first, truncation=True, max_length=256, padding=True, return_tensors="pt")
            p = torch.softmax(model(**enc).logits, -1).numpy()
            out[b] = p[:, order]
    return out
