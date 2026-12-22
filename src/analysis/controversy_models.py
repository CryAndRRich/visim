from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..classifiers.common import N_BOOT, SEED, f1_threshold
from .controversy_features import ALL

SEEDS = [42, 43, 44]
EMBED_DIMS = 16
BASELINES = {"hours_to_k": "log_hours_to_k", "early_p_neg": "p_neg", "early_reply_share": "reply_share"}
FIXED_SIGNS = {"log_hours_to_k": 1.0, "p_neg": 1.0, "reply_share": 1.0}


def embedding_matrix(f: pd.DataFrame) -> np.ndarray | None:
    from ..features.embeddings import ARTICLE_VECTORS, load_article_vectors
    if not ARTICLE_VECTORS.exists():
        return None
    ids, _, early = load_article_vectors()
    pos = {a: i for i, a in enumerate(ids)}
    if not f["article_id"].isin(pos).all():
        return None
    return early[[pos[a] for a in f["article_id"]]]


def tabular(name: str, seed: int = SEED):
    if name == "lr":
        return (Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))]),
                {"clf__C": [0.01, 0.1, 1, 10]})
    if name == "rf":
        return (RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
                {"min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.5]})
    if name == "hgb":
        return (HistGradientBoostingClassifier(random_state=seed),
                {"learning_rate": [0.03, 0.1], "max_depth": [3, None]})
    raise ValueError(name)


def cv() -> StratifiedKFold:
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def fit_predict(est, grid, x_tr, y_tr, x_te) -> tuple[np.ndarray, float, dict]:
    search = GridSearchCV(est, grid, scoring="roc_auc", cv=cv(), n_jobs=1).fit(x_tr, y_tr)
    oof = cross_val_predict(clone(search.best_estimator_), x_tr, y_tr, cv=cv(), method="predict_proba")[:, 1]
    return search.best_estimator_.predict_proba(x_te)[:, 1], f1_threshold(y_tr, oof), {
        "params": search.best_params_, "cv_auc": round(float(search.best_score_), 4), "fitted": search.best_estimator_}


def evaluate(y, score, pred) -> dict:
    y, score, pred = np.asarray(y), np.asarray(score, float), np.asarray(pred)
    m = {"auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
         "f1": f1_score(y, pred, zero_division=0), "predicted_positive_share": pred.mean()}
    rng = np.random.default_rng(SEED)
    boot = {"auc": [], "pr_auc": [], "f1": []}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        boot["auc"].append(roc_auc_score(y[i], score[i]))
        boot["pr_auc"].append(average_precision_score(y[i], score[i]))
        boot["f1"].append(f1_score(y[i], pred[i], zero_division=0))
    out = {k: round(float(v), 3) for k, v in m.items()}
    for k, v in boot.items():
        out[f"{k}_ci95"] = [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return out


def run_tabular(name, f, y, train, cols) -> tuple[dict, np.ndarray, object]:
    x_tr, x_te = f.loc[train, cols].to_numpy(float), f.loc[~train, cols].to_numpy(float)
    seeds = [SEED] if name == "lr" else SEEDS
    scores, thr, per_seed, info0 = [], [], [], None
    for s in seeds:
        est, grid = tabular(name, s)
        sc, t, info = fit_predict(est, grid, x_tr, y[train], x_te)
        scores.append(sc)
        thr.append(t)
        per_seed.append(evaluate(y[~train], sc, (sc >= t).astype(int)))
        info0 = info0 or info
    score, t = np.mean(scores, axis=0), float(np.mean(thr))
    m = evaluate(y[~train], score, (score >= t).astype(int))
    m.update({"threshold": round(t, 4), "cv_auc": info0["cv_auc"], "params": json.dumps(info0["params"])})
    if len(seeds) > 1:
        for k in ("auc", "pr_auc", "f1"):
            v = [p[k] for p in per_seed]
            m[f"{k}_seed_mean_std"] = f"{np.mean(v):.3f} +- {np.std(v):.3f}"
    return m, score, info0["fitted"]


def run_text(f, y, train, with_features: bool) -> tuple[dict, np.ndarray]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
    tr_text, te_text = f.loc[train, "early_text"], f.loc[~train, "early_text"]
    x_tr, x_te = vec.fit_transform(tr_text), vec.transform(te_text)
    if with_features:
        sc = StandardScaler().fit(f.loc[train, ALL].to_numpy(float))
        x_tr = hstack([x_tr, csr_matrix(sc.transform(f.loc[train, ALL].to_numpy(float)))]).tocsr()
        x_te = hstack([x_te, csr_matrix(sc.transform(f.loc[~train, ALL].to_numpy(float)))]).tocsr()
    est, grid = LogisticRegression(max_iter=5000), {"C": [0.1, 1, 10]}
    score, t, info = fit_predict(est, grid, x_tr, y[train], x_te)
    m = evaluate(y[~train], score, (score >= t).astype(int))
    m.update({"threshold": round(t, 4), "cv_auc": info["cv_auc"], "params": json.dumps(info["params"])})
    return m, score


def run_baseline(feature, f, y, train) -> tuple[dict, np.ndarray]:
    tr = f.loc[train, feature].to_numpy(float)
    sign = 1.0 if roc_auc_score(y[train], tr) >= 0.5 else -1.0
    te = f.loc[~train, feature].to_numpy(float)
    score = sign * te
    t = f1_threshold(y[train], sign * tr)
    m = evaluate(y[~train], score, (score >= t).astype(int))
    m.update({"sign": int(sign), "fixed_sign": int(FIXED_SIGNS[feature]),
              "auc_fixed_sign": round(float(roc_auc_score(y[~train], FIXED_SIGNS[feature] * te)), 3)})
    return m, score


def ladder(f, y, train) -> tuple[pd.DataFrame, dict, dict]:
    rows, scores, fitted = [], {}, {}
    prev = float(y[train].mean())
    maj = evaluate(y[~train], np.full((~train).sum(), prev), np.zeros((~train).sum(), int))
    rows.append({"level": "baseline", "model": "majority", **maj})
    scores["majority"] = np.full((~train).sum(), prev)
    for name, feat in BASELINES.items():
        m, s = run_baseline(feat, f, y, train)
        rows.append({"level": "baseline", "model": name, **m})
        scores[name] = s
    for name in ("lr", "rf", "hgb"):
        t0 = time.time()
        m, s, est = run_tabular(name, f, y, train, ALL)
        rows.append({"level": "classical", "model": name, **m, "seconds": round(time.time() - t0, 1)})
        scores[name], fitted[name] = s, est
    for name, wf in (("tfidf_lr", False), ("tfidf_plus_features_lr", True)):
        m, s = run_text(f, y, train, wf)
        rows.append({"level": "text", "model": name, **m})
        scores[name] = s
    emb = embedding_matrix(f)
    if emb is not None:
        m, s = run_embedding(f, y, train, emb)
        rows.append({"level": "text", "model": "embedding_plus_features_lr", **m})
        scores["embedding_plus_features_lr"] = s
    return pd.DataFrame(rows), scores, fitted


def run_embedding(f, y, train, emb: np.ndarray) -> tuple[dict, np.ndarray]:
    pca = PCA(EMBED_DIMS, random_state=SEED).fit(emb[train])
    x = np.hstack([f[ALL].to_numpy(float), pca.transform(emb)])
    est, grid = tabular("lr")
    score, t, info = fit_predict(est, grid, x[train], y[train], x[~train])
    m = evaluate(y[~train], score, (score >= t).astype(int))
    m.update({"threshold": round(t, 4), "cv_auc": info["cv_auc"], "params": json.dumps(info["params"])})
    return m, score
