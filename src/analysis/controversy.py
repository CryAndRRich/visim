"""Early controversy prediction: from the first k comments of a thread, predict whether the rest of the thread
turns controversial.

Label (main setting): computed only from the comments of the first 48 hours that come after the first k, so the
label shares no comment with the features (articles need at least k + LATER_MIN comments). Definitions:
    conflict      mean of the z-scores of neg_reply_share (share of the replies labelled negative) and reply_ratio
                  (default: readers arguing with each other)
    combined      mean of the z-scores of p_neg and reply_ratio (the first definition)
    p_neg, reply_ratio  one of the two
    volume        log1p of the number of comments after the first k (engagement; articles need only k comments)
The top 25% of threads are positive. Means, standard deviations and the 75th percentile come from the training
articles only. `--label-full` computes the label on the whole 48-hour thread, first k comments included (the
first setting; it overlaps with the features and shows how much of the score that overlap explains).

Articles: those with enough comments in the first 48 hours. Split by publication time: the earliest 75% for
development, the latest 25% held out and scored once. Two evaluations:
    rolling       the development articles in ROLL_BLOCKS time blocks; fold i trains on blocks 1..i and tests on
                  block i + 1 (expanding window). Mean and standard deviation of AUC over the folds: a stable
                  estimate that does not rest on one small test set.
    held-out      train on all development articles (5-fold CV inside for hyperparameters and the F1 threshold),
                  test on the held-out articles once; bootstrap intervals and paired bootstrap against the baseline.

Features (first k comments by time):
    content     clickbait score, category, title length (words), publication hour
    structure   reply share, max depth, structural virality (reconstructed or two-level tree), distinct
                users, log hours from publication to the k-th comment, log mean gap between comments
    graph       share of frequent users, share of central users, mean PageRank and authority of the early
                commenters, from the user graphs rebuilt on the first k comments of the training articles only
                (the comments after the k-th, from which the labels are computed, never enter the graphs)
    history     the early commenters' own past: share with earlier comments, mean log number of earlier comments,
                and their earlier p_neg, p_uncivil and reply share, from their comments on training articles
                written strictly before the article's k-th comment (by comment time; never the article itself)
    sentiment   p_neg, p_uncivil, polarization of the early comments (labels from corpus_labels.csv)
    text        TF-IDF of the early comments joined (ladder only, not a feature group)
    embedding   PCA (fit on train) of the mean E5 vector of the early comments (ladder only; needs
                data/processed/article_embeddings.npz)

Models: majority; single features as scores (hours to the k-th comment, early p_neg, early reply share;
sign chosen on train, and `auc_fixed_sign` with the sign fixed in advance, FIXED_SIGNS); logistic regression;
random forest; HistGradientBoosting (3 seeds for the stochastic ones, probabilities averaged, mean +- std over
seeds reported); TF-IDF + LR; TF-IDF + features; LR + embedding. Metrics on test: ROC-AUC, PR-AUC, F1 of the
positive class with 95% bootstrap intervals; paired bootstrap of the AUC difference against the main baseline
(hours to the k-th comment, paired_auc.csv) and paired_tests.csv: every model against every single-feature
baseline (the strongest on test flagged), all features against each feature group alone and against all minus
each group (same model), with bootstrap p-values and Benjamini-Hochberg correction within each family.

Ablations (LR, RF, HGB on the held-out split; LR also with rolling CV): feature groups (each alone, all, all
minus each), tree version, k = 5/10/20 on the same articles (at least 20 comments + LATER_MIN), label definition
and top share, random split instead of time split. Interpretation: LR coefficients, permutation importance.

Usage (from the project root):
    python -m src.analysis.controversy                       # main setting -> results/controversy/
    python -m src.analysis.controversy --skip-ablations      # ladders and rolling CV only
    python -m src.analysis.controversy --label-full          # -> results/controversy/full_label/
    python -m src.analysis.controversy --label-full --min-comments 15   # whole-thread label on the articles of
                                                             # the main setting -> full_label/min15/
    python -m src.analysis.controversy --label volume        # -> results/controversy/label_volume/
    python -m src.analysis.controversy --legacy --period p1  # first setting on the first period (regression check:
                                                             # whole-thread combined label, no history group)
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..classifiers.common import (CSV_ENCODING, N_BOOT, RESULTS_DIR, SEED, TASKS_DIR, f1_threshold, hardware,
                                  paired_bootstrap, run_info)
from ..features import reply_graph, user_graph
from ..features.structure import tree_metrics
from ..processing.snapshot import PROCESSED_DIR
from ..processing.trees import reconstructed_parents, two_level_parents
from .thread_sentiment import labelled_comments, sentiment_metrics

OUT = RESULTS_DIR / "controversy"
K = 10
TOP = 0.25
TRAIN_SHARE = 0.75
LATER_MIN = 5  # comments after the first k needed when the label leaves the early comments out
SEEDS = [42, 43, 44]
ROLL_BLOCKS = 6
EMBED_DIMS = 16
FDR_Q = 0.05
DEFINITION = "conflict"
CATEGORIES = ["giai-tri", "kinh-doanh", "phap-luat", "the-gioi", "thoi-su"]
GROUPS = {
    "content": ["clickbait_score", "title_words", "hour"] + [f"cat_{c}" for c in CATEGORIES],
    "structure": ["reply_share", "max_depth", "structural_virality", "n_users", "log_hours_to_k", "log_mean_gap"],
    "graph": ["share_frequent", "share_central", "mean_pagerank", "mean_authority"],
    "history": ["hist_share", "hist_log_n", "hist_p_neg", "hist_p_uncivil", "hist_reply_share"],
    "sentiment": ["p_neg", "p_uncivil", "polarization"],
}
ALL = [f for g in GROUPS.values() for f in g]
LEGACY_GROUPS = ["content", "structure", "graph", "sentiment"]


def use_legacy_groups() -> None:
    """The feature set of the first analyses (no history group)."""
    GROUPS.pop("history", None)
    ALL[:] = [f for g in LEGACY_GROUPS for f in GROUPS[g]]
BASELINES = {"hours_to_k": "log_hours_to_k", "early_p_neg": "p_neg", "early_reply_share": "reply_share"}
# direction of each single-feature baseline fixed in advance (the direction of the first analyses): a slow
# start, a negative start and many early replies all go with a controversial thread
FIXED_SIGNS = {"log_hours_to_k": 1.0, "p_neg": 1.0, "reply_share": 1.0}


# ------------------------------------------------------------------------------------------- data

def load(period: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Articles (with clickbait score) and labelled comments of the first 48 hours, sorted by time; optionally
    only the articles of one collection period."""
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet")
    a = a[[x for x in ["article_id", "category", "title", "published_at", "comments_status", "period"] if x in a]]
    a = a[a["comments_status"] == "done"].drop(columns="comments_status")
    if "period" not in a:
        a["period"] = "p1"
    if period:
        a = a[a["period"] == period]
    a["article_id"] = a["article_id"].astype(str)
    cb = pd.read_csv(TASKS_DIR / "clickbait" / "corpus_labels.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    a = a.merge(cb.rename(columns={"id": "article_id", "score": "clickbait_score"})[["article_id", "clickbait_score"]],
                on="article_id", how="left")
    a["published"] = pd.to_datetime(a["published_at"], utc=True)
    c = labelled_comments()
    c = c[c["within_48h"]].copy()
    c["article_id"] = c["article_id"].astype(str)
    c = c[c["article_id"].isin(set(a["article_id"]))]
    c["created"] = pd.to_datetime(c["created_at"], utc=True)
    c = c.sort_values(["article_id", "created", "comment_id"]).reset_index(drop=True)
    return a, c


def thread_labels(c: pd.DataFrame, skip: int = 0) -> pd.DataFrame:
    """p_neg, reply_ratio and the negative share of the replies over the 48-hour thread, leaving out the first
    `skip` comments (n_48h counts the comments left)."""
    if skip:
        c = c[c.groupby("article_id").cumcount() >= skip]
    c = c.assign(_neg=(c["sentiment"] == "neg").astype(float), _reply=c["is_reply"].astype(float))
    c = c.assign(_neg_reply=c["_neg"] * c["_reply"])
    g = c.groupby("article_id")
    out = pd.DataFrame({"n_48h": g.size(), "full_p_neg": g["_neg"].mean(), "full_reply_ratio": g["_reply"].mean()})
    replies = g["_reply"].sum()
    out["full_neg_reply"] = (g["_neg_reply"].sum() / replies.where(replies > 0)).fillna(0.0)
    return out.reset_index()


LABEL_COLUMNS = {"conflict": ["full_neg_reply", "full_reply_ratio"], "combined": ["full_p_neg", "full_reply_ratio"],
                 "p_neg": ["full_p_neg"], "reply_ratio": ["full_reply_ratio"], "volume": ["log_n_after"]}


def make_label(frame: pd.DataFrame, train: np.ndarray, definition: str = DEFINITION, top: float = TOP) -> np.ndarray:
    """1 for the top `top` share of threads by the controversy score; statistics from train rows only."""
    if definition == "volume":
        frame = frame.assign(log_n_after=np.log1p(frame["n_48h"].fillna(0)))
    cols = LABEL_COLUMNS[definition]
    tr = frame.loc[train, cols]
    z = (frame[cols] - tr.mean()) / tr.std(ddof=0)
    score = z.mean(axis=1)
    cut = score[train].quantile(1 - top)
    return (score > cut).astype(int).to_numpy()


def early_features(a: pd.DataFrame, c: pd.DataFrame, k: int, min_comments: int = 0) -> pd.DataFrame:
    """Per-article features from the first k comments (all groups except graph, which depends on the split),
    for articles with at least max(k, min_comments) comments in the first 48 hours."""
    pub = a.set_index("article_id")["published"]
    rows = []
    for aid, g in c.groupby("article_id", sort=False):
        if len(g) < max(k, min_comments):
            continue
        e = g.iloc[:k]
        recs = e.to_dict("records")
        hours = (e["created"] - pub[aid]).dt.total_seconds().to_numpy() / 3600
        gaps = np.diff(hours)
        row = {"article_id": aid, "kth_created": e["created"].iloc[-1],
               "reply_share": float(e["is_reply"].mean()), "n_users": e["user_hash"].nunique(),
               "log_hours_to_k": float(np.log1p(max(hours[-1], 0))),
               "log_mean_gap": float(np.log1p(max(gaps.mean(), 0))) if len(gaps) else 0.0,
               "early_users": list(e["user_hash"].unique()), "early_text": " ".join(e["text"].astype(str)),
               **sentiment_metrics(e)}
        rec = tree_metrics(reconstructed_parents(recs)[0])
        two = tree_metrics(two_level_parents(recs))
        row.update({"max_depth_rec": rec["max_depth"], "structural_virality_rec": rec["structural_virality"],
                    "max_depth_2l": two["max_depth"], "structural_virality_2l": two["structural_virality"]})
        rows.append(row)
    f = pd.DataFrame(rows).merge(a, on="article_id", how="left")
    f["title_words"] = f["title"].fillna("").str.split().str.len()
    f["hour"] = f["published"].dt.tz_convert("Asia/Ho_Chi_Minh").dt.hour
    for cat in CATEGORIES:
        f[f"cat_{cat}"] = (f["category"] == cat).astype(int)
    return f


def first_comments(c: pd.DataFrame, k: int) -> pd.DataFrame:
    """The first k comments of each article (c is sorted by article and time, as load() returns it)."""
    return c[c.groupby("article_id").cumcount() < k]


def graph_features(f: pd.DataFrame, c: pd.DataFrame, train_ids: set, k: int = K) -> pd.DataFrame:
    """Frequent and central users and centralities from the graphs of the first k comments of the training
    articles only, so a training article's label comments (after the k-th) never shape its own features."""
    tc = first_comments(c[c["article_id"].isin(train_ids)], k)
    users, _ = user_graph.user_table(tc)
    frequent = set(users.loc[users["is_frequent"], "user_hash"]) if len(users) else set()
    g = reply_graph.build_graph(reply_graph.reply_edges(tc)) if len(tc) else nx.DiGraph()
    pr, au = {}, {}
    if g.number_of_edges():
        pr = nx.pagerank(g, alpha=reply_graph.DAMPING, weight="weight")  # same settings as
        au = nx.hits(g, max_iter=1000, normalized=True)[1]               # reply_graph.centrality, no betweenness
    cut = pd.Series(pr, dtype=float).quantile(1 - reply_graph.CENTRAL_TOP_SHARE) if pr else np.inf
    central = {u for u, v in pr.items() if v >= cut}
    g = pd.DataFrame({
        "share_frequent": [np.mean([u in frequent for u in us]) for us in f["early_users"]],
        "share_central": [np.mean([u in central for u in us]) for us in f["early_users"]],
        "mean_pagerank": [np.mean([pr.get(u, 0.0) for u in us]) for us in f["early_users"]],
        "mean_authority": [np.mean([au.get(u, 0.0) for u in us]) for us in f["early_users"]],
    }, index=f.index)
    return pd.concat([f.drop(columns=[x for x in g.columns if x in f.columns]), g], axis=1)


def _ns(t) -> np.ndarray:
    """Timestamps (UTC) as int64 nanoseconds."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((pd.to_datetime(pd.Series(t), utc=True) - epoch) // pd.Timedelta(1, "ns")).to_numpy("int64")


def history_features(f: pd.DataFrame, c: pd.DataFrame, train_ids: set, k: int = K) -> pd.DataFrame:
    """For each article, its early commenters' comments on training articles written strictly before the
    article's k-th comment (comment time, not publication time), leaving out the article's own comments."""
    cols = ["_neg", "_unc", "_rep"]
    tc = c[c["article_id"].isin(train_ids)]
    tc = tc.assign(_t=_ns(tc["created"]), _neg=(tc["sentiment"] == "neg").astype(float).to_numpy(),
                   _unc=tc["uncivil"].astype(float).to_numpy(), _rep=tc["is_reply"].astype(float).to_numpy())
    tc = tc.sort_values("_t", kind="mergesort")
    prior = {u: (g["_t"].to_numpy(), np.cumsum(g[cols].to_numpy(), 0)) for u, g in tc.groupby("user_hash")}
    base = tc[cols].mean().to_numpy() if len(tc) else np.zeros(3)
    cutoff = dict(zip(f["article_id"], _ns(f["kth_created"])))
    own = {}   # (article, user) -> (count, sums) of the article's own training comments before its cutoff
    first = tc[tc["article_id"].isin(list(cutoff))]
    first = first[first["_t"].to_numpy() < first["article_id"].map(cutoff).to_numpy("int64")]
    for key, g in first.groupby(["article_id", "user_hash"]):
        own[key] = (len(g), g[cols].sum().to_numpy())
    rows = []
    for aid, users in zip(f["article_id"], f["early_users"]):
        t = cutoff[aid]
        counts, sums = [], []
        for u in users:
            times, cum = prior.get(u, (np.array([], "int64"), None))
            n_all = int(np.searchsorted(times, t, side="left"))
            o_n, o_sum = own.get((aid, u), (0, np.zeros(3)))
            n = n_all - o_n
            counts.append(n)
            if n:
                sums.append((cum[n_all - 1] - o_sum) / n)
        rate = np.mean(sums, 0) if sums else base
        rows.append({"hist_share": float(np.mean([n > 0 for n in counts])),
                     "hist_log_n": float(np.mean(np.log1p(counts))), "hist_p_neg": float(rate[0]),
                     "hist_p_uncivil": float(rate[1]), "hist_reply_share": float(rate[2])})
    h = pd.DataFrame(rows, index=f.index)
    return pd.concat([f.drop(columns=[x for x in h.columns if x in f.columns]), h], axis=1)


def embedding_matrix(f: pd.DataFrame) -> np.ndarray | None:
    """Mean E5 vector of the first comments of each article (None without the embeddings file)."""
    from ..features.embeddings import ARTICLE_VECTORS, load_article_vectors
    if not ARTICLE_VECTORS.exists():
        return None
    ids, _, early = load_article_vectors()
    pos = {a: i for i, a in enumerate(ids)}
    if not f["article_id"].isin(pos).all():
        return None
    return early[[pos[a] for a in f["article_id"]]]


def split_features(f: pd.DataFrame, c: pd.DataFrame, train: np.ndarray, k: int = K) -> pd.DataFrame:
    """Features that depend on which articles are training articles: user graphs and commenter history."""
    ids = set(f.loc[train, "article_id"])
    f = graph_features(f, c, ids, k)
    if "history" in GROUPS:
        f = history_features(f, c, ids, k)
    return f


def time_split(f: pd.DataFrame) -> np.ndarray:
    order = f["published"].rank(method="first").to_numpy()
    return order <= int(round(TRAIN_SHARE * len(f)))


def random_split(f: pd.DataFrame, y_hint: np.ndarray) -> np.ndarray:
    idx = np.arange(len(f))
    tr, _ = train_test_split(idx, train_size=TRAIN_SHARE, random_state=SEED, stratify=y_hint)
    mask = np.zeros(len(f), bool)
    mask[tr] = True
    return mask


def base_frame(a, c, k: int, min_comments: int | None = None, tree: str = "rec", label: str = DEFINITION,
               label_after_k: bool = True) -> pd.DataFrame:
    """Early features and label statistics, before the split-dependent features. With label_after_k the label
    uses only the comments after the first k (articles need at least k + LATER_MIN comments, except for the
    volume label), so the label does not share comments with the features."""
    later = LATER_MIN if label != "volume" else 0
    f = early_features(a, c, k, max(min_comments or 0, k + later if label_after_k else 0))
    f = f.merge(thread_labels(c, k if label_after_k else 0), on="article_id", how="left").reset_index(drop=True)
    f["n_48h"] = f["n_48h"].fillna(0)
    for col in ("full_p_neg", "full_reply_ratio", "full_neg_reply"):
        f[col] = f[col].fillna(0.0)
    f["max_depth"], f["structural_virality"] = f[f"max_depth_{tree}"], f[f"structural_virality_{tree}"]
    return f


def prepare(a, c, k: int, split: str = "time", min_comments: int | None = None, tree: str = "rec",
            label: str = DEFINITION, top: float = TOP, label_after_k: bool = True
            ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Feature frame, label vector and train mask (held-out split) for one configuration."""
    f = base_frame(a, c, k, min_comments, tree, label, label_after_k)
    if split == "time":
        train = time_split(f)
    else:  # stratify the random split on the label computed on all rows
        hint = make_label(f, np.ones(len(f), bool), label, top)
        train = random_split(f, hint)
    f = split_features(f, c, train, k)
    y = make_label(f, train, label, top)
    return f, y, train


# ------------------------------------------------------------------------------------------- models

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
    """Grid search by CV AUC on train; F1 threshold from out-of-fold train scores; test probabilities."""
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
    """Seeds averaged for stochastic models; returns metrics, test scores and the seed-42 model."""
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
    """A single feature used as the score; its sign and F1 threshold are chosen on train. `auc_fixed_sign` is
    the test AUC with the sign fixed in advance (FIXED_SIGNS) instead."""
    tr = f.loc[train, feature].to_numpy(float)
    sign = 1.0 if roc_auc_score(y[train], tr) >= 0.5 else -1.0
    te = f.loc[~train, feature].to_numpy(float)
    score = sign * te
    t = f1_threshold(y[train], sign * tr)
    m = evaluate(y[~train], score, (score >= t).astype(int))
    m.update({"sign": int(sign), "fixed_sign": int(FIXED_SIGNS[feature]),
              "auc_fixed_sign": round(float(roc_auc_score(y[~train], FIXED_SIGNS[feature] * te)), 3)})
    return m, score


# ------------------------------------------------------------------------------------------- experiments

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
    """LR on the features plus EMBED_DIMS principal components of the early-comment vectors (PCA fit on train)."""
    pca = PCA(EMBED_DIMS, random_state=SEED).fit(emb[train])
    x = np.hstack([f[ALL].to_numpy(float), pca.transform(emb)])
    est, grid = tabular("lr")
    score, t, info = fit_predict(est, grid, x[train], y[train], x[~train])
    m = evaluate(y[~train], score, (score >= t).astype(int))
    m.update({"threshold": round(t, 4), "cv_auc": info["cv_auc"], "params": json.dumps(info["params"])})
    return m, score


def rolling_folds(a, c, k: int = K, label: str = DEFINITION, label_after_k: bool = True, top: float = TOP,
                  min_comments: int | None = None):
    """Expanding-window folds on the development articles (the earliest TRAIN_SHARE): ROLL_BLOCKS time blocks,
    fold i trains on blocks 1..i and tests on block i + 1. Yields (fold, frame, labels, train mask); folds with a
    single class on either side are skipped."""
    f0 = base_frame(a, c, k, min_comments, label=label, label_after_k=label_after_k)
    f0 = f0[time_split(f0)].sort_values("published").reset_index(drop=True)
    block = np.minimum((np.arange(len(f0)) * ROLL_BLOCKS) // len(f0), ROLL_BLOCKS - 1)
    for i in range(1, ROLL_BLOCKS):
        sub = f0[block <= i].reset_index(drop=True)
        train = (block[block <= i] < i)
        sub = split_features(sub, c, train, k)
        y = make_label(sub, train, label, top)
        if len(np.unique(y[~train])) < 2 or len(np.unique(y[train])) < 2:
            continue
        yield i, sub, y, train


def rolling(a, c, k: int = K, label: str = DEFINITION, label_after_k: bool = True, top: float = TOP,
            groups: dict | None = None, min_comments: int | None = None) -> pd.DataFrame:
    """Rolling evaluation (rolling_folds): baselines and LR / RF / HGB (seed 42) on all features, plus LR on each
    feature-group configuration in `groups` (its "all" configuration is the LR row already written, so it is
    not repeated). One row per fold and model."""
    rows = []
    for i, sub, y, train in rolling_folds(a, c, k, label, label_after_k, top, min_comments):
        test_dates = sub.loc[~train, "published"]
        info = {"fold": i, "n_train": int(train.sum()), "n_test": int((~train).sum()),
                "test_positive_share": round(float(y[~train].mean()), 3),
                "test_start": str(test_dates.min().date()), "test_end": str(test_dates.max().date())}
        for name, feat in BASELINES.items():
            m, _ = run_baseline(feat, sub, y, train)
            rows.append({**info, "model": name, "features": "single", "auc": m["auc"], "pr_auc": m["pr_auc"],
                         "sign": m["sign"], "auc_fixed_sign": m["auc_fixed_sign"]})
        for name in ("lr", "rf", "hgb"):
            est, grid = tabular(name, SEED)
            x = sub[ALL].to_numpy(float)
            score, _, _ = fit_predict(est, grid, x[train], y[train], x[~train])
            rows.append({**info, "model": name, "features": "all", "auc": roc_auc_score(y[~train], score),
                         "pr_auc": average_precision_score(y[~train], score)})
        for cfg, cols in (groups or {}).items():
            if cfg == "all":
                continue
            est, grid = tabular("lr")
            x = sub[cols].to_numpy(float)
            score, _, _ = fit_predict(est, grid, x[train], y[train], x[~train])
            rows.append({**info, "model": "lr", "features": cfg, "auc": roc_auc_score(y[~train], score),
                         "pr_auc": average_precision_score(y[~train], score)})
    return pd.DataFrame(rows)


def rolling_summary(r: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over folds; for every model, the mean fold-wise AUC gain over hours_to_k."""
    if r.empty:
        return r
    base = r[r["model"] == "hours_to_k"].set_index("fold")["auc"]
    r = r.assign(gain_vs_hours_to_k=r["auc"] - r["fold"].map(base))
    g = r.groupby(["model", "features"])
    out = pd.DataFrame({"folds": g.size(), "auc_mean": g["auc"].mean(), "auc_std": g["auc"].std(ddof=1),
                        "pr_auc_mean": g["pr_auc"].mean(), "gain_mean": g["gain_vs_hours_to_k"].mean(),
                        "gain_std": g["gain_vs_hours_to_k"].std(ddof=1),
                        "gain_positive_folds": g["gain_vs_hours_to_k"].apply(lambda v: int((v > 0).sum()))})
    return out.reset_index().sort_values("auc_mean", ascending=False)


def group_ablation(f, y, train) -> tuple[pd.DataFrame, dict]:
    """Metrics of LR / RF / HGB on each feature-group configuration, and their test scores ("model:config")."""
    rows, scores = [], {}
    for cfg, cols in group_configs().items():
        for name in ("lr", "rf", "hgb"):
            m, s, _ = run_tabular(name, f, y, train, cols)
            rows.append({"features": cfg, "model": name, **m})
            scores[f"{name}:{cfg}"] = s
    return pd.DataFrame(rows), scores


def bootstrap_auc_diff(y, a, b, n: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap of AUC(a) - AUC(b) on the same items: difference, 95% percentile interval and a
    two-sided p-value (twice the smaller share of resamples on either side of zero)."""
    y, a, b = np.asarray(y), np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.asarray(d)
    p = min(1.0, (2 * min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))
    return {"auc_a": float(roc_auc_score(y, a)), "auc_b": float(roc_auc_score(y, b)),
            "delta": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
            "ci95_low": float(np.percentile(d, 2.5)), "ci95_high": float(np.percentile(d, 97.5)), "p": float(p)}


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (no statsmodels needed on the server)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = p[order] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def paired_tests(scores: pd.DataFrame, n: int = N_BOOT) -> pd.DataFrame:
    """Paired bootstrap tests on held-out test scores (a frame with y and one column per model; group-ablation
    columns are named "model:config"). Families, each with its own Benjamini-Hochberg correction:
        model_vs_baseline    every model against every single-feature baseline (strongest_baseline: the
                             baseline with the highest test AUC, the hardest comparison)
        all_vs_only_group    LR / RF / HGB on all features against the same model on one feature group
        all_vs_minus_group   all features against all minus one group"""
    y = scores["y"].to_numpy()
    base = [b for b in BASELINES if b in scores]
    strongest = max(base, key=lambda b: roc_auc_score(y, scores[b])) if base else None
    models = [m for m in scores.columns if m not in ("article_id", "y", "majority") and m not in BASELINES
              and ":" not in m]
    pairs = [("model_vs_baseline", m, b) for m in models for b in base]
    for name in ("lr", "rf", "hgb"):
        if f"{name}:all" not in scores:
            continue
        for g in GROUPS:
            for fam, cfg in (("all_vs_only_group", f"only_{g}"), ("all_vs_minus_group", f"all_minus_{g}")):
                if f"{name}:{cfg}" in scores:
                    pairs.append((fam, f"{name}:all", f"{name}:{cfg}"))
    rows = [{"family": fam, "a": a, "b": b, **bootstrap_auc_diff(y, scores[a], scores[b], n),
             "strongest_baseline": b == strongest} for fam, a, b in pairs]
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_bh"], out["significant"] = np.nan, False
    for _, g in out.groupby("family"):
        adj = bh(g["p"])
        out.loc[g.index, "p_bh"], out.loc[g.index, "significant"] = adj, adj <= FDR_Q
    return out


def group_configs() -> dict:
    configs = {f"only_{g}": cols for g, cols in GROUPS.items()}
    configs["all"] = list(ALL)
    configs.update({f"all_minus_{g}": [x for x in ALL if x not in cols] for g, cols in GROUPS.items()})
    return configs


def design_ablation(a, c, label: str = DEFINITION, label_after_k: bool = True) -> pd.DataFrame:
    rows = []

    def add(kind, value, **kw):
        kw = {"label": label, "label_after_k": label_after_k, **kw}
        f, y, train = prepare(a, c, **kw)
        for name in ("lr", "rf", "hgb"):
            m, _, _ = run_tabular(name, f, y, train, ALL)
            rows.append({"ablation": kind, "value": value, "model": name, "n_train": int(train.sum()),
                         "n_test": int((~train).sum()), "test_positive_share": round(float(y[~train].mean()), 3),
                         **m})

    for tree in ("rec", "2l"):
        add("tree", tree, k=K, tree=tree)
    for k in (5, 10, 20):
        add("k (articles with >= 20 comments)", k, k=k, min_comments=20)
    for top in (0.20, 0.25, 0.33):
        add("label top share", top, k=K, top=top)
    for definition in LABEL_COLUMNS:
        if definition != label:
            add("label definition", definition, k=K, label=definition)
    add("label window", "whole thread (overlaps the features)", k=K, label_after_k=not label_after_k)
    for split in ("time", "random"):
        add("split", split, k=K, split=split)
    return pd.DataFrame(rows)


def interpretation(f, y, train, fitted) -> tuple[pd.DataFrame, pd.DataFrame]:
    lr = fitted["lr"]
    coef = pd.DataFrame({"feature": ALL, "coef_standardized": lr.named_steps["clf"].coef_[0]})
    coef = coef.reindex(coef["coef_standardized"].abs().sort_values(ascending=False).index)
    rows = []
    for name in ("lr", "hgb"):
        pi = permutation_importance(fitted[name], f.loc[~train, ALL].to_numpy(float), y[~train],
                                    scoring="roc_auc", n_repeats=30, random_state=SEED)
        rows += [{"model": name, "feature": ft, "auc_drop_mean": pi.importances_mean[i],
                  "auc_drop_std": pi.importances_std[i]} for i, ft in enumerate(ALL)]
    imp = pd.DataFrame(rows).sort_values(["model", "auc_drop_mean"], ascending=[True, False])
    return coef, imp


def run(skip_ablations: bool = False, label_after_k: bool = True, label: str = DEFINITION,
        period: str | None = None, out=None, min_comments: int | None = None) -> dict:
    t0 = time.time()
    out = out or OUT
    a, c = load(period)
    f, y, train = prepare(a, c, k=K, label=label, label_after_k=label_after_k, min_comments=min_comments)
    tables = {}
    tables["ladder.csv"], scores, fitted = ladder(f, y, train)
    yt = y[~train]
    best = tables["ladder.csv"].query("level != 'baseline'").sort_values("cv_auc", ascending=False).iloc[0]["model"]
    paired = [{"a": m, "b": "hours_to_k", **paired_bootstrap(yt, scores[m], scores["hours_to_k"], roc_auc_score)}
              for m in scores if m not in ("majority", "hours_to_k")]
    tables["paired_auc.csv"] = pd.DataFrame(paired)
    tables["lr_coefficients.csv"], tables["permutation_importance.csv"] = interpretation(f, y, train, fitted)
    roll = rolling(a, c, K, label, label_after_k, groups=None if skip_ablations else group_configs(),
                   min_comments=min_comments)
    tables["rolling_folds.csv"], tables["rolling_summary.csv"] = roll, rolling_summary(roll)
    test_ids = f.loc[~train, "article_id"].to_numpy()
    ablation_scores = {}
    if not skip_ablations:
        tables["ablation_groups.csv"], ablation_scores = group_ablation(f, y, train)
        tables["ablation_design.csv"] = design_ablation(a, c, label, label_after_k)
        tables["ablation_scores.csv"] = pd.DataFrame({"article_id": test_ids, "y": yt, **ablation_scores})
    test_scores = pd.DataFrame({"article_id": test_ids, "y": yt, **scores})
    tables["paired_tests.csv"] = paired_tests(pd.concat([test_scores, pd.DataFrame(ablation_scores)], axis=1))
    tables["test_scores.csv"] = test_scores
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.round(4).to_csv(out / name, index=False, encoding=CSV_ENCODING)
    rs = tables["rolling_summary.csv"]
    pt = tables["paired_tests.csv"]
    summary = {"label": label, "label_after_k": label_after_k, "period": period or "all", "groups": list(GROUPS),
        "min_comments": min_comments,
        **run_info(), "hardware": hardware(), "k": K, "top_share": TOP,
        "articles": int(len(f)), "train": int(train.sum()), "test": int((~train).sum()),
        "train_period": [str(f.loc[train, "published"].min()), str(f.loc[train, "published"].max())],
        "test_period": [str(f.loc[~train, "published"].min()), str(f.loc[~train, "published"].max())],
        "train_positive_share": round(float(y[train].mean()), 3), "test_positive_share": round(float(yt.mean()), 3),
        "model_chosen_by_train_cv_auc": best,
        "ladder": tables["ladder.csv"][["model", "auc", "auc_ci95", "pr_auc", "f1", "cv_auc"]].to_dict("records"),
        "rolling": (rs[rs["features"].isin(["all", "single"])].round(3).to_dict("records") if len(rs) else []),
        "baselines_fixed_sign": tables["ladder.csv"].query("level == 'baseline' and model != 'majority'")
                                [["model", "sign", "auc", "auc_fixed_sign"]].to_dict("records"),
        "paired_vs_strongest_baseline": (pt[pt["strongest_baseline"]][["a", "b", "delta", "ci95_low", "ci95_high",
                                                                        "p_bh"]].round(3).to_dict("records")
                                         if len(pt) else []),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Early controversy prediction")
    p.add_argument("--skip-ablations", action="store_true", help="only the ladders, rolling CV and interpretation")
    p.add_argument("--label-full", action="store_true",
                   help="label from the whole 48-hour thread (overlaps the features; results/controversy/full_label/)")
    p.add_argument("--label", default=DEFINITION, choices=list(LABEL_COLUMNS))
    p.add_argument("--period", help="only the articles of this collection period (p1, p2)")
    p.add_argument("--min-comments", type=int,
                   help="only articles with at least this many comments in 48 hours (with --label-full: 15 keeps "
                        "the articles of the main setting; results in a min<N>/ subfolder)")
    p.add_argument("--legacy", action="store_true",
                   help="first setting: whole-thread combined label, no history group (results/controversy/legacy/)")
    a = p.parse_args(argv)
    label, after_k = a.label, not a.label_full
    if a.legacy:
        use_legacy_groups()
        label, after_k = "combined", False
    out = OUT
    if a.legacy:
        out = out / "legacy"
    else:
        if not after_k:
            out = out / "full_label"
        if label != DEFINITION:
            out = out / f"label_{label}"
    if a.period:
        out = out / f"period_{a.period}"
    if a.min_comments:
        out = out / f"min{a.min_comments}"
    print(json.dumps(run(a.skip_ablations, after_k, label, a.period, out, a.min_comments), indent=2,
                     ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
