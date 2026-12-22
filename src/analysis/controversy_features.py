from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..classifiers.common import CSV_ENCODING, SEED, TASKS_DIR
from ..features import reply_graph, user_graph
from ..features.structure import tree_metrics
from ..processing.snapshot import PROCESSED_DIR
from ..processing.trees import reconstructed_parents, two_level_parents
from .thread_sentiment import labelled_comments, sentiment_metrics

K = 10
TOP = 0.25
TRAIN_SHARE = 0.75
LATER_MIN = 5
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


def load(period: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    if definition == "volume":
        frame = frame.assign(log_n_after=np.log1p(frame["n_48h"].fillna(0)))
    cols = LABEL_COLUMNS[definition]
    tr = frame.loc[train, cols]
    z = (frame[cols] - tr.mean()) / tr.std(ddof=0)
    score = z.mean(axis=1)
    cut = score[train].quantile(1 - top)
    return (score > cut).astype(int).to_numpy()


def early_features(a: pd.DataFrame, c: pd.DataFrame, k: int, min_comments: int = 0) -> pd.DataFrame:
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
    return c[c.groupby("article_id").cumcount() < k]


def graph_features(f: pd.DataFrame, c: pd.DataFrame, train_ids: set, k: int = K) -> pd.DataFrame:
    tc = first_comments(c[c["article_id"].isin(train_ids)], k)
    users, _ = user_graph.user_table(tc)
    frequent = set(users.loc[users["is_frequent"], "user_hash"]) if len(users) else set()
    g = reply_graph.build_graph(reply_graph.reply_edges(tc)) if len(tc) else nx.DiGraph()
    pr, au = {}, {}
    if g.number_of_edges():
        pr = nx.pagerank(g, alpha=reply_graph.DAMPING, weight="weight")
        au = nx.hits(g, max_iter=1000, normalized=True)[1]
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
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((pd.to_datetime(pd.Series(t), utc=True) - epoch) // pd.Timedelta(1, "ns")).to_numpy("int64")


def history_features(f: pd.DataFrame, c: pd.DataFrame, train_ids: set, k: int = K) -> pd.DataFrame:
    cols = ["_neg", "_unc", "_rep"]
    tc = c[c["article_id"].isin(train_ids)]
    tc = tc.assign(_t=_ns(tc["created"]), _neg=(tc["sentiment"] == "neg").astype(float).to_numpy(),
                   _unc=tc["uncivil"].astype(float).to_numpy(), _rep=tc["is_reply"].astype(float).to_numpy())
    tc = tc.sort_values("_t", kind="mergesort")
    prior = {u: (g["_t"].to_numpy(), np.cumsum(g[cols].to_numpy(), 0)) for u, g in tc.groupby("user_hash")}
    base = tc[cols].mean().to_numpy() if len(tc) else np.zeros(3)
    cutoff = dict(zip(f["article_id"], _ns(f["kth_created"])))
    own = {}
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


def split_features(f: pd.DataFrame, c: pd.DataFrame, train: np.ndarray, k: int = K) -> pd.DataFrame:
    ids = set(f.loc[train, "article_id"])
    f = graph_features(f, c, ids, k)
    return history_features(f, c, ids, k)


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
    f = base_frame(a, c, k, min_comments, tree, label, label_after_k)
    if split == "time":
        train = time_split(f)
    else:
        hint = make_label(f, np.ones(len(f), bool), label, top)
        train = random_split(f, hint)
    f = split_features(f, c, train, k)
    y = make_label(f, train, label, top)
    return f, y, train


def group_configs() -> dict:
    configs = {f"only_{g}": cols for g, cols in GROUPS.items()}
    configs["all"] = list(ALL)
    configs.update({f"all_minus_{g}": [x for x in ALL if x not in cols] for g, cols in GROUPS.items()})
    return configs
