from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..classifiers.common import CSV_ENCODING
from ..features.structure import tree_metrics
from ..processing.snapshot import PROCESSED_DIR
from ..processing.trees import ROOT, reconstructed_parents
from .prompts import CONDITIONS as ALL_CONDITIONS, GENERATED, chosen_articles, retrieval_baseline, text_key

CONDITIONS = list(ALL_CONDITIONS)
BASELINES = ["retrieval", "category_mean", "knn10", "ridge"]
KNN = 10
INCLUDE_FAILED = False
METRICS = ["reply_ratio", "max_depth", "structural_virality", "mean_length", "self_bleu_4", "semantic_mean_cosine",
           "cos_body", "title_minus_body", "p_neg", "p_neg_hard", "p_uncivil", "neg_reply_share", "polarization"]
RELEVANCE = PROCESSED_DIR / "comment_relevance.parquet"
MIN_COMMENTS, MIN_EARLIER = 15, 5


def self_bleu(texts: list[str], max_n: int = 4) -> float:
    toks = [list(text_key(t)) for t in texts]
    toks = [t for t in toks if t]
    if len(toks) < 2:
        return math.nan
    lens = np.array([len(t) for t in toks])
    counts = [[Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1)) for n in range(1, max_n + 1)] for t in toks]
    best = []
    for n in range(max_n):
        top: dict = {}
        for j, doc in enumerate(counts):
            for g, c in doc[n].items():
                c1, o1, c2 = top.get(g, (0, -1, 0))
                top[g] = (c, j, c1) if c > c1 else (c1, o1, max(c2, c))
        best.append(top)
    scores = []
    for i, doc in enumerate(counts):
        log_p = 0.0
        for n in range(max_n):
            total = sum(doc[n].values())
            clipped = sum(min(c, best[n][g][0] if best[n][g][1] != i else best[n][g][2]) for g, c in doc[n].items())
            log_p += math.log((clipped if clipped else 0.1) / max(total, 1)) / max_n
        others = np.delete(lens, i)
        ref = others[np.lexsort((others, np.abs(others - lens[i])))[0]]
        bp = 1.0 if lens[i] > ref else math.exp(1 - ref / lens[i])
        scores.append(bp * math.exp(log_p))
    return float(np.mean(scores))


def thread_metrics(texts: list[str], parents: dict, p_pos: np.ndarray, p_neg: np.ndarray, sentiment: np.ndarray,
                   p_uncivil: np.ndarray) -> dict:
    tree = tree_metrics(parents)
    reply = np.array([p != ROOT for p in parents.values()])
    p_neg = np.asarray(p_neg, float)
    return {"size": len(texts), "reply_ratio": float(reply.mean()),
            "max_depth": tree["max_depth"], "structural_virality": tree["structural_virality"],
            "mean_length": float(np.mean([len(str(t).split()) for t in texts])), "self_bleu_4": self_bleu(texts),
            "p_neg": float(p_neg.mean()), "p_neg_hard": float(np.mean(np.asarray(sentiment) == "neg")),
            "p_uncivil": float(np.mean(np.asarray(p_uncivil, float))),
            "neg_reply_share": float(p_neg[reply].mean()) if reply.any() else math.nan,
            "polarization": float(np.var(np.asarray(p_pos) - p_neg))}


def read_scores(path: Path, keys: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, dtype={k: str for k in keys}, encoding=CSV_ENCODING)


def real_comments() -> pd.DataFrame:
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet")
    c["key"] = c["comment_id"].astype(str)
    s = read_scores(GENERATED / "real_sentiment_scores.csv", ["id"]).rename(columns={"id": "key", "label": "sentiment"})
    u = read_scores(GENERATED / "real_incivility_scores.csv", ["id"]).rename(
        columns={"id": "key", "label": "uncivil", "score": "p_uncivil"})
    c = c[c["within_48h"]].merge(s, on="key", how="left").merge(u, on="key", how="left")
    if c["sentiment"].isna().any() or c["uncivil"].isna().any():
        raise ValueError("real comments without model scores; run src.simulation.label first")
    c["article_id"] = c["article_id"].astype(str)
    if RELEVANCE.exists():
        rel = pd.read_parquet(RELEVANCE).rename(columns={"comment_id": "key"})
        c = c.merge(rel.assign(key=rel["key"].astype(str)), on="key", how="left")
    return c


def relevance_means(g: pd.DataFrame) -> dict:
    if "cos_title" not in g or g["cos_title"].isna().all():
        return {}
    return {"cos_body": float(g["cos_body"].mean()), "title_minus_body": float((g["cos_title"] - g["cos_body"]).mean())}


def load_threads(run: Path, include_failed: bool | None = None) -> list[dict]:
    keep_failed = INCLUDE_FAILED if include_failed is None else include_failed
    with open(Path(run) / "threads.jsonl", encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if keep_failed or r.get("failed") is None]


def simulated_texts(run: Path, include_failed: bool = True) -> pd.DataFrame:
    rows = [(r["article_id"], r["condition"], c["id"], c["text"]) for r in load_threads(run, include_failed)
            for c in r["comments"]]
    return pd.DataFrame(rows, columns=["article_id", "condition", "id", "text"])


def simulated_comments(run: Path) -> pd.DataFrame:
    rows = []
    for r in load_threads(run):
        rows += [{"article_id": r["article_id"], "condition": r["condition"], **c} for c in r["comments"]]
    keys = ["article_id", "condition", "id"]
    s = read_scores(run / "sentiment_scores.csv", keys).rename(columns={"label": "sentiment"})
    u = read_scores(run / "incivility_scores.csv", keys).rename(columns={"label": "uncivil", "score": "p_uncivil"})
    out = pd.DataFrame(rows).merge(s, on=keys, how="left").merge(u, on=keys, how="left")
    if out["sentiment"].isna().any() or out["uncivil"].isna().any():
        raise ValueError(f"simulated comments without labels; run src.simulation.label on {run}")
    return out


def real_table(comments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for aid, g in comments.groupby("article_id"):
        parents, _ = reconstructed_parents(g.to_dict("records"))
        parents = {cid: parents[cid] for cid in g["comment_id"]}
        rows.append({"article_id": aid, **thread_metrics(
            g["text"].tolist(), parents, g["p_pos"].to_numpy(), g["p_neg"].to_numpy(), g["sentiment"].to_numpy(),
            g["p_uncivil"].to_numpy()), **relevance_means(g)})
    out = pd.DataFrame(rows)
    path = GENERATED / "real_semantic.csv"
    if path.exists():
        out = out.merge(read_scores(path, ["article_id"]), on="article_id", how="left")
    return out


def simulated_table(sim: pd.DataFrame, run: Path, suffix: str = "") -> pd.DataFrame:
    rows = []
    for (aid, cond), g in sim.groupby(["article_id", "condition"]):
        parents = {c: (ROOT if p is None or (isinstance(p, float) and math.isnan(p)) else p)
                   for c, p in zip(g["id"], g["parent"])}
        rows.append({"article_id": aid, "source": cond, **thread_metrics(
            g["text"].tolist(), parents, g["p_pos"].to_numpy(), g["p_neg"].to_numpy(), g["sentiment"].to_numpy(),
            g["p_uncivil"].to_numpy())})
    out = pd.DataFrame(rows)
    for name in ("semantic.csv", "relevance.csv"):
        path = run / name
        if path.exists():
            extra = read_scores(path, ["article_id", "condition"]).rename(columns={"condition": "source"})
            if "cos_title" in extra:
                extra = extra.assign(title_minus_body=extra["cos_title"] - extra["cos_body"]).drop(columns="cos_title")
            out = out.merge(extra, on=["article_id", "source"], how="left")
    if suffix:
        out["source"] = out["source"] + "_" + suffix
    return out


def metric_names(table: pd.DataFrame) -> list[str]:
    return [m for m in METRICS if m in table and table[m].notna().any()]


def content_baselines(real_all: pd.DataFrame, chosen: pd.DataFrame, names: list[str]) -> list[pd.DataFrame]:
    from sklearn.linear_model import RidgeCV

    from ..features.embeddings import ARTICLE_VECTORS, load_article_vectors
    if not ARTICLE_VECTORS.exists():
        return []
    ids, body, _ = load_article_vectors()
    pos = {a: i for i, a in enumerate(ids)}
    pool = real_all[(real_all["period"] == "p1") & ~real_all["article_id"].isin(set(chosen["article_id"]))
                    & (real_all["size"] >= MIN_COMMENTS) & real_all["article_id"].isin(pos)].reset_index(drop=True)
    target = real_all.set_index("article_id").loc[[a for a in chosen["article_id"] if a in pos]].reset_index()
    if pool["published"].max() >= target["published"].min():
        raise ValueError("content baselines: a training article is not older than every simulated article")
    p_vec = body[[pos[a] for a in pool["article_id"]]].astype(np.float64)
    t_vec = body[[pos[a] for a in target["article_id"]]].astype(np.float64)
    cos = t_vec @ p_vec.T
    knn = []
    for i, a in enumerate(target["article_id"]):
        top = np.argsort(-cos[i])[:KNN]
        knn.append({"article_id": a, "source": "knn10", "n_used": KNN, **pool.loc[top, names].mean().to_dict()})
    x_tr = np.column_stack([p_vec, np.log1p(pool["size"].to_numpy(float))])
    x_te = np.column_stack([t_vec, np.log1p(target["size"].to_numpy(float))])
    ridge = pd.DataFrame({"article_id": target["article_id"], "source": "ridge", "n_used": len(pool)})
    for m in names:
        ok = pool[m].notna().to_numpy()
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 21))).fit(x_tr[ok], pool.loc[ok, m])
        ridge[m] = model.predict(x_te)
    return [pd.DataFrame(knn), ridge]


def metric_table(run: Path, extra: list[tuple[Path, str]] = ()) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                          pd.DataFrame, pd.DataFrame]:
    chosen = chosen_articles()
    retrieval = retrieval_baseline()
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet",
                           columns=["article_id", "category", "published_at", "period"])
    arts["article_id"] = arts["article_id"].astype(str)
    arts["published"] = pd.to_datetime(arts["published_at"], utc=True)
    real_c = real_comments()
    sim_c = simulated_comments(run)
    real_all = real_table(real_c).merge(arts, on="article_id")
    ids = set(chosen["article_id"])
    sim_parts = [simulated_table(sim_c, run)]
    for path, suffix in extra:
        sim_parts.append(simulated_table(simulated_comments(path), path, suffix))
    CONDITIONS[:] = sorted({x for part in sim_parts for x in part["source"].unique()})
    by_id = real_all.set_index("article_id")
    parts = [real_all[real_all["article_id"].isin(ids)].assign(source="real"), *sim_parts]
    parts.append(retrieval[["article_id", "baseline_article_id"]].merge(
        real_all.rename(columns={"article_id": "baseline_article_id"}), on="baseline_article_id")
        .drop(columns="baseline_article_id").assign(source="retrieval"))
    outside = real_all[~real_all["article_id"].isin(ids) & (real_all["size"] >= MIN_COMMENTS)]
    means = []
    for a in chosen.itertuples():
        same = outside[outside["category"] == a.category]
        earlier = same[same["published"] < by_id.loc[a.article_id, "published"]]
        use = earlier if len(earlier) >= MIN_EARLIER else same
        means.append({"article_id": a.article_id, "source": "category_mean", "n_used": len(use),
                      **use[metric_names(real_all)].mean().to_dict()})
    parts.append(pd.DataFrame(means))
    names = [m for m in metric_names(real_all) if all(m in part for part in sim_parts)]
    parts += content_baselines(real_all, chosen, names)
    BASELINES[:] = [b for b in ["retrieval", "category_mean", "knn10", "ridge"]
                    if any((part["source"] == b).any() for part in parts[1 + len(sim_parts):])]
    table = pd.concat(parts, ignore_index=True)[["article_id", "source", "size", *names, "n_used"]]
    table = table.merge(chosen[["article_id", "category", "clickbait"]], on="article_id")
    return table, real_c[real_c["article_id"].isin(ids)], sim_c, retrieval
