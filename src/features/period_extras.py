"""Thread structure by collection period and stability of the user communities.

- Structure p1 vs p2: per-thread metrics of threads.parquet split by the article's collection period;
  medians, means and Cliff's delta (p2 vs p1; > 0 means larger in p2) with a 95% bootstrap interval and the
  Mann-Whitney p-value.
- Users across periods: users active in p1, in p2 and in both; share of p2 comments written by users already
  seen in p1.
- Louvain stability: Louvain over 10 seeds on the user projection (same graph as src.features.user_graph) and
  on the largest component of the undirected reply graph (src.features.reply_graph); spread of modularity and
  of the number of communities, pairwise NMI between the seeds' partitions.
- Category lift: for the largest communities (seed 42, as stored in users.parquet and reply_centrality.parquet),
  share of each category among the community's comments divided by the category's share among the comments of
  every user in the same graph.

Usage (from the project root; about 15 minutes on a laptop):
    python -m src.features.period_extras [--seeds 10] [--skip-stability]
Output: data/processed/structure_extras.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import normalized_mutual_info_score

from ..processing.snapshot import PROCESSED_DIR
from .reply_graph import _largest_component, build_graph, reply_edges, undirected
from .user_graph import projection

METRICS = ["size", "n_top", "n_replies", "reply_ratio", "n_users", "max_depth_2l", "structural_virality_2l",
           "max_depth_rec", "mean_depth_rec", "structural_virality_rec"]
N_BOOT = 1000
SEED = 42
TOP_COMMUNITIES = 8


def cliffs_delta(a, b) -> float:
    """P(a > b) - P(a < b) over all pairs, from the Mann-Whitney U statistic (ties count half)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def cliffs_delta_ci(a, b, n_boot: int = N_BOOT, seed: int = SEED) -> list:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [cliffs_delta(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n_boot)]
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def structure_by_period(threads: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """threads must have a `period` column (p1, p2)."""
    p1, p2 = threads[threads["period"] == "p1"], threads[threads["period"] == "p2"]
    out = {"threads": {"p1": int(len(p1)), "p2": int(len(p2))},
           "zero_comment_share": {"p1": round(float((p1["size"] == 0).mean()), 4),
                                  "p2": round(float((p2["size"] == 0).mean()), 4)},
           "metrics": {}}
    for subset, (a1, a2) in {"all_threads": (p1, p2),
                             "threads_with_comments": (p1[p1["size"] > 0], p2[p2["size"] > 0])}.items():
        rows = {}
        for m in METRICS:
            x1, x2 = a1[m].dropna().to_numpy(float), a2[m].dropna().to_numpy(float)
            rows[m] = {"median_p1": round(float(np.median(x1)), 4), "median_p2": round(float(np.median(x2)), 4),
                       "mean_p1": round(float(x1.mean()), 4), "mean_p2": round(float(x2.mean()), 4),
                       "cliffs_delta_p2_vs_p1": round(cliffs_delta(x2, x1), 3),
                       "ci95": cliffs_delta_ci(x2, x1, n_boot),
                       "mannwhitney_p": float(f"{mannwhitneyu(x2, x1, alternative='two-sided').pvalue:.3g}")}
        out["metrics"][subset] = rows
    return out


def users_across_periods(comments: pd.DataFrame) -> dict:
    """comments must have `period`."""
    by = comments.groupby("user_hash")["period"].agg(set)
    in1, in2 = by.map(lambda s: "p1" in s), by.map(lambda s: "p2" in s)
    both = in1 & in2
    p2c = comments[comments["period"] == "p2"]
    returning = set(by.index[in1])
    return {"users_p1": int(in1.sum()), "users_p2": int(in2.sum()), "users_both": int(both.sum()),
            "share_of_all_users_in_both": round(float(both.mean()), 4),
            "share_of_p1_users_seen_in_p2": round(float(both.sum() / in1.sum()), 4),
            "share_of_p2_users_seen_in_p1": round(float(both.sum() / in2.sum()), 4),
            "share_of_p2_comments_by_p1_users": round(float(p2c["user_hash"].isin(returning).mean()), 4),
            "share_of_all_comments_by_users_in_both": round(float(comments["user_hash"].isin(set(by.index[both])).mean()), 4)}


def louvain_stability(g: nx.Graph, seeds) -> dict:
    nodes = sorted(g)
    runs, labels = [], []
    for seed in seeds:
        t0 = time.time()
        parts = nx.community.louvain_communities(g, weight="weight", seed=seed)
        q = nx.community.modularity(g, parts, weight="weight")
        member = {u: i for i, p in enumerate(parts) for u in p}
        labels.append([member[u] for u in nodes])
        runs.append({"seed": int(seed), "modularity": round(float(q), 4), "communities": len(parts),
                     "largest": max(len(p) for p in parts), "seconds": round(time.time() - t0, 1)})
    nmi = [normalized_mutual_info_score(a, b) for a, b in itertools.combinations(labels, 2)]
    q = [r["modularity"] for r in runs]
    k = [r["communities"] for r in runs]
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "runs": runs,
            "modularity": {"mean": round(float(np.mean(q)), 4), "sd": round(float(np.std(q, ddof=1)), 4),
                           "min": min(q), "max": max(q)},
            "communities": {"min": min(k), "max": max(k), "median": float(np.median(k))},
            "pairwise_nmi": {"mean": round(float(np.mean(nmi)), 4), "min": round(float(np.min(nmi)), 4),
                             "max": round(float(np.max(nmi)), 4), "pairs": len(nmi)}}


def category_lift(comments: pd.DataFrame, membership: pd.Series, top: int = TOP_COMMUNITIES) -> dict:
    """comments must have `category`; membership: user_hash -> community id (0 = largest)."""
    c = comments[comments["user_hash"].isin(membership.index)].copy()
    c["community"] = c["user_hash"].map(membership)
    base = c["category"].value_counts(normalize=True)
    out = {"base_share": {k: round(float(v), 4) for k, v in base.sort_index().items()}, "communities": []}
    sizes = membership.value_counts().sort_index().sort_values(ascending=False, kind="stable")
    for cid in sizes.index[:top]:
        g = c[c["community"] == cid]
        share = g["category"].value_counts(normalize=True).reindex(base.index, fill_value=0)
        lift = (share / base).sort_values(ascending=False)
        out["communities"].append({
            "community": int(cid), "users": int(sizes[cid]), "comments": int(len(g)),
            "category_share": {k: round(float(share[k]), 4) for k in lift.index},
            "lift": {k: round(float(v), 3) for k, v in lift.items()},
            "top_category": lift.index[0], "top_lift": round(float(lift.iloc[0]), 3)})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Thread structure by period and community stability")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--skip-stability", action="store_true")
    a = p.parse_args(argv)
    d = PROCESSED_DIR
    articles = pd.read_parquet(d / "articles.parquet", columns=["article_id", "category", "period"])
    threads = pd.read_parquet(d / "threads.parquet").merge(articles[["article_id", "period"]], on="article_id")
    comments = pd.read_parquet(d / "comments.parquet").merge(articles, on="article_id")
    out = {"structure_by_period": structure_by_period(threads), "users_across_periods": users_across_periods(comments)}

    users = pd.read_parquet(d / "users.parquet")
    proj_member = users.dropna(subset=["community"]).set_index("user_hash")["community"].astype(int)
    reply = pd.read_parquet(d / "reply_centrality.parquet")
    reply_member = reply.dropna(subset=["community"]).set_index("user_hash")["community"].astype(int)
    out["category_lift"] = {"user_projection": category_lift(comments, proj_member),
                            "reply_graph": category_lift(comments, reply_member)}
    if not a.skip_stability:
        seeds = list(range(SEED, SEED + a.seeds))
        out["louvain_stability"] = {"seeds": seeds}
        ug = _largest_component(undirected(build_graph(reply_edges(comments))))
        out["louvain_stability"]["reply_graph_lcc"] = louvain_stability(ug, seeds)
        print("reply graph done", flush=True)
        out["louvain_stability"]["user_projection"] = louvain_stability(projection(comments), seeds)
    (d / "structure_extras.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "category_lift"}, indent=2, ensure_ascii=False)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
