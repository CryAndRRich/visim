from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from ..classifiers.common import CSV_ENCODING, SEED, TASKS_DIR, run_info
from ..processing.snapshot import PROCESSED_DIR
from .prompts import SIM_DIR

CUTOFF = "2026-10-13"
MIN_COMMENTS = 15
N_ARTICLES = 200
N_EXAMPLES = 10
EXAMPLE_WORDS = (5, 60)
MIN_EARLIER = 5
METRICS = ["size", "reply_ratio", "max_depth_rec", "structural_virality_rec", "p_neg", "p_uncivil", "polarization"]


def article_table() -> pd.DataFrame:
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "category", "published_at",
                                                                     "comments_status"])
    a = a[a["comments_status"] == "done"].drop(columns="comments_status")
    t = pd.read_parquet(PROCESSED_DIR / "threads.parquet", columns=["article_id", "n_users", *METRICS[:4]])
    s = pd.read_parquet(PROCESSED_DIR / "thread_sentiment.parquet", columns=["article_id", *METRICS[4:]])
    cb = pd.read_csv(TASKS_DIR / "clickbait" / "corpus_labels.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    for d in (a, t, s):
        d["article_id"] = d["article_id"].astype(str)
    df = (a.merge(t, on="article_id").merge(s, on="article_id", how="left")
           .merge(cb.rename(columns={"id": "article_id", "label": "clickbait", "score": "clickbait_score"}),
                  on="article_id"))
    df["published"] = pd.to_datetime(df["published_at"], utc=True)
    df["date_vn"] = df["published"].dt.tz_convert("Asia/Ho_Chi_Minh").dt.strftime("%Y-%m-%d")
    return df.sort_values("published").reset_index(drop=True)


COLUMNS = ["article_id", "category", "published_at", "clickbait", "clickbait_score", "size", "n_users"]


def select(df: pd.DataFrame) -> pd.DataFrame:
    pool = df[(df["date_vn"] >= CUTOFF) & (df["size"] >= MIN_COMMENTS)]
    cb = pool[pool["clickbait"] == 1]
    rest = pool[pool["clickbait"] == 0]
    n_rest = max(N_ARTICLES - len(cb), 0)
    sizes = rest.groupby("category").size().to_dict()
    quota, left = {c: 0 for c in sizes}, min(n_rest, len(rest))
    while left > 0:
        for c in sorted(sizes):
            if left and quota[c] < sizes[c]:
                quota[c] += 1
                left -= 1
    rng = np.random.default_rng(SEED)
    picked = [g.iloc[np.sort(rng.choice(len(g), quota[c], replace=False))] for c, g in rest.groupby("category")]
    return pd.concat([cb, *picked]).sort_values("published")[COLUMNS].reset_index(drop=True)


def usable_comments(article_ids: set) -> pd.DataFrame:
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet",
                        columns=["comment_id", "article_id", "text", "within_48h"])
    c["article_id"] = c["article_id"].astype(str)
    c = c[c["article_id"].isin(article_ids) & c["within_48h"]]
    words = c["text"].str.split().str.len()
    return c[(words >= EXAMPLE_WORDS[0]) & (words <= EXAMPLE_WORDS[1]) & ~c["text"].str.contains("@USER_")]


def retrieved_examples(df: pd.DataFrame, targets: pd.DataFrame, chosen: set) -> pd.DataFrame:
    from ..features.embeddings import ARTICLE_VECTORS, load_article_vectors
    if not ARTICLE_VECTORS.exists():
        return pd.DataFrame(columns=["article_id", "rank", "source_article_id", "comment_id", "cosine"])
    ids, body, _ = load_article_vectors()
    pos = {a: i for i, a in enumerate(ids)}
    early = df[(df["date_vn"] < CUTOFF) & ~df["article_id"].isin(chosen) & df["article_id"].isin(pos)]
    com = usable_comments(set(early["article_id"]))
    one = com.groupby("article_id").sample(1, random_state=SEED).set_index("article_id")["comment_id"]
    early = early[early["article_id"].isin(one.index)]
    mat = body[[pos[a] for a in early["article_id"]]]
    rows = []
    for t in targets.itertuples():
        sim = mat @ body[pos[t.article_id]]
        for r, j in enumerate(np.argsort(-sim)[:N_EXAMPLES], 1):
            src = early["article_id"].iloc[j]
            rows.append({"article_id": t.article_id, "rank": r, "source_article_id": src,
                         "comment_id": one[src], "cosine": round(float(sim[j]), 4)})
    return pd.DataFrame(rows)


def examples(df: pd.DataFrame, chosen: set) -> pd.DataFrame:
    comments = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "text"])
    comments["article_id"] = comments["article_id"].astype(str)
    outside = df[~df["article_id"].isin(chosen)]
    early = outside[outside["date_vn"] < CUTOFF]
    short = [cat for cat in df["category"].unique() if early["category"].eq(cat).sum() < 3 * N_EXAMPLES]
    fallback = pd.concat([outside[outside["category"] == cat].head(3 * N_EXAMPLES) for cat in short] or
                         [outside.iloc[:0]])
    early = pd.concat([early[~early["category"].isin(short)], fallback])[["article_id", "category"]]
    c = comments.merge(early, on="article_id")
    words = c["text"].str.split().str.len()
    c = c[(words >= EXAMPLE_WORDS[0]) & (words <= EXAMPLE_WORDS[1]) & ~c["text"].str.contains("@USER_")]
    rng = np.random.default_rng(SEED)
    rows = []
    for cat, g in c.groupby("category"):
        per_article = g.groupby("article_id").sample(1, random_state=SEED)
        take = per_article.iloc[np.sort(rng.choice(len(per_article), N_EXAMPLES, replace=False))]
        rows.append(take[["category", "article_id", "comment_id"]].assign(before_cutoff=cat not in short))
    return pd.concat(rows, ignore_index=True)


def baselines(df: pd.DataFrame, chosen_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    chosen = set(chosen_df["article_id"])
    outside = df[~df["article_id"].isin(chosen)]
    retrieval, means = [], []
    for r in chosen_df.itertuples():
        pub = df.loc[df["article_id"] == r.article_id, "published"].iloc[0]
        earlier = outside[(outside["category"] == r.category) & (outside["published"] < pub)]
        if len(earlier):
            gap = (earlier["size"] - r.size).abs()
            best = earlier.assign(gap=gap).sort_values(["gap", "published"], ascending=[True, False]).iloc[0]
            retrieval.append({"article_id": r.article_id, "baseline_article_id": best["article_id"],
                              "size": r.size, "baseline_size": int(best["size"])})
        big = earlier[earlier["size"] >= MIN_COMMENTS]
        fallback = len(big) < MIN_EARLIER
        if fallback:
            big = outside[(outside["category"] == r.category) & (outside["size"] >= MIN_COMMENTS)]
        means.append({"article_id": r.article_id, "n_used": len(big), "earlier_only": not fallback,
                      **big[METRICS].mean().round(4).to_dict()})
    return pd.DataFrame(retrieval), pd.DataFrame(means)


def run() -> dict:
    df = article_table()
    chosen = select(df)
    in_set = set(chosen["article_id"])
    ex = examples(df, in_set)
    retrieval, means = baselines(df, chosen)
    retrieved = retrieved_examples(df, chosen, in_set)
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    for name, t in {"articles.csv": chosen, "examples.csv": ex, "retrieval.csv": retrieval,
                    "category_means.csv": means, "examples_retrieved.csv": retrieved}.items():
        t.to_csv(SIM_DIR / name, index=False, encoding=CSV_ENCODING)
    summary = {
        **run_info(), "cutoff": CUTOFF, "min_comments": MIN_COMMENTS,
        "retrieved_examples": int(len(retrieved)),
        "retrieved_mean_cosine": round(float(retrieved["cosine"].mean()), 4) if len(retrieved) else None,
        "articles": len(chosen), "clickbait": int(chosen["clickbait"].sum()),
        "by_category": chosen.groupby("category")["clickbait"].agg(["size", "sum"]).rename(
            columns={"size": "articles", "sum": "clickbait"}).to_dict("index"),
        "comments_to_generate": int(chosen["size"].sum()),
        "size_median_max": [float(chosen["size"].median()), int(chosen["size"].max())],
        "examples": len(ex), "retrieval_found": len(retrieval),
        "retrieval_size_gap_median": float((retrieval["size"] - retrieval["baseline_size"]).abs().median()),
        "examples_from_earliest_articles_instead_of_before_cutoff": sorted(ex.loc[~ex["before_cutoff"], "category"].unique()),
        "retrieval_missing": sorted(set(chosen["article_id"]) - set(retrieval["article_id"])),
        "category_mean_not_earlier_only": int((~means["earlier_only"]).sum()),
    }
    (SIM_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    global CUTOFF, N_ARTICLES
    p = argparse.ArgumentParser(description="Select articles, examples and baselines for the simulation")
    p.add_argument("--cutoff", default=CUTOFF, help="Vietnam date: simulated articles from this date, examples before")
    p.add_argument("--n", type=int, default=N_ARTICLES, help="number of simulated articles")
    a = p.parse_args(argv)
    CUTOFF, N_ARTICLES = a.cutoff, a.n
    print(json.dumps(run(), indent=2, default=int))
    return 0


if __name__ == "__main__":
    sys.exit(main())
