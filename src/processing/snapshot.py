"""Freeze the crawled data into data/processed/.

The processed data contains every article whose comments were fetched (`comments_status = 'done'`)
plus the articles without a comment box, as they were when the data was frozen (13/10/2026: 1,244
articles, 20,468 comments). Collection has stopped and the raw crawl output is no longer kept; this
module documents how the processed files were made from the crawler output (data/raw/).

A second collection period can be added later: the crawler is run again with `--exclude-processed` (into an
empty data/raw/), then `--merge` appends its finished articles to the frozen data. Every article gets a
`period` column: p1 for the first frozen data, p2 for the articles added by the merge. Rows of the first
period are not changed.

Usage (from the project root):
    python -m src.processing.snapshot                          # first freeze (refuses to overwrite)
    python -m src.processing.snapshot --merge --period p2 --min-published 2026-10-12
                                                               # append data/raw/ as period p2

Output in data/processed/:
    articles.parquet   one row per article
    comments.parquet   one row per comment, with `within_48h`
    manifest.json      creation time, counts, checksum of the article id list (per period after a merge)
    stats.json         descriptive statistics (no text), overall and per period
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ..crawler import config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTICLE_COLUMNS = ["article_id", "url", "category", "category_path", "title", "sapo", "body", "published_at",
                   "article_type", "word_count", "comment_enabled", "internal_links", "tags", "crawled_at"]


def load_raw(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    db = sqlite3.connect(str(data_dir / "state.sqlite3"))
    state = pd.read_sql_query(
        "SELECT article_id, comments_status, n_comments, api_totalitem, comments_fetched_at FROM articles "
        "WHERE comments_status IN ('done', 'no_comment_box')", db)
    excluded = dict(db.execute("SELECT comments_status, COUNT(*) FROM articles "
                               "WHERE comments_status NOT IN ('done', 'no_comment_box') GROUP BY 1").fetchall())
    db.close()
    keep = set(state["article_id"])

    records = {}
    with open(data_dir / "articles.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            if a["article_id"] in keep and a["article_id"] not in records:
                records[a["article_id"]] = {k: a.get(k) for k in ARTICLE_COLUMNS}
    articles = pd.DataFrame(list(records.values()), columns=ARTICLE_COLUMNS)
    articles = articles.merge(state, on="article_id", how="inner").sort_values("article_id").reset_index(drop=True)

    rows = []
    for aid in articles.loc[articles["comments_status"] == "done", "article_id"]:
        path = data_dir / "comments" / f"{aid}.jsonl"
        with open(path, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f)
    comments = pd.DataFrame(rows)
    return articles, comments, excluded


def add_comment_age(articles: pd.DataFrame, comments: pd.DataFrame) -> pd.DataFrame:
    pub = articles.set_index("article_id")["published_at"].map(datetime.fromisoformat)
    created = comments["created_at"].map(datetime.fromisoformat)
    age = created - comments["article_id"].map(pub)
    comments = comments.copy()
    comments["hours_after_publish"] = age.map(lambda d: round(d.total_seconds() / 3600, 3))
    comments["within_48h"] = age <= timedelta(hours=48)
    return comments


def describe(articles: pd.DataFrame, comments: pd.DataFrame) -> dict:
    done = articles[articles["comments_status"] == "done"]
    per_article = comments.groupby("article_id").size().reindex(done["article_id"], fill_value=0)
    cat = done.assign(n=per_article.values).groupby("category")["n"]
    users = comments.groupby("user_hash")["article_id"].nunique()
    per_user = comments.groupby("user_hash").size().sort_values(ascending=False)
    top1 = max(1, len(per_user) // 100)
    return {
        "articles": int(len(articles)),
        "articles_with_comments_fetched": int(len(done)),
        "articles_without_comment_box": int((articles["comments_status"] == "no_comment_box").sum()),
        "comments": int(len(comments)),
        "replies": int(comments["is_reply"].sum()),
        "replies_with_mention": int((comments["is_reply"] & comments["mention_user_hash"].notna()).sum()),
        "users": int(comments["user_hash"].nunique()),
        "users_in_at_least_2_articles": int((users >= 2).sum()),
        "users_in_at_least_5_articles": int((users >= 5).sum()),
        "comment_share_of_top_1pct_users": round(float(per_user.iloc[:top1].sum() / len(comments)), 4),
        "published_from": str(articles["published_at"].min()),
        "published_to": str(articles["published_at"].max()),
        "comments_per_article": {
            "median": float(per_article.median()), "mean": round(float(per_article.mean()), 2),
            "max": int(per_article.max()), "zero": int((per_article == 0).sum()),
            "at_least_10": int((per_article >= 10).sum()), "at_least_15": int((per_article >= 15).sum()),
        },
        "comments_within_48h_share": round(float(comments["within_48h"].mean()), 4),
        "comment_count_vs_api_totalitem": [int(done["n_comments"].sum()), int(done["api_totalitem"].sum())],
        "by_category": {
            k: {"articles": int(g.size), "comments": int(g.sum()), "median": float(g.median()),
                "at_least_15": int((g >= 15).sum())} for k, g in cat
        },
        "articles_by_publish_date": {k: int(v) for k, v in
                                     articles["published_at"].str[:10].value_counts().sort_index().items()},
    }


def manifest_of(articles: pd.DataFrame, stats: dict, excluded: dict, **extra) -> dict:
    ids = ",".join(str(i) for i in articles["article_id"])
    return {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "created_by": "src/processing/snapshot.py",
        "articles": stats["articles"],
        "comments": stats["comments"],
        "article_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "excluded_articles_by_status": excluded,
        **extra,
    }


def merge_frames(old_a: pd.DataFrame, old_c: pd.DataFrame, new_a: pd.DataFrame, new_c: pd.DataFrame,
                 period: str, min_published: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Append new articles (and their comments) to the frozen data. Articles already frozen are skipped,
    as are new articles published before `min_published` (Vietnam date, YYYY-MM-DD). Old rows are unchanged
    (their period is p1 when they had none)."""
    old_a = old_a.copy()
    if "period" not in old_a:
        old_a["period"] = "p1"
    if period in set(old_a["period"]):
        raise ValueError(f"period {period} is already in the frozen data")
    new_a = new_a[~new_a["article_id"].isin(set(old_a["article_id"]))].copy()
    dropped_early = 0
    if min_published:
        vn = pd.to_datetime(new_a["published_at"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh").dt.strftime("%Y-%m-%d")
        dropped_early = int((vn < min_published).sum())
        new_a = new_a[(vn >= min_published).to_numpy()]
    new_a["period"] = period
    new_c = new_c[new_c["article_id"].isin(set(new_a["article_id"]))]
    if new_c["comment_id"].isin(set(old_c["comment_id"])).any():
        raise ValueError("new comments repeat comment ids of the frozen data")
    missing = [c for c in old_a.columns if c not in new_a.columns]
    if missing:
        raise ValueError(f"new articles lack columns {missing}")
    articles = pd.concat([old_a, new_a[old_a.columns]], ignore_index=True).sort_values("article_id")
    comments = pd.concat([old_c, new_c[old_c.columns]], ignore_index=True)
    info = {"period": period, "new_articles": int(len(new_a)), "new_comments": int(len(new_c)),
            "new_articles_before_min_published": dropped_early}
    return articles.reset_index(drop=True), comments.reset_index(drop=True), info


def merge_snapshot(period: str, data_dir: Path = None, min_published: str | None = None) -> dict:
    """Append the crawler output in data_dir (a second collection period) to data/processed/."""
    data_dir = data_dir or config.DATA_DIR
    out = PROCESSED_DIR
    old_a = pd.read_parquet(out / "articles.parquet")
    old_c = pd.read_parquet(out / "comments.parquet")
    new_a, new_c, excluded = load_raw(data_dir)
    new_c = add_comment_age(new_a, new_c)
    articles, comments, info = merge_frames(old_a, old_c, new_a, new_c, period, min_published)
    articles.to_parquet(out / "articles.parquet", index=False)
    comments.to_parquet(out / "comments.parquet", index=False)
    stats = describe(articles, comments)
    p_of = articles.set_index("article_id")["period"]
    stats["by_period"] = {p: describe(articles[articles["period"] == p],
                                      comments[comments["article_id"].map(p_of) == p])
                          for p in sorted(articles["period"].unique())}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    previous = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    per_period = {p: hashlib.sha256(",".join(str(i) for i in g["article_id"]).encode()).hexdigest()
                  for p, g in articles.groupby("period")}
    manifest = manifest_of(articles, stats, excluded, merge=info, article_ids_sha256_by_period=per_period,
                           previous=previous)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def create_snapshot(data_dir: Path = None, force: bool = False) -> dict:
    data_dir = data_dir or config.DATA_DIR
    out = PROCESSED_DIR
    if (out / "articles.parquet").exists() and not force:
        raise FileExistsError(f"{out} already holds the frozen data; use --force to overwrite")
    articles, comments, excluded = load_raw(data_dir)
    comments = add_comment_age(articles, comments)
    out.mkdir(parents=True, exist_ok=True)
    articles.to_parquet(out / "articles.parquet", index=False)
    comments.to_parquet(out / "comments.parquet", index=False)
    stats = describe(articles, comments)
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    ids = ",".join(str(i) for i in articles["article_id"])
    manifest = {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "created_by": "src/processing/snapshot.py",
        "articles": stats["articles"],
        "comments": stats["comments"],
        "article_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "excluded_articles_by_status": excluded,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Freeze the crawled data into data/processed/")
    parser.add_argument("--force", action="store_true", help="overwrite the frozen data")
    parser.add_argument("--merge", action="store_true", help="append data/raw/ to the frozen data as a new period")
    parser.add_argument("--period", default="p2", help="period name of the merged articles (with --merge)")
    parser.add_argument("--min-published", help="with --merge: drop new articles published before this "
                                                "Vietnam date (YYYY-MM-DD)")
    args = parser.parse_args(argv)
    if args.merge:
        print(json.dumps(merge_snapshot(args.period, min_published=args.min_published), indent=2))
        return 0
    try:
        manifest = create_snapshot(force=args.force)
    except FileExistsError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
