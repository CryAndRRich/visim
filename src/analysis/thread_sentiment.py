"""Sentiment, incivility and content metrics of each comment thread.

Comment labels come from data/tasks/<task>/corpus_labels.csv (final model of each task; dev items keep
their dev label). Sentiment rows carry the model's class probabilities (p_neg, p_neu, p_pos) and incivility
rows the model's P(uncivil) (`score`). For a set of comments:
    p_neg            mean P(negative) over the comments
    p_uncivil        mean P(uncivil)
    polarization     variance of P(pos) - P(neg) over the comments
    neg_reply_share  mean P(negative) over the replies only (a proxy for conflict between readers; NaN without
                     replies)
    *_hard           the same from hard labels: share of comments labelled negative / uncivil, variance of
                     s_i = +1 (pos), 0 (neu), -1 (neg), share of replies labelled negative
    title_complaint  share of comments that complain about the headline (keyword rule TITLE_COMPLAINT)
    cos_title, cos_body, title_minus_body
                     mean cosine of the comments' E5 embeddings with the article title and with the article body,
                     and their difference (comments about the headline rather than the article), when
                     data/processed/comment_relevance.parquet exists (src.features.embeddings, GPU server)
When the sentiment label file has no probabilities (older format), the soft metrics fall back to the hard ones.

Threads are measured on the comments of the first 48 hours (`within_48h`), like threads.parquet;
`--all-comments` uses every comment.

Usage (from the project root):
    python -m src.analysis.thread_sentiment   # writes data/processed/thread_sentiment.parquet
    python -m src.analysis.thread_sentiment --complaint-sample 100
        writes results/title_complaint_check.csv (id, text, empty verdict): comments the keyword rule flags, to
        check by reading (verdict 1 = complains about the headline, 0 = not); summarised with
        --complaint-summary (precision of the rule)
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

from ..classifiers.common import CSV_ENCODING, TASKS_DIR
from ..processing.snapshot import PROCESSED_DIR

POLARITY = {"neg": -1, "neu": 0, "pos": 1}
RELEVANCE = PROCESSED_DIR / "comment_relevance.parquet"
TITLE_COMPLAINT = re.compile(
    r"giật\s*tít|tít\s*giật|giật\s*gân|câu\s*(?:view|like|click|tương\s*tác)|clickbait|click\s*bait|"
    r"đặt\s*tít|(?:cái|cách\s*đặt|đọc)\s*tít|tít\s*(?:bài|báo)|tiêu\s*đề|title", re.IGNORECASE)
SOFT = ["p_neg", "p_uncivil", "polarization", "neg_reply_share"]


def comment_labels() -> pd.DataFrame:
    """comment_id, sentiment, polarity, uncivil (0/1), prob_neg, prob_pos, prob_uncivil (NaN when not kept)."""
    read = lambda t: pd.read_csv(TASKS_DIR / t / "corpus_labels.csv", dtype={"id": str, "label": str},
                                 encoding=CSV_ENCODING, keep_default_na=False)
    s = read("sentiment").rename(columns={"id": "comment_id", "label": "sentiment"})
    u = read("incivility").rename(columns={"id": "comment_id", "label": "uncivil", "score": "prob_uncivil"})
    s = s.rename(columns={"p_neg": "prob_neg", "p_pos": "prob_pos"})
    for col in ("prob_neg", "prob_pos"):
        if col not in s:
            s[col] = np.nan
    out = s[["comment_id", "sentiment", "prob_neg", "prob_pos"]].merge(
        u[["comment_id", "uncivil", "prob_uncivil"]], on="comment_id", how="outer", validate="1:1")
    if out[["sentiment", "uncivil"]].isna().any().any():
        raise ValueError("sentiment and incivility corpus labels cover different comments")
    out["polarity"] = out["sentiment"].map(POLARITY)
    out["uncivil"] = out["uncivil"].astype(int)
    for col in ("prob_neg", "prob_pos", "prob_uncivil"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def labelled_comments(comments: pd.DataFrame | None = None) -> pd.DataFrame:
    """comments.parquet joined with the comment labels."""
    if comments is None:
        comments = pd.read_parquet(PROCESSED_DIR / "comments.parquet")
    labels = comment_labels().rename(columns={"comment_id": "_key"})
    out = comments.assign(_key=comments["comment_id"].astype(str)).merge(labels, on="_key", how="left")
    out = out.drop(columns="_key")  # comment_id and parent_id keep their original type for the tree code
    if out["sentiment"].isna().any():
        raise ValueError(f"{int(out['sentiment'].isna().sum())} comments without labels")
    return out


def sentiment_metrics(group: pd.DataFrame) -> dict:
    """Hard-label metrics (used for the early-comment features of early controversy prediction)."""
    n = len(group)
    if n == 0:
        return {"p_neg": np.nan, "p_uncivil": np.nan, "polarization": np.nan}
    return {"p_neg": float((group["sentiment"] == "neg").mean()),
            "p_uncivil": float(group["uncivil"].mean()),
            "polarization": float(group["polarity"].var(ddof=0))}


def soft_metrics(group: pd.DataFrame) -> dict:
    """Probability-based metrics plus the hard versions (suffix _hard), headline complaints and relevance."""
    hard = sentiment_metrics(group)
    out = {f"{k}_hard": v for k, v in hard.items()}
    if len(group) == 0:
        return {**out, **{k: np.nan for k in SOFT}, "neg_reply_share_hard": np.nan, "title_complaint": np.nan,
                "cos_title": np.nan, "cos_body": np.nan, "title_minus_body": np.nan}
    replies = group[group["is_reply"].astype(bool)]
    out["neg_reply_share_hard"] = float((replies["sentiment"] == "neg").mean()) if len(replies) else np.nan
    has_prob = group["prob_neg"].notna().all() and group["prob_pos"].notna().all()
    if has_prob:
        out["p_neg"] = float(group["prob_neg"].mean())
        out["polarization"] = float((group["prob_pos"] - group["prob_neg"]).var(ddof=0))
        out["neg_reply_share"] = float(replies["prob_neg"].mean()) if len(replies) else np.nan
    else:
        out["p_neg"], out["polarization"] = hard["p_neg"], hard["polarization"]
        out["neg_reply_share"] = out["neg_reply_share_hard"]
    out["p_uncivil"] = (float(group["prob_uncivil"].mean()) if group["prob_uncivil"].notna().all()
                        else hard["p_uncivil"])
    out["title_complaint"] = float(group["text"].astype(str).str.contains(TITLE_COMPLAINT).mean())
    for col in ("cos_title", "cos_body"):
        out[col] = float(group[col].mean()) if col in group and group[col].notna().any() else np.nan
    out["title_minus_body"] = out["cos_title"] - out["cos_body"]
    return out


def build(within_48h: bool = True) -> tuple[pd.DataFrame, bool]:
    """One row per article with comments fetched; returns (table, probabilities_available)."""
    articles = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "comments_status"])
    c = labelled_comments()
    if within_48h:
        c = c[c["within_48h"]]
    if RELEVANCE.exists():
        rel = pd.read_parquet(RELEVANCE)
        rel["comment_id"] = rel["comment_id"].astype(str)
        c = c.assign(_key=c["comment_id"].astype(str)).merge(
            rel.rename(columns={"comment_id": "_key"}), on="_key", how="left").drop(columns="_key")
    groups = dict(tuple(c.groupby("article_id")))
    done = articles.loc[articles["comments_status"] == "done", "article_id"]
    table = pd.DataFrame([{"article_id": a, "n_labelled": len(groups.get(a, c.iloc[:0])),
                           **soft_metrics(groups.get(a, c.iloc[:0]))} for a in done])
    return table, bool(c["prob_neg"].notna().all())


COMPLAINT_CHECK = PROCESSED_DIR.parents[1] / "results" / "title_complaint_check.csv"


def complaint_sample(n: int) -> int:
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "text"])
    hits = c[c["text"].astype(str).str.contains(TITLE_COMPLAINT)]
    sheet = hits.sample(min(n, len(hits)), random_state=42).rename(columns={"comment_id": "id"}).assign(verdict="")
    COMPLAINT_CHECK.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(COMPLAINT_CHECK, index=False, encoding=CSV_ENCODING)
    print(f"{len(hits)} comments match the rule; wrote {len(sheet)} to {COMPLAINT_CHECK}")
    return 0


def complaint_summary() -> int:
    v = pd.read_csv(COMPLAINT_CHECK, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    v = v[v["verdict"].str.strip().isin(["0", "1"])]
    print(json.dumps({"checked": int(len(v)), "precision": round(float((v["verdict"].str.strip() == "1").mean()), 3)}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Sentiment, incivility and content metrics per thread")
    p.add_argument("--all-comments", action="store_true", help="use every comment, not only the first 48 hours")
    p.add_argument("--complaint-sample", type=int, help="write a check sheet of N comments flagged by the rule")
    p.add_argument("--complaint-summary", action="store_true", help="precision of the rule from the check sheet")
    a = p.parse_args(argv)
    if a.complaint_sample:
        return complaint_sample(a.complaint_sample)
    if a.complaint_summary:
        return complaint_summary()
    t, soft = build(within_48h=not a.all_comments)
    t.to_parquet(PROCESSED_DIR / "thread_sentiment.parquet", index=False)
    cols = SOFT + [f"{k}_hard" for k in ("p_neg", "p_uncivil", "polarization", "neg_reply_share")] + [
        "title_complaint", "cos_title", "cos_body", "title_minus_body"]
    summary = {"threads": int(len(t)), "threads_with_comments": int((t["n_labelled"] > 0).sum()),
               "window": "all" if a.all_comments else "48h", "probabilities": soft,
               "relevance": RELEVANCE.exists(),
               **{k: {"mean": round(float(t[k].mean()), 4), "median": round(float(t[k].median()), 4)}
                  for k in cols if t[k].notna().any()}}
    (PROCESSED_DIR / "thread_sentiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
