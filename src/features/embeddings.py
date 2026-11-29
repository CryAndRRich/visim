"""Sentence embeddings of articles and comments (multilingual E5, GPU server).

Writes to data/processed/:
    comment_relevance.parquet  comment_id, cos_title, cos_body: cosine between the comment and the title of its
                               article, and between the comment and the article body (title + sapo + body, first
                               512 tokens). Thread means (src.analysis.thread_sentiment) tell whether readers
                               react to the headline or to the article.
    article_embeddings.npz     article_id; body: article vector (as above); early: mean of the vectors of the
                               first EARLY_K comments of the first 48 hours, renormalized (zeros when the article has
                               no comment). float16, unit length. Used to match articles by topic (clickbait
                               effect), to pick similar earlier articles (reader simulation, condition D) and as
                               early-comment features (early controversy).

    python -m src.features.embeddings          # about 10 minutes on a GPU for 60,000 comments
Model and settings as in src.simulation.gpu_eval: intfloat/multilingual-e5-base, "query: " prefix, mean pooling.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time

import numpy as np
import pandas as pd

from ..processing.snapshot import PROCESSED_DIR

EMBEDDER = "intfloat/multilingual-e5-base"
EARLY_K = 10
MENTION = re.compile(r"@USER_[0-9a-f]+\s*:?", re.IGNORECASE)
RELEVANCE = PROCESSED_DIR / "comment_relevance.parquet"
ARTICLE_VECTORS = PROCESSED_DIR / "article_embeddings.npz"


def embed(texts: list[str], batch: int = 128, max_length: int = 256) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(EMBEDDER)
    model = AutoModel.from_pretrained(EMBEDDER).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok([f"query: {t}" for t in texts[i:i + batch]], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 768), np.float32)


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


def early_means(comments: pd.DataFrame, vectors: np.ndarray, ids: list, k: int = EARLY_K) -> np.ndarray:
    """Per article in `ids`: unit mean of the vectors of its first k comments of the first 48 hours (by time)."""
    c = comments.assign(_row=np.arange(len(comments)))
    c = c[c["within_48h"]].sort_values(["article_id", "created_at", "comment_id"])
    first = c.groupby("article_id").head(k)
    out = np.zeros((len(ids), vectors.shape[1]), np.float32)
    pos = {a: i for i, a in enumerate(ids)}
    for aid, rows in first.groupby("article_id")["_row"]:
        if aid in pos:
            out[pos[aid]] = vectors[rows.to_numpy()].mean(0)
    return unit(out)


def run() -> dict:
    from ..simulation.generate import prefer_ipv4
    prefer_ipv4()
    began = time.time()
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title", "sapo", "body"])
    a["article_id"] = a["article_id"].astype(str)
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet",
                        columns=["comment_id", "article_id", "text", "created_at", "within_48h"])
    c["article_id"] = c["article_id"].astype(str)
    title_v = embed(a["title"].fillna("").tolist(), max_length=64)
    body_v = embed((a["title"].fillna("") + ". " + a["sapo"].fillna("") + " " + a["body"].fillna("")).tolist(),
                   batch=32, max_length=512)
    com_v = embed([MENTION.sub(" ", str(t)).strip() for t in c["text"]])
    pos = {aid: i for i, aid in enumerate(a["article_id"])}
    idx = c["article_id"].map(pos).to_numpy()
    rel = pd.DataFrame({"comment_id": c["comment_id"].astype(str),
                        "cos_title": np.round((com_v * title_v[idx]).sum(1), 4),
                        "cos_body": np.round((com_v * body_v[idx]).sum(1), 4)})
    rel.to_parquet(RELEVANCE, index=False)
    ids = a["article_id"].tolist()
    early = early_means(c, com_v, ids)
    np.savez_compressed(ARTICLE_VECTORS, article_id=np.array(ids), body=body_v.astype(np.float16),
                        early=early.astype(np.float16), early_k=EARLY_K)
    return {"embedder": EMBEDDER, "articles": len(a), "comments": len(c), "early_k": EARLY_K,
            "mean_cos_title": round(float(rel["cos_title"].mean()), 4),
            "mean_cos_body": round(float(rel["cos_body"].mean()), 4),
            "minutes": round((time.time() - began) / 60, 1)}


def load_article_vectors() -> tuple[list, np.ndarray, np.ndarray]:
    """(article ids, body vectors, early-comment vectors) as float32."""
    z = np.load(ARTICLE_VECTORS)
    return [str(x) for x in z["article_id"]], z["body"].astype(np.float32), z["early"].astype(np.float32)


def main(argv=None) -> int:
    argparse.ArgumentParser(description="E5 embeddings of articles and comments").parse_args(argv)
    report = run()
    (PROCESSED_DIR / "embeddings_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
