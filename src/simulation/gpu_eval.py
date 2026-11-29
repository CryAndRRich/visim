"""GPU parts of the reader-simulation evaluation (run on the GPU server).

    semantic       semantic_mean_cosine of each thread: mean cosine similarity over all pairs of its comments,
                   with multilingual E5 embeddings (intfloat/multilingual-e5-base, mean pooling, "query: "
                   prefix, normalized). Writes data/simulation/generated/real_semantic.csv (every real
                   thread, comments of the first 48 hours) and, for the main run and every --extra-runs folder,
                   <run>/semantic.csv and <run>/relevance.csv (thread means of the cosine of each simulated comment
                   with the article title, cos_title, and with the article body, cos_body: the same quantities as
                   data/processed/comment_relevance.parquet for real comments). With the main run it also writes
                   <run>/frechet.csv: the Frechet distance between the E5 vectors of the real comments of the
                   simulated articles and those of each source (every condition of the run, and the retrieval
                   baseline as a control), with a 95% interval from FRECHET_BOOT article-level bootstrap samples.
    discriminator  PhoBERT (vinai/phobert-base-v2, input segmented with pyvi as for clickbait) fine-tuned to tell
                   real from simulated comments, on the same data and 5-fold split by article as the classic
                   discriminators (evaluate.discriminator_sets); out-of-fold scores in
                   <run>/phobert_discriminator.csv (versus, model, article_id, y, score). Variant `plain` trains on
                   lower-cased text without punctuation or digits (model name with suffix -plain). If the PhoBERT
                   tokenizer cannot be loaded, ViSoBERT (uitnlp/visobert, no segmentation) is used and named.

    python -m src.simulation.gpu_eval                 # both, on data/simulation/generated/main
    python -m src.simulation.gpu_eval --only semantic --extra-runs data/simulation/generated/scale
    python -m src.simulation.gpu_eval --only discriminator --variants raw plain
Then locally: python -m src.simulation.evaluate (it picks the files up).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..classifiers.common import CSV_ENCODING, SEED, run_info
from ..features.embeddings import embed as embed_texts
from ..processing.snapshot import PROCESSED_DIR
from .evaluate import GENERATED, MENTION, discriminator_sets, plain
from .generate import prefer_ipv4
from .prompts import SIM_DIR

EMBEDDER = "intfloat/multilingual-e5-base"
PHOBERT, FALLBACK = "vinai/phobert-base-v2", "uitnlp/visobert"
EPOCHS, LR, BATCH, MAX_LEN = 3, 2e-5, 32, 128
FRECHET_BOOT = 200


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def embed(texts: list[str]) -> np.ndarray:
    return embed_texts([MENTION.sub(" ", str(t)).strip() for t in texts])


def mean_pair_cosine(v: np.ndarray) -> float:
    """Mean cosine over all pairs of unit vectors: (|sum v|^2 - n) / (n (n - 1))."""
    n = len(v)
    if n < 2:
        return float("nan")
    s = v.sum(0)
    return float((s @ s - n) / (n * (n - 1)))


def run_comments(run: Path) -> pd.DataFrame:
    rows = []
    with open(run / "threads.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            rows += [(r["article_id"], r["condition"], x["text"]) for x in r["comments"]]
    return pd.DataFrame(rows, columns=["article_id", "condition", "text"])


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two sets of vectors."""
    from scipy.linalg import sqrtm
    mu = a.mean(0) - b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = sqrtm(ca @ cb)
    if np.iscomplexobj(root):
        root = root.real
    return float(mu @ mu + np.trace(ca + cb - 2 * root))


def frechet_table(real: pd.DataFrame, real_v: np.ndarray, sources: dict[str, tuple[pd.DataFrame, np.ndarray]],
                  n_boot: int = FRECHET_BOOT) -> pd.DataFrame:
    """Per source: distance to the real comments, and an interval from resampling articles (the same articles
    for both sides, each source keyed by the simulated article it stands for)."""
    rng = np.random.default_rng(SEED)
    real_idx = real.groupby("article_id").indices
    rows = []
    for name, (frame, vec) in sources.items():
        idx = frame.groupby("article_id").indices
        arts = sorted(set(idx) & set(real_idx))
        boot = []
        for _ in range(n_boot):
            take = rng.choice(len(arts), len(arts))
            ra = np.concatenate([real_idx[arts[i]] for i in take])
            sa = np.concatenate([idx[arts[i]] for i in take])
            boot.append(frechet(real_v[ra], vec[sa]))
        allr = np.concatenate([real_idx[a] for a in arts])
        alls = np.concatenate([idx[a] for a in arts])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"source": name, "articles": len(arts), "comments_real": len(allr), "comments_source": len(alls),
                     "frechet": frechet(real_v[allr], vec[alls]), "ci_low": lo, "ci_high": hi})
        print(f"frechet {name} done", flush=True)
    return pd.DataFrame(rows)


def semantic(run: Path, extra: list[Path] = (), n_boot: int = FRECHET_BOOT) -> dict:
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["article_id", "text", "within_48h"])
    c = c[c["within_48h"]].reset_index(drop=True)
    c["article_id"] = c["article_id"].astype(str)
    c_v = embed(c["text"].tolist())
    real = pd.DataFrame([{"article_id": a, "semantic_mean_cosine": round(mean_pair_cosine(c_v[idx]), 4)}
                         for a, idx in c.groupby("article_id").indices.items()])
    real.to_csv(GENERATED / "real_semantic.csv", index=False, encoding=CSV_ENCODING)
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title", "sapo", "body"])
    arts["article_id"] = arts["article_id"].astype(str)
    report = {"embedder": EMBEDDER, "real_threads": len(real), "mean_real": round(float(real["semantic_mean_cosine"]
                                                                                          .mean()), 4)}
    main_vectors = None
    for r in [run, *extra]:
        sim = run_comments(r)
        s_v = embed(sim["text"].tolist())
        s = pd.DataFrame([{"article_id": a, "condition": k, "semantic_mean_cosine": round(mean_pair_cosine(s_v[idx]), 4)}
                          for (a, k), idx in sim.groupby(["article_id", "condition"]).indices.items()])
        s.to_csv(r / "semantic.csv", index=False, encoding=CSV_ENCODING)
        a = arts[arts["article_id"].isin(set(sim["article_id"]))].reset_index(drop=True)
        title_v = embed_texts(a["title"].fillna("").tolist(), max_length=64)
        body_v = embed_texts((a["title"].fillna("") + ". " + a["sapo"].fillna("") + " " + a["body"].fillna("")).tolist(),
                             batch=32, max_length=512)
        pos = sim["article_id"].map({x: i for i, x in enumerate(a["article_id"])}).to_numpy()
        rel = sim.assign(cos_title=(s_v * title_v[pos]).sum(1), cos_body=(s_v * body_v[pos]).sum(1))
        rel.groupby(["article_id", "condition"])[["cos_title", "cos_body"]].mean().round(4).reset_index().to_csv(
            r / "relevance.csv", index=False, encoding=CSV_ENCODING)
        report[r.name] = {"simulated_threads": len(s),
                          "mean_by_condition": s.groupby("condition")["semantic_mean_cosine"].mean().round(4).to_dict()}
        if r == run:
            main_vectors = (sim, s_v)
    sim, s_v = main_vectors
    chosen = set(pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"])
    keep = c["article_id"].isin(chosen).to_numpy()
    real_c, real_v = c[keep].reset_index(drop=True), c_v[keep]
    sources = {k: (g.reset_index(drop=True), s_v[g.index.to_numpy()]) for k, g in sim.groupby("condition")}
    ret = pd.read_csv(SIM_DIR / "retrieval.csv", dtype={"article_id": str, "baseline_article_id": str},
                      encoding=CSV_ENCODING)
    base = c.reset_index().merge(ret.rename(columns={"article_id": "target", "baseline_article_id": "article_id"}),
                                 on="article_id")
    sources["retrieval"] = (base[["target"]].rename(columns={"target": "article_id"}), c_v[base["index"].to_numpy()])
    fr = frechet_table(real_c, real_v, sources, n_boot)
    fr.round(4).to_csv(run / "frechet.csv", index=False, encoding=CSV_ENCODING)
    report["frechet"] = fr.round(3).to_dict("records")
    return report


def load_classifier():
    """PhoBERT with pyvi segmentation, or ViSoBERT without it when PhoBERT's tokenizer does not load."""
    from transformers import AutoTokenizer
    try:
        from pyvi import ViTokenizer
        tok = AutoTokenizer.from_pretrained(PHOBERT)
        tok("thử nghiệm")
        return PHOBERT, tok, ViTokenizer.tokenize
    except Exception as e:  # noqa: BLE001 (any loading problem means: use the fallback)
        print(f"PhoBERT unavailable ({type(e).__name__}: {e}); using {FALLBACK}", flush=True)
        return FALLBACK, AutoTokenizer.from_pretrained(FALLBACK), (lambda t: t)


def discriminator(run: Path, variants: list[str] = ("raw",)) -> dict:
    import torch
    from sklearn.model_selection import GroupKFold
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup

    name, tok, segment = load_classifier()
    collate = DataCollatorWithPadding(tok)
    dev = device()

    def encode(texts, labels=None):
        items = []
        for i, t in enumerate(texts):
            item = dict(tok(segment(MENTION.sub(" @user ", str(t)).strip()), truncation=True, max_length=MAX_LEN))
            if labels is not None:
                item["labels"] = int(labels[i])
            items.append(item)
        return items

    def train(texts, labels):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(dev)
        dl = DataLoader(encode(texts, labels), batch_size=BATCH, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        steps = EPOCHS * len(dl)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        model.train()
        for _ in range(EPOCHS):
            for b in dl:
                model(**{k: v.to(dev) for k, v in b.items()}).loss.backward()
                opt.step()
                sch.step()
                opt.zero_grad()
        return model.eval()

    @torch.no_grad()
    def predict(model, texts):
        dl = DataLoader(encode(texts), batch_size=256, collate_fn=collate)
        return np.concatenate([torch.softmax(model(**{k: v.to(dev) for k, v in b.items()}).logits.float(), -1)
                               [:, 1].cpu().numpy() for b in dl])

    began, parts, report = time.time(), [], {"model": name, "epochs": EPOCHS, "lr": LR, "batch": BATCH,
                                             "max_len": MAX_LEN, "seed": SEED, "variants": list(variants)}
    jobs = [(v, versus, d) for v in variants for versus, d in discriminator_sets(run).items()]
    for variant, versus, d in jobs:
        texts = d["text"].tolist() if variant == "raw" else d["text"].map(plain).tolist()
        y, groups = d["y"].to_numpy(), d["article_id"].to_numpy()
        score = np.zeros(len(d))
        for fit, test in GroupKFold(5).split(texts, y, groups):
            model = train([texts[i] for i in fit], y[fit])
            score[test] = predict(model, [texts[i] for i in test])
            del model
            if dev == "cuda":
                torch.cuda.empty_cache()
        model_name = name.split("/")[-1] + ("" if variant == "raw" else f"-{variant}")
        parts.append(pd.DataFrame({"versus": versus, "model": model_name, "article_id": groups, "y": y,
                                   "score": np.round(score, 4)}))
        print(f"{variant} {versus} done, {time.time() - began:.0f} s", flush=True)
    pd.concat(parts).to_csv(run / "phobert_discriminator.csv", index=False, encoding=CSV_ENCODING)
    report["minutes"] = round((time.time() - began) / 60, 1)
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="GPU parts of the simulation evaluation")
    p.add_argument("--run", default=str(GENERATED / "main"))
    p.add_argument("--only", choices=["semantic", "discriminator"])
    p.add_argument("--extra-runs", nargs="*", default=[], help="further run folders for semantic.csv and relevance.csv")
    p.add_argument("--variants", nargs="+", default=["raw", "plain"], choices=["raw", "plain"])
    p.add_argument("--frechet-boot", type=int, default=FRECHET_BOOT)
    a = p.parse_args(argv)
    prefer_ipv4()
    run = Path(a.run)
    report = {**run_info(), "device": device()}
    if a.only != "discriminator":
        report["semantic"] = semantic(run, [Path(x) for x in a.extra_runs], a.frechet_boot)
        print(json.dumps(report["semantic"], ensure_ascii=False), flush=True)
    if a.only != "semantic":
        report["discriminator"] = discriminator(run, a.variants)
    (GENERATED / "gpu_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
