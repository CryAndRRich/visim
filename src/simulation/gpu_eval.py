"""GPU parts of the reader-simulation evaluation (run on the GPU server).

    semantic       semantic_mean_cosine of each thread: mean cosine similarity over all pairs of its comments,
                   with multilingual E5 embeddings (intfloat/multilingual-e5-base, mean pooling, "query: "
                   prefix, normalized). Writes data/simulation/generated/real_semantic.csv (every real
                   thread, comments of the first 48 hours) and, for the main run, every --extra-runs folder and every
                   --rewrite-runs folder, <run>/semantic.csv and <run>/relevance.csv (thread means of the cosine of
                   each simulated comment with the headline it was written under, cos_title, and with the article as
                   shown, cos_body: the same quantities as data/processed/comment_relevance.parquet for real comments;
                   a rewrite run uses the rewritten headline named in its run.json, or the CSV of --titles DIR=CSV).
                   The E5 vectors of the real comments (simulated and retrieval-baseline articles) and of the main and
                   extra runs are saved (src.simulation.frechet: real_e5_vectors.npz, <run>/e5_vectors.npz), and the
                   Frechet tables are computed from them: <run>/frechet.csv and <run>/frechet_diff.csv (Bayesian
                   bootstrap over articles shared by all sources, paired differences, real split-half floor). The
                   tables can be recomputed on a CPU from the saved vectors with `python -m src.simulation.frechet`.
    discriminator  PhoBERT (vinai/phobert-base-v2, input segmented with pyvi as for clickbait) fine-tuned to tell
                   real from simulated comments, on the same data and 5-fold split by article as the classic
                   discriminators (evaluate.discriminator_sets, failed threads left out); out-of-fold scores in
                   <run>/phobert_discriminator.csv (versus, model, article_id, y, score). Variant `plain` trains on
                   lower-cased text without punctuation or digits (model name with suffix -plain). If the PhoBERT
                   tokenizer cannot be loaded, ViSoBERT (uitnlp/visobert, no segmentation) is used and named.

    python -m src.simulation.gpu_eval                 # both, on data/simulation/generated/main
    python -m src.simulation.gpu_eval --only semantic --extra-runs data/simulation/generated/temp10:temp10 \
        data/simulation/generated/ar --rewrite-runs data/simulation/generated/rewrite/*_r*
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

from ..classifiers.common import CSV_ENCODING, ROOT, SEED, run_info
from ..features.embeddings import embed as embed_texts
from ..processing.snapshot import PROCESSED_DIR
from . import evaluate as ev
from . import frechet as fr
from .evaluate import GENERATED, MENTION, discriminator_sets, parse_extra, plain
from .generate import prefer_ipv4
from .prompts import SIM_DIR

EMBEDDER = "intfloat/multilingual-e5-base"
PHOBERT, FALLBACK = "vinai/phobert-base-v2", "uitnlp/visobert"
EPOCHS, LR, BATCH, MAX_LEN = 3, 2e-5, 32, 128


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
    """Every simulated comment of a run (failed threads included: semantic.csv and relevance.csv are per thread, and
    the evaluation drops the failed threads itself)."""
    rows = []
    with open(run / "threads.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            rows += [(r["article_id"], r["condition"], x["id"], x["text"]) for x in r["comments"]]
    return pd.DataFrame(rows, columns=["article_id", "condition", "id", "text"])


def run_titles(run: Path, override: str | None = None) -> dict[str, str]:
    """Headlines a run was generated with: the CSV given as override, else the `titles` file named in run.json
    (rewrite scenario), else none (original headlines)."""
    path = override
    if path is None and (run / "run.json").exists():
        path = json.loads((run / "run.json").read_text(encoding="utf-8")).get("titles")
    if not path:
        return {}
    path = Path(path) if Path(path).exists() else ROOT / path
    t = pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)
    return dict(zip(t["article_id"], t["title"]))


def relevance(sim: pd.DataFrame, s_v: np.ndarray, arts: pd.DataFrame, titles: dict[str, str]) -> pd.DataFrame:
    """Thread means of the cosine of each comment with the headline it was written under (cos_title) and with the
    article as shown (that headline, sapo and body: cos_body)."""
    a = arts[arts["article_id"].isin(set(sim["article_id"]))].reset_index(drop=True)
    a["title"] = a["article_id"].map(titles).fillna(a["title"])
    title_v = embed_texts(a["title"].fillna("").tolist(), max_length=64)
    body_v = embed_texts((a["title"].fillna("") + ". " + a["sapo"].fillna("") + " " + a["body"].fillna("")).tolist(),
                         batch=32, max_length=512)
    pos = sim["article_id"].map({x: i for i, x in enumerate(a["article_id"])}).to_numpy()
    rel = sim.assign(cos_title=(s_v * title_v[pos]).sum(1), cos_body=(s_v * body_v[pos]).sum(1))
    return rel.groupby(["article_id", "condition"])[["cos_title", "cos_body"]].mean().round(4).reset_index()


def semantic(run: Path, extra: list[tuple[Path, str]] = (), rewrite: list[Path] = (),
             titles: dict[str, str] | None = None, n_boot: int = fr.N_BOOT, floor_repeats: int = fr.FLOOR_REPEATS,
             include_failed: bool = False) -> dict:
    """semantic.csv and relevance.csv of every run; E5 vectors of the real comments and of the main and extra runs
    (frechet.VECTORS), then the Frechet tables (src.simulation.frechet)."""
    titles = titles or {}
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "text", "within_48h"])
    c = c[c["within_48h"]].reset_index(drop=True)
    c["article_id"] = c["article_id"].astype(str)
    c_v = embed(c["text"].tolist())
    real = pd.DataFrame([{"article_id": a, "semantic_mean_cosine": round(mean_pair_cosine(c_v[idx]), 4)}
                         for a, idx in c.groupby("article_id").indices.items()])
    real.to_csv(GENERATED / "real_semantic.csv", index=False, encoding=CSV_ENCODING)
    chosen = set(pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"])
    ret = pd.read_csv(SIM_DIR / "retrieval.csv", dtype={"article_id": str, "baseline_article_id": str},
                      encoding=CSV_ENCODING)
    keep = c["article_id"].isin(chosen | set(ret["baseline_article_id"])).to_numpy()
    fr.save_vectors(fr.REAL_VECTORS, c_v[keep], article_id=c.loc[keep, "article_id"],
                    comment_id=c.loc[keep, "comment_id"].astype(str))
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title", "sapo", "body"])
    arts["article_id"] = arts["article_id"].astype(str)
    report = {"embedder": EMBEDDER, "real_threads": len(real), "mean_real": round(float(real["semantic_mean_cosine"]
                                                                                          .mean()), 4)}
    vector_runs = {Path(run), *[Path(p) for p, _ in extra]}
    for r in [Path(run), *[Path(p) for p, _ in extra], *map(Path, rewrite)]:
        sim = run_comments(r)
        s_v = embed(sim["text"].tolist())
        s = pd.DataFrame([{"article_id": a, "condition": k, "semantic_mean_cosine": round(mean_pair_cosine(s_v[idx]), 4)}
                          for (a, k), idx in sim.groupby(["article_id", "condition"]).indices.items()])
        s.to_csv(r / "semantic.csv", index=False, encoding=CSV_ENCODING)
        shown = run_titles(r, titles.get(str(r)))
        relevance(sim, s_v, arts, shown).to_csv(r / "relevance.csv", index=False, encoding=CSV_ENCODING)
        if r in vector_runs:
            fr.save_vectors(r / fr.VECTORS, s_v, article_id=sim["article_id"], condition=sim["condition"], id=sim["id"])
        report[str(r)] = {"simulated_threads": len(s), "rewritten_titles": len(shown),
                          "mean_by_condition": s.groupby("condition")["semantic_mean_cosine"].mean().round(4).to_dict()}
    table, diff = fr.run(Path(run), [(Path(p), x) for p, x in extra], include_failed, n_boot, floor_repeats)
    report["frechet"] = table.round(4).to_dict("records")
    report["frechet_diff"] = diff.round(4).to_dict("records")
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
    p.add_argument("--extra-runs", nargs="*", default=[],
                   help="DIR[:SUFFIX] of further runs over the same articles (temperature, larger model, AR): "
                        "semantic.csv, relevance.csv, vectors and Frechet rows")
    p.add_argument("--rewrite-runs", nargs="*", default=[],
                   help="rewrite-scenario run folders: semantic.csv and relevance.csv only, cos_title against the "
                        "headline of run.json (`titles`) unless --titles names another")
    p.add_argument("--titles", nargs="*", default=[], help="DIR=CSV: headlines (article_id,title) of that run")
    p.add_argument("--include-failed", action="store_true", help="keep threads flagged failed (Frechet, discriminator)")
    p.add_argument("--variants", nargs="+", default=["raw", "plain"], choices=["raw", "plain"])
    p.add_argument("--frechet-boot", type=int, default=fr.N_BOOT)
    p.add_argument("--floor-repeats", type=int, default=fr.FLOOR_REPEATS)
    a = p.parse_args(argv)
    ev.INCLUDE_FAILED = a.include_failed
    prefer_ipv4()
    run = Path(a.run)
    titles = {str(Path(k)): v for k, v in (x.split("=", 1) for x in a.titles)}
    path = GENERATED / "gpu_eval.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}   # keep the other part's report
    report.update({**run_info(), "device": device()})
    if a.only != "discriminator":
        report["semantic"] = semantic(run, parse_extra(a.extra_runs), a.rewrite_runs, titles, a.frechet_boot,
                                      a.floor_repeats, a.include_failed)
        print(json.dumps(report["semantic"], ensure_ascii=False), flush=True)
    if a.only != "semantic":
        report["discriminator"] = discriminator(run, a.variants)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
