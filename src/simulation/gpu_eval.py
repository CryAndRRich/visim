from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ..classifiers.common import CSV_ENCODING, SEED, prefer_ipv4, run_info
from ..classifiers.transformer import device, free_memory, predict_proba, train_classifier
from ..features.embeddings import EMBEDDER, embed as embed_texts
from ..processing.anonymize import drop_mentions, generic_mentions
from ..processing.snapshot import PROCESSED_DIR, PROJECT_ROOT
from . import frechet as fr, thread_table
from .discriminator import discriminator_sets, plain
from .frechet import parse_extra
from .prompts import GENERATED, chosen_articles, retrieval_baseline
from .thread_table import simulated_texts

PHOBERT, FALLBACK = "vinai/phobert-base-v2", "uitnlp/visobert"
EPOCHS, LR, BATCH, MAX_LEN = 3, 2e-5, 32, 128


def embed(texts: list[str]) -> np.ndarray:
    return embed_texts([drop_mentions(t) for t in texts])


def mean_pair_cosine(v: np.ndarray) -> float:
    n = len(v)
    if n < 2:
        return float("nan")
    s = v.sum(0)
    return float((s @ s - n) / (n * (n - 1)))


def run_titles(run: Path, override: str | None = None) -> dict[str, str]:
    path = override
    if path is None and (run / "run.json").exists():
        path = json.loads((run / "run.json").read_text(encoding="utf-8")).get("titles")
    if not path:
        return {}
    path = Path(path) if Path(path).exists() else PROJECT_ROOT / path
    t = pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)
    return dict(zip(t["article_id"], t["title"]))


def relevance(sim: pd.DataFrame, s_v: np.ndarray, arts: pd.DataFrame, titles: dict[str, str]) -> pd.DataFrame:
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
    titles = titles or {}
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "text", "within_48h"])
    c = c[c["within_48h"]].reset_index(drop=True)
    c["article_id"] = c["article_id"].astype(str)
    c_v = embed(c["text"].tolist())
    real = pd.DataFrame([{"article_id": a, "semantic_mean_cosine": round(mean_pair_cosine(c_v[idx]), 4)}
                         for a, idx in c.groupby("article_id").indices.items()])
    real.to_csv(GENERATED / "real_semantic.csv", index=False, encoding=CSV_ENCODING)
    chosen = set(chosen_articles()["article_id"])
    ret = retrieval_baseline()
    keep = c["article_id"].isin(chosen | set(ret["baseline_article_id"])).to_numpy()
    fr.save_vectors(fr.REAL_VECTORS, c_v[keep], article_id=c.loc[keep, "article_id"],
                    comment_id=c.loc[keep, "comment_id"].astype(str))
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title", "sapo", "body"])
    arts["article_id"] = arts["article_id"].astype(str)
    report = {"embedder": EMBEDDER, "real_threads": len(real), "mean_real": round(float(real["semantic_mean_cosine"]
                                                                                          .mean()), 4)}
    vector_runs = {Path(run), *[Path(p) for p, _ in extra]}
    for r in [Path(run), *[Path(p) for p, _ in extra], *map(Path, rewrite)]:
        sim = simulated_texts(r)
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
    from transformers import AutoTokenizer
    try:
        from pyvi import ViTokenizer
        tok = AutoTokenizer.from_pretrained(PHOBERT)
        tok("thử nghiệm")
        return PHOBERT, tok, ViTokenizer.tokenize
    except Exception as e:
        print(f"PhoBERT unavailable ({type(e).__name__}: {e}); using {FALLBACK}", flush=True)
        return FALLBACK, AutoTokenizer.from_pretrained(FALLBACK), (lambda t: t)


def discriminator(run: Path, variants: list[str] = ("raw",)) -> dict:
    name, tok, segment = load_classifier()

    def prepare(texts):
        return [segment(generic_mentions(t)) for t in texts]

    began, parts, report = time.time(), [], {"model": name, "epochs": EPOCHS, "lr": LR, "batch": BATCH,
                                             "max_len": MAX_LEN, "seed": SEED, "variants": list(variants)}
    jobs = [(v, versus, d) for v in variants for versus, d in discriminator_sets(run).items()]
    for variant, versus, d in jobs:
        texts = d["text"].tolist() if variant == "raw" else d["text"].map(plain).tolist()
        y, groups = d["y"].to_numpy(), d["article_id"].to_numpy()
        score = np.zeros(len(d))
        for fit, test in GroupKFold(5).split(texts, y, groups):
            model = train_classifier(name, tok, prepare(texts[i] for i in fit), y[fit], SEED, EPOCHS, LR, BATCH, MAX_LEN,
                                     num_labels=2)
            score[test] = predict_proba(model, tok, prepare(texts[i] for i in test), MAX_LEN, 256)[:, 1]
            del model
            free_memory()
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
    thread_table.INCLUDE_FAILED = a.include_failed
    prefer_ipv4()
    run = Path(a.run)
    titles = {str(Path(k)): v for k, v in (x.split("=", 1) for x in a.titles)}
    path = GENERATED / "gpu_eval.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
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
