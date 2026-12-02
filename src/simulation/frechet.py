"""Frechet distance between the E5 comment vectors of the real threads and of each source (reader simulation).

The vectors are computed on the GPU server by src.simulation.gpu_eval and saved, so this part runs on a CPU:
    data/simulation/generated/real_e5_vectors.npz   article_id, comment_id, vectors (float16, unit length): the real
                                                    comments of the first 48 hours of the simulated articles and of
                                                    the retrieval-baseline articles
    <run>/e5_vectors.npz                            article_id, condition, id, vectors: every simulated comment

Sources: every condition of the main run, every condition of the extra runs (named CONDITION_SUFFIX, or CONDITION
when the run is given without a suffix) and the retrieval baseline (the real comments of the retrieval article,
keyed by the simulated article it stands for). Threads flagged failed are left out unless `include_failed`. All
sources are compared on the articles that every source has.

Interval: Bayesian bootstrap over articles (Rubin 1981). Each draw gives every article a weight from Exp(1); the
same weights serve the real comments and every source, and a comment takes the weight of its article in the
weighted mean and covariance. Resampling articles with replacement (the first version) duplicated some comments and
dropped others; the Frechet distance is biased upwards by the smaller effective sample, so the draws sat above the
point estimate and the 95% interval did not contain it. Weighting keeps every comment, so the draws keep the sample
size of the estimate. The weights still lower the effective sample size (Kish), so the draws keep a smaller upward
bias, about the same for every source (about 0.006 on 200 articles): the 95% intervals are percentile intervals of
the draws shifted down by the bias of each quantity (`bias` = mean of the draws minus the point estimate), for the
distance of each source and for paired differences (each source minus A, each source minus retrieval, D minus AR, D
minus B). A difference is taken within each draw, so the shared real side, the article mix and most of the bias
cancel.

Floor: the distance between the real comments of two random halves of the articles (FLOOR_REPEATS random splits), i.e.
real against real on other articles. Each half has half the comments, so the floor carries more finite-sample bias
than the full comparisons: read it as an upper bound of the distance that sampling alone produces.

    python -m src.simulation.frechet [--run data/simulation/generated/main] [--extra DIR[:SUFFIX] ...]
        -> <run>/frechet.csv (one row per source, the floor row real_split_half), <run>/frechet_diff.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..classifiers.common import CSV_ENCODING, SEED
from .prompts import SIM_DIR

GENERATED = SIM_DIR / "generated"
REAL_VECTORS = GENERATED / "real_e5_vectors.npz"
VECTORS = "e5_vectors.npz"
N_BOOT = 200
FLOOR_REPEATS = 50
EXTRA_PAIRS = [("D", "AR"), ("D", "B"), ("AR", "A")]


# ---------------------------------------------------------------- files

def save_vectors(path: Path, vectors: np.ndarray, **columns) -> None:
    """Vectors as float16 with string id columns of the same length."""
    np.savez(path, vectors=np.asarray(vectors, np.float16), **{k: np.asarray(v).astype(str) for k, v in columns.items()})


def load_vectors(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    z = np.load(path)
    cols = {k: z[k].astype(str) for k in z.files if k != "vectors"}
    return pd.DataFrame(cols), z["vectors"].astype(np.float32)


def failed_threads(run: Path) -> set:
    out = set()
    with open(run / "threads.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r.get("failed") is not None:
                out.add((str(r["article_id"]), r["condition"]))
    return out


def sources(run: Path, extra: list[tuple[Path, str]] = (), include_failed: bool = False
            ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (simulated article id of each comment, vectors); `real` and `retrieval` from the real vectors."""
    chosen = set(pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"])
    real, real_v = load_vectors(REAL_VECTORS)
    out = {"real": (real["article_id"].to_numpy()[real["article_id"].isin(chosen).to_numpy()],
                    real_v[real["article_id"].isin(chosen).to_numpy()])}
    ret = pd.read_csv(SIM_DIR / "retrieval.csv", dtype={"article_id": str, "baseline_article_id": str},
                      encoding=CSV_ENCODING)
    base = real.reset_index().merge(ret.rename(columns={"article_id": "target", "baseline_article_id": "article_id"}),
                                    on="article_id")
    out["retrieval"] = (base["target"].to_numpy(), real_v[base["index"].to_numpy()])
    for path, suffix in [(Path(run), ""), *extra]:
        frame, vec = load_vectors(Path(path) / VECTORS)
        drop = set() if include_failed else failed_threads(Path(path))
        for cond, g in frame.groupby("condition"):
            keep = ~pd.Series(list(zip(g["article_id"], g["condition"])), index=g.index).isin(drop)
            g = g[keep.to_numpy()]
            name = f"{cond}_{suffix}" if suffix else cond
            if name in out:
                raise ValueError(f"source {name} appears twice; give the extra run a suffix (DIR:SUFFIX)")
            out[name] = (g["article_id"].to_numpy(), vec[g.index.to_numpy()])
    return out


# ---------------------------------------------------------------- distance

def moments(x: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and covariance (reliability weights, as numpy.cov with aweights; plain cov when w is None)."""
    if w is None:
        w = np.ones(len(x), np.float32)
    w = np.asarray(w, np.float32)
    v1 = float(w.sum(dtype=np.float64))
    mu = (w @ x) / v1
    xc = x - mu
    cov = ((xc * w[:, None]).T @ xc).astype(np.float64) / (v1 - float((w.astype(np.float64) ** 2).sum()) / v1)
    return mu.astype(np.float64), cov


def sqrt_psd(c: np.ndarray) -> np.ndarray:
    lam, u = np.linalg.eigh(c)
    return (u * np.sqrt(np.clip(lam, 0, None))) @ u.T


def distance(mu_a, cov_a, mu_b, cov_b, root_a: np.ndarray | None = None) -> float:
    """|mu_a - mu_b|^2 + tr(A + B - 2 (A B)^(1/2)); tr (A B)^(1/2) = sum of the square roots of the eigenvalues of
    A^(1/2) B A^(1/2) (symmetric, so eigvalsh replaces scipy's sqrtm)."""
    root_a = sqrt_psd(cov_a) if root_a is None else root_a
    d = mu_a - mu_b
    lam = np.linalg.eigvalsh(root_a @ cov_b @ root_a)
    return float(d @ d + np.trace(cov_a) + np.trace(cov_b) - 2 * np.sqrt(np.clip(lam, 0, None)).sum())


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    return distance(*moments(a), *moments(b))


# ---------------------------------------------------------------- tables

def pairs_for(names: list[str]) -> list[tuple[str, str]]:
    out = []
    for ref in ("A", "retrieval"):
        if ref in names:
            out += [(s, ref) for s in names if s != ref]
    out += [p for p in EXTRA_PAIRS if p[0] in names and p[1] in names and p not in out]
    return out


def compute(srcs: dict[str, tuple[np.ndarray, np.ndarray]], n_boot: int = N_BOOT, floor_repeats: int = FLOOR_REPEATS,
            seed: int = SEED, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Distances of every source to `real` with one set of Bayesian-bootstrap draws shared by all sources."""
    arts = sorted(set.intersection(*[set(a) for a, _ in srcs.values()]))
    index = {a: i for i, a in enumerate(arts)}
    data = {}
    for name, (ids, vec) in srcs.items():
        keep = np.array([a in index for a in ids], bool)
        data[name] = (np.array([index[a] for a in ids[keep]], int), np.asarray(vec[keep], np.float32))
    names = [n for n in srcs if n != "real"]
    rng = np.random.default_rng(seed)

    def all_distances(g: np.ndarray | None) -> dict[str, float]:
        pos, x = data["real"]
        mu_r, cov_r = moments(x, None if g is None else g[pos])
        root = sqrt_psd(cov_r)
        out = {}
        for n in names:
            pos, x = data[n]
            out[n] = distance(mu_r, cov_r, *moments(x, None if g is None else g[pos]), root_a=root)
        return out

    point = all_distances(None)
    draws = []
    for b in range(n_boot):
        draws.append(all_distances(rng.exponential(1.0, len(arts)).astype(np.float32)))
        if (b + 1) % 50 == 0:
            log(f"frechet: {b + 1}/{n_boot} draws")
    boot = pd.DataFrame(draws)
    rows = []
    for n in names:
        bias = float(boot[n].mean()) - point[n]
        lo, hi = np.percentile(boot[n], [2.5, 97.5]) - bias
        rows.append({"source": n, "articles": len(arts), "comments_real": len(data["real"][1]),
                     "comments_source": len(data[n][1]), "frechet": point[n], "ci_low": lo, "ci_high": hi,
                     "boot_mean": float(boot[n].mean()), "bias": bias})
    table = pd.DataFrame(rows)
    diffs = []
    for a, b in pairs_for(names):
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5]) - (float(d.mean()) - (point[a] - point[b]))
        diffs.append({"source": a, "minus": b, "difference": point[a] - point[b], "ci_low": lo, "ci_high": hi,
                      "source_closer": bool(hi < 0), "minus_closer": bool(lo > 0)})
    diff = pd.DataFrame(diffs)
    for ref in ("A", "retrieval"):
        part = diff[diff["minus"] == ref].set_index("source")
        if len(part):
            table[f"minus_{ref}"] = table["source"].map(part["difference"])
            table[f"minus_{ref}_low"] = table["source"].map(part["ci_low"])
            table[f"minus_{ref}_high"] = table["source"].map(part["ci_high"])
    if floor_repeats:
        pos, x = data["real"]
        half = len(arts) // 2
        vals = []
        for _ in range(floor_repeats):
            first = np.zeros(len(arts), bool)
            first[rng.permutation(len(arts))[:half]] = True
            vals.append(frechet(x[first[pos]], x[~first[pos]]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        table = pd.concat([table, pd.DataFrame([{
            "source": "real_split_half", "articles": half, "comments_real": int(first[pos].sum()),
            "comments_source": int((~first[pos]).sum()), "frechet": float(np.mean(vals)), "ci_low": lo, "ci_high": hi,
            "boot_mean": float(np.mean(vals)), "bias": 0.0}])], ignore_index=True)
    return table, diff


def run(run_dir: Path, extra: list[tuple[Path, str]] = (), include_failed: bool = False, n_boot: int = N_BOOT,
        floor_repeats: int = FLOOR_REPEATS) -> tuple[pd.DataFrame, pd.DataFrame]:
    table, diff = compute(sources(run_dir, extra, include_failed), n_boot, floor_repeats,
                          log=lambda m: print(m, flush=True))
    table.round(5).to_csv(Path(run_dir) / "frechet.csv", index=False, encoding=CSV_ENCODING)
    diff.round(5).to_csv(Path(run_dir) / "frechet_diff.csv", index=False, encoding=CSV_ENCODING)
    return table, diff


def available(run_dir: Path, extra: list[tuple[Path, str]] = ()) -> bool:
    return REAL_VECTORS.exists() and all((Path(p) / VECTORS).exists() for p in [run_dir, *[e[0] for e in extra]])


def main(argv=None) -> int:
    from .evaluate import parse_extra
    p = argparse.ArgumentParser(description="Frechet distances from saved E5 vectors (CPU)")
    p.add_argument("--run", default=str(GENERATED / "main"))
    p.add_argument("--extra", nargs="*", default=[], help="DIR[:SUFFIX] of further runs")
    p.add_argument("--include-failed", action="store_true", help="keep the threads flagged failed")
    p.add_argument("--boot", type=int, default=N_BOOT)
    p.add_argument("--floor-repeats", type=int, default=FLOOR_REPEATS)
    a = p.parse_args(argv)
    table, diff = run(Path(a.run), parse_extra(a.extra), a.include_failed, a.boot, a.floor_repeats)
    print(table.round(4).to_string(index=False))
    print(diff.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
