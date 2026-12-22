from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from ..classifiers.common import (CSV_ENCODING, N_BOOT, RESULTS_DIR, SEED, f1_threshold, hardware, prefer_ipv4,
                                  run_info)
from ..processing.anonymize import drop_mentions
from ..processing.snapshot import PROCESSED_DIR
from ..processing.trees import ROOT, reconstructed_parents
from .controversy_features import ALL, DEFINITION, K, first_comments, load, prepare
from .controversy_models import BASELINES, evaluate, fit_predict, run_baseline, run_tabular, tabular
from .controversy_tests import bootstrap_auc_diff, rolling_folds
from .gnn_model import DROPOUT, HIDDEN, PATIENCE, Batch, train_one
from .stats import Q, bh

OUT = RESULTS_DIR / "controversy" / "gnn"
VECTORS = PROCESSED_DIR / "early_comment_vectors.npz"
CONFIGS = {"gcn": ("gcn", False), "sage": ("sage", False), "gcn_tab": ("gcn", True), "sage_tab": ("sage", True),
           "mlp_tab": ("mlp", True)}
SEEDS = [42, 43, 44]
EPOCHS = 300
VAL_SHARE = 0.2
SCALARS = ["p_neg", "p_neu", "p_pos", "p_uncivil", "depth", "log_hours", "is_reply", "rank"]


def compute_vectors(k: int = K, out: Path = VECTORS, batch: int = 128) -> dict:
    from ..features.embeddings import EMBEDDER, embed
    prefer_ipv4()
    t0 = time.time()
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet",
                        columns=["comment_id", "article_id", "text", "created_at", "within_48h"])
    c = c[c["within_48h"]].assign(created=lambda d: pd.to_datetime(d["created_at"], utc=True))
    first = c.sort_values(["article_id", "created", "comment_id"]).groupby("article_id").head(k)
    v = embed([drop_mentions(t) for t in first["text"]], batch=batch)
    np.savez_compressed(out, comment_id=first["comment_id"].astype(str).to_numpy(dtype=str), vectors=v.astype(np.float16),
                        k=k)
    return {"embedder": EMBEDDER, "comments": int(len(first)), "k": k, "minutes": round((time.time() - t0) / 60, 1)}


def load_vectors(path: Path = VECTORS) -> dict:
    z = np.load(path)
    return {cid: i for i, cid in enumerate(z["comment_id"].astype(str))}, z["vectors"].astype(np.float32)


def article_graphs(f: pd.DataFrame, c: pd.DataFrame, k: int = K, vectors=None) -> dict:
    pub = f.set_index("article_id")["published"]
    first = first_comments(c[c["article_id"].isin(set(f["article_id"]))], k)
    index, vec = vectors if vectors is not None else (None, None)
    out = {}
    for aid, g in first.groupby("article_id", sort=False):
        recs = g.to_dict("records")
        parents, _ = reconstructed_parents(recs)
        node = {r["comment_id"]: i + 1 for i, r in enumerate(recs)}
        depth = {}
        for r in recs:
            p = parents[r["comment_id"]]
            depth[r["comment_id"]] = 1 if p == ROOT or p not in depth else depth[p] + 1
        p_neg = g["prob_neg"].fillna((g["sentiment"] == "neg").astype(float)).to_numpy(float)
        p_pos = g["prob_pos"].fillna((g["sentiment"] == "pos").astype(float)).to_numpy(float)
        p_unc = g["prob_uncivil"].fillna(g["uncivil"].astype(float)).to_numpy(float)
        hours = (g["created"] - pub[aid]).dt.total_seconds().to_numpy() / 3600
        x = np.zeros((len(recs) + 1, len(SCALARS)), np.float32)
        x[1:] = np.column_stack([p_neg, np.clip(1 - p_neg - p_pos, 0, 1), p_pos, p_unc,
                                 [depth[r["comment_id"]] for r in recs], np.log1p(np.maximum(hours, 0)),
                                 g["is_reply"].astype(float).to_numpy(), np.arange(1, len(recs) + 1) / k])
        text = None
        if vec is not None:
            missing = [r["comment_id"] for r in recs if str(r["comment_id"]) not in index]
            if missing:
                raise ValueError(f"{len(missing)} early comments have no cached vector: rerun the vectors command")
            text = np.zeros((len(recs) + 1, vec.shape[1]), np.float32)
            text[1:] = vec[[index[str(r["comment_id"])] for r in recs]]
        edges = [(node[cid], 0 if p == ROOT or p not in node else node[p]) for cid, p in parents.items()]
        out[aid] = (x, text, np.array(edges, np.int64).T.reshape(2, -1))
    return out


def fit_configs(f: pd.DataFrame, y: np.ndarray, train: np.ndarray, graphs: dict, configs: list, seeds: list,
                epochs: int, device) -> dict:
    ids = f["article_id"].to_numpy()
    tr_idx, te_idx = np.where(train)[0], np.where(~train)[0]
    fit_idx, val_idx = train_test_split(tr_idx, test_size=VAL_SHARE, random_state=SEED, stratify=y[tr_idx])
    nodes = np.vstack([graphs[a][0][1:] for a in ids[fit_idx]])
    scale = (nodes.mean(0), np.where(nodes.std(0) > 0, nodes.std(0), 1.0))
    tab = f[ALL].to_numpy(float)
    mu, sd = tab[fit_idx].mean(0), tab[fit_idx].std(0)
    tab = (tab - mu) / np.where(sd > 0, sd, 1.0)
    batches = {}
    out = {}
    for name in configs:
        kind, with_tab = CONFIGS[name]
        key = with_tab
        if key not in batches:
            batches[key] = [Batch(graphs, ids[i], tab[i] if with_tab else None, scale, device)
                            for i in (fit_idx, val_idx, te_idx)]
        b_fit, b_val, b_te = batches[key]
        probs, thr = [], []
        for s in seeds:
            pv, pt = train_one(kind, b_fit, y[fit_idx], b_val, y[val_idx], b_te, s, epochs, device)
            probs.append(pt)
            thr.append(f1_threshold(y[val_idx], pv))
        out[name] = (np.mean(probs, 0), float(np.mean(thr)))
    return out


def rolling_eval(a, c, configs, seeds, epochs, device, vectors) -> pd.DataFrame:
    rows = []
    for i, sub, y, train in rolling_folds(a, c, K):
        info = {"fold": i, "n_train": int(train.sum()), "n_test": int((~train).sum()),
                "test_positive_share": round(float(y[~train].mean()), 3)}
        est, grid = tabular("lr")
        x = sub[ALL].to_numpy(float)
        score, _, _ = fit_predict(est, grid, x[train], y[train], x[~train])
        rows.append({**info, "model": "lr", "auc": roc_auc_score(y[~train], score),
                     "pr_auc": average_precision_score(y[~train], score)})
        graphs = article_graphs(sub, c, K, vectors)
        for name, (p, _) in fit_configs(sub, y, train, graphs, configs, seeds, epochs, device).items():
            rows.append({**info, "model": name, "auc": roc_auc_score(y[~train], p),
                         "pr_auc": average_precision_score(y[~train], p)})
    return pd.DataFrame(rows)


def heldout(a, c, configs, seeds, epochs, device, vectors) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    f, y, train = prepare(a, c, k=K)
    yt = y[~train]
    rows, scores = [], {}
    m, scores["early_p_neg"] = run_baseline(BASELINES["early_p_neg"], f, y, train)
    rows.append({"model": "early_p_neg", **m})
    m, scores["lr"], _ = run_tabular("lr", f, y, train, ALL)
    rows.append({"model": "lr", **m})
    graphs = article_graphs(f, c, K, vectors)
    for name, (p, t) in fit_configs(f, y, train, graphs, configs, seeds, epochs, device).items():
        scores[name] = p
        rows.append({"model": name, **evaluate(yt, p, (p >= t).astype(int)), "threshold": round(t, 4)})
    paired = pd.DataFrame([{"a": name, "b": ref, **bootstrap_auc_diff(yt, scores[name], scores[ref], N_BOOT)}
                           for name in configs for ref in ("lr", "early_p_neg")])
    paired["p_bh"] = bh(paired["p"])
    paired["significant"] = paired["p_bh"] <= Q
    test_scores = pd.DataFrame({"article_id": f.loc[~train, "article_id"].to_numpy(), "y": yt, **scores})
    return pd.DataFrame(rows), paired, test_scores


def run(out: Path = OUT, limit: int | None = None, text: bool = True, epochs: int = EPOCHS,
        n_seeds: int = len(SEEDS), skip_rolling: bool = False, configs: list | None = None,
        device: str | None = None) -> dict:
    import torch
    t0 = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    configs = configs or list(CONFIGS)
    seeds = SEEDS[:n_seeds]
    a, c = load()
    if limit:
        a = a.sample(n=min(limit, len(a)), random_state=SEED)
        c = c[c["article_id"].isin(set(a["article_id"]))]
    vectors = None
    if text:
        if not VECTORS.exists():
            print(json.dumps(compute_vectors()), file=sys.stderr)
        vectors = load_vectors()
    ladder, paired, test_scores = heldout(a, c, configs, seeds, epochs, device, vectors)
    roll = pd.DataFrame() if skip_rolling else rolling_eval(a, c, configs, seeds, epochs, device, vectors)
    out.mkdir(parents=True, exist_ok=True)
    test_scores.round(4).to_csv(out / "test_scores.csv", index=False, encoding=CSV_ENCODING)
    roll.round(4).to_csv(out / "rolling_folds.csv", index=False, encoding=CSV_ENCODING)
    rolling_summary = {}
    if len(roll):
        lr = roll[roll["model"] == "lr"].set_index("fold")["auc"]
        for name, g in roll.groupby("model"):
            gain = g["auc"].to_numpy() - g["fold"].map(lr).to_numpy()
            rolling_summary[name] = {"folds": len(g), "auc_mean": round(float(g["auc"].mean()), 3),
                                     "auc_std": round(float(g["auc"].std(ddof=1)), 3) if len(g) > 1 else None,
                                     "gain_vs_lr_mean": round(float(gain.mean()), 3),
                                     "gain_vs_lr_positive_folds": int((gain > 0).sum())}
    summary = {**run_info(), "hardware": hardware(), "device": str(device), "torch": torch.__version__,
               "k": K, "label": DEFINITION, "text_features": bool(text), "limit": limit, "seeds": seeds,
               "epochs_max": epochs, "patience": PATIENCE, "hidden": HIDDEN, "dropout": DROPOUT,
               "test_articles": int(len(test_scores)), "test_positive_share": round(float(test_scores["y"].mean()), 3),
               "configs": configs,
               "test": ladder[["model", "auc", "auc_ci95", "pr_auc", "f1"]].to_dict("records"),
               "paired_test": paired.round(4).to_dict("records"), "rolling": rolling_summary,
               "seconds": round(time.time() - t0, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                      encoding="utf-8")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Early controversy prediction with a graph network on the early reply tree")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vectors", help="E5 vectors of the first comments of every article (GPU recommended)")
    v.add_argument("--batch", type=int, default=128)
    r = sub.add_parser("run", help="rolling folds and held-out test")
    r.add_argument("--limit", type=int, help="only a random sample of this many articles (quick check)")
    r.add_argument("--no-text", action="store_true", help="without the E5 node features")
    r.add_argument("--epochs", type=int, default=EPOCHS)
    r.add_argument("--seeds", type=int, default=len(SEEDS), help="number of seeds (default 3)")
    r.add_argument("--configs", nargs="+", choices=list(CONFIGS))
    r.add_argument("--skip-rolling", action="store_true")
    r.add_argument("--device", help="cpu or cuda (default: cuda when available)")
    r.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    if args.cmd == "vectors":
        print(json.dumps(compute_vectors(batch=args.batch), indent=2))
        return 0
    print(json.dumps(run(args.out, args.limit, not args.no_text, args.epochs, args.seeds, args.skip_rolling,
                         args.configs, args.device), indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
