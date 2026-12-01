"""Early controversy prediction with a graph network on the reply tree of the first k comments.

Same task, label, articles, rolling folds and held-out test split as src.analysis.controversy (its functions are
imported, not copied): from the first K comments of a thread, predict whether the comments after the K-th turn
controversial.

Graph of an article: a virtual root node (the article) and its first K comments, linked along the reconstructed
reply tree (src.processing.trees; edges in both directions). Node features of a comment:
    E5 vector         intfloat/multilingual-e5-base, "query: " prefix, mean pooling (as src.features.embeddings);
                      cached in data/processed/early_comment_vectors.npz by the `vectors` command (GPU server)
    sentiment         P(neg), P(neu), P(pos) of the sentiment model (data/tasks/sentiment/corpus_labels.csv)
    incivility        P(uncivil) (data/tasks/incivility/corpus_labels.csv)
    position          depth in the reconstructed tree, log hours since publication, reply flag, rank / K
The root node has only an indicator feature. Scalar node features are standardized on the training nodes.

Models (plain PyTorch, sparse adjacency; CPU or CUDA):
    gcn        two GCN layers (symmetric normalization with self-loops), mean-pool over the comment nodes, MLP head
    sage       two GraphSAGE-mean layers (own vector + mean of the neighbours), mean-pool, MLP head
    gcn_tab, sage_tab   the pooled vector concatenated with the standardized tabular features of the controversy
               model (all groups)
    mlp_tab    the MLP head on the tabular features alone (the same network without the graph part)
Training: Adam, binary cross-entropy, early stopping on the AUC of a stratified 20% validation part of the
training articles; the F1 threshold comes from the validation predictions. SEEDS seeds, probabilities averaged.

Evaluation as in the controversy module: rolling folds (AUC per fold, with LR on all features on the same folds)
and the held-out test (bootstrap intervals; paired bootstrap of the AUC against LR on all features and against
the early p_neg baseline, Benjamini-Hochberg over these comparisons).
Writes results/controversy/gnn/{metrics.json, test_scores.csv, rolling_folds.csv}.

Usage (from the project root):
    python -m src.analysis.controversy_gnn vectors          # E5 vectors of the first comments (GPU, a few minutes)
    python -m src.analysis.controversy_gnn run              # rolling folds + held-out test
    python -m src.analysis.controversy_gnn run --limit 300 --no-text --epochs 30 --skip-rolling --out DIR
                                                            # quick CPU check on a sample of articles
"""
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

from ..classifiers.common import CSV_ENCODING, SEED, f1_threshold, hardware, run_info
from ..processing.snapshot import PROCESSED_DIR
from ..processing.trees import ROOT, reconstructed_parents
from . import controversy as cv

OUT = cv.OUT / "gnn"
VECTORS = PROCESSED_DIR / "early_comment_vectors.npz"
CONFIGS = {"gcn": ("gcn", False), "sage": ("sage", False), "gcn_tab": ("gcn", True), "sage_tab": ("sage", True),
           "mlp_tab": ("mlp", True)}
SEEDS = [42, 43, 44]
HIDDEN = 64
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 300
PATIENCE = 30
VAL_SHARE = 0.2
SCALARS = ["p_neg", "p_neu", "p_pos", "p_uncivil", "depth", "log_hours", "is_reply", "rank"]


# ------------------------------------------------------------------------------------------- inputs

def compute_vectors(k: int = cv.K, out: Path = VECTORS, batch: int = 128) -> dict:
    """E5 vectors of the first k comments (first 48 hours, by time) of every article, cached in `out`."""
    from ..features.embeddings import EMBEDDER, MENTION, embed
    try:
        from ..simulation.generate import prefer_ipv4
        prefer_ipv4()
    except Exception:
        pass
    t0 = time.time()
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet",
                        columns=["comment_id", "article_id", "text", "created_at", "within_48h"])
    c = c[c["within_48h"]].assign(created=lambda d: pd.to_datetime(d["created_at"], utc=True))
    first = c.sort_values(["article_id", "created", "comment_id"]).groupby("article_id").head(k)
    v = embed([MENTION.sub(" ", str(t)).strip() for t in first["text"]], batch=batch)
    np.savez_compressed(out, comment_id=first["comment_id"].astype(str).to_numpy(dtype=str), vectors=v.astype(np.float16),
                        k=k)
    return {"embedder": EMBEDDER, "comments": int(len(first)), "k": k, "minutes": round((time.time() - t0) / 60, 1)}


def load_vectors(path: Path = VECTORS) -> dict:
    z = np.load(path)
    return {cid: i for i, cid in enumerate(z["comment_id"].astype(str))}, z["vectors"].astype(np.float32)


def article_graphs(f: pd.DataFrame, c: pd.DataFrame, k: int = cv.K, vectors=None) -> dict:
    """article_id -> (scalar node features (n, len(SCALARS)), text features (n, d) or None, edges (2, m)) for
    the articles of f; node 0 is the root, nodes 1..k the first k comments by time."""
    pub = f.set_index("article_id")["published"]
    first = cv.first_comments(c[c["article_id"].isin(set(f["article_id"]))], k)
    index, vec = vectors if vectors is not None else (None, None)
    out = {}
    for aid, g in first.groupby("article_id", sort=False):
        recs = g.to_dict("records")
        parents, _ = reconstructed_parents(recs)
        node = {r["comment_id"]: i + 1 for i, r in enumerate(recs)}
        depth = {}
        for r in recs:                       # a reconstructed parent always comes earlier in time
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


class Batch:
    """Block-diagonal batch of article graphs as torch tensors on one device."""

    def __init__(self, graphs: dict, ids, tab: np.ndarray | None, scale: tuple, device):
        import torch
        xs, edges, owner, is_root, off = [], [], [], [], 0
        for g, aid in enumerate(ids):
            x, text, e = graphs[aid]
            n = len(x)
            sc = (x - scale[0]) / scale[1]
            sc[0] = 0.0
            root = np.zeros((n, 1), np.float32)
            root[0] = 1.0
            xs.append(np.hstack([root, sc] + ([text] if text is not None else [])))
            edges.append(e + off)
            owner.append(np.full(n, g))
            is_root.append(root[:, 0] > 0)
            off += n
        x = np.vstack(xs).astype(np.float32)
        e = np.hstack(edges) if edges else np.zeros((2, 0), np.int64)
        src, dst = np.concatenate([e[0], e[1]]), np.concatenate([e[1], e[0]])
        n = len(x)
        # GCN: D^-1/2 (A + I) D^-1/2
        loops = np.arange(n)
        r, c = np.concatenate([src, loops]), np.concatenate([dst, loops])
        deg = np.bincount(r, minlength=n).astype(np.float32)
        w = 1.0 / np.sqrt(deg[r] * deg[c])
        self.gcn = torch.sparse_coo_tensor(np.vstack([r, c]), w.astype(np.float32), (n, n)).coalesce().to(device)
        # GraphSAGE-mean: row-normalized neighbours, no self-loop
        deg_nb = np.maximum(np.bincount(src, minlength=n), 1).astype(np.float32)
        self.mean = torch.sparse_coo_tensor(np.vstack([src, dst]), (1.0 / deg_nb[src]).astype(np.float32),
                                            (n, n)).coalesce().to(device)
        # mean over the comment nodes of each graph
        owner, is_root = np.concatenate(owner), np.concatenate(is_root)
        keep = np.where(~is_root)[0]
        counts = np.maximum(np.bincount(owner[keep], minlength=len(ids)), 1).astype(np.float32)
        self.pool = torch.sparse_coo_tensor(np.vstack([owner[keep], keep]), 1.0 / counts[owner[keep]],
                                            (len(ids), n)).coalesce().to(device)
        self.x = torch.from_numpy(x).to(device)
        self.tab = torch.from_numpy(tab.astype(np.float32)).to(device) if tab is not None else None


def make_model(kind: str, in_dim: int, tab_dim: int):
    import torch
    from torch import nn

    class GraphNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            if kind != "mlp":
                self.self1, self.self2 = nn.Linear(in_dim, HIDDEN), nn.Linear(HIDDEN, HIDDEN)
                if kind == "sage":
                    self.nb1, self.nb2 = nn.Linear(in_dim, HIDDEN, bias=False), nn.Linear(HIDDEN, HIDDEN, bias=False)
            head_in = (HIDDEN if kind != "mlp" else 0) + tab_dim
            self.drop = nn.Dropout(DROPOUT)
            self.head = nn.Sequential(nn.Linear(head_in, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))

        def layer(self, b, h, lin_self, lin_nb):
            if self.kind == "gcn":
                return torch.sparse.mm(b.gcn, lin_self(h))
            return lin_self(h) + lin_nb(torch.sparse.mm(b.mean, h))

        def forward(self, b):
            parts = []
            if self.kind != "mlp":
                h = self.drop(b.x)
                h = self.drop(torch.relu(self.layer(b, h, self.self1, getattr(self, "nb1", None))))
                h = torch.relu(self.layer(b, h, self.self2, getattr(self, "nb2", None)))
                parts.append(torch.sparse.mm(b.pool, h))
            if b.tab is not None:
                parts.append(b.tab)
            return self.head(torch.cat(parts, 1)).squeeze(-1)

    return GraphNet()


def train_one(kind: str, train_b: Batch, y_tr: np.ndarray, val_b: Batch, y_val: np.ndarray, test_b: Batch,
              seed: int, epochs: int, device) -> tuple[np.ndarray, np.ndarray]:
    """Train with early stopping on validation AUC; returns (validation, test) probabilities of the best epoch."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = train_b.x.shape[1]
    tab_dim = train_b.tab.shape[1] if train_b.tab is not None else 0
    model = make_model(kind, in_dim, tab_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    best, best_state, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(train_b), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(val_b)).cpu().numpy()
        auc = roc_auc_score(y_val, pv) if len(np.unique(y_val)) > 1 else 0.5
        if auc > best + 1e-4:
            best, wait = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return (torch.sigmoid(model(val_b)).cpu().numpy(), torch.sigmoid(model(test_b)).cpu().numpy())


def fit_configs(f: pd.DataFrame, y: np.ndarray, train: np.ndarray, graphs: dict, configs: list, seeds: list,
                epochs: int, device) -> dict:
    """For each configuration: test probabilities averaged over seeds and the mean F1 threshold."""
    ids = f["article_id"].to_numpy()
    tr_idx, te_idx = np.where(train)[0], np.where(~train)[0]
    fit_idx, val_idx = train_test_split(tr_idx, test_size=VAL_SHARE, random_state=SEED, stratify=y[tr_idx])
    nodes = np.vstack([graphs[a][0][1:] for a in ids[fit_idx]])
    scale = (nodes.mean(0), np.where(nodes.std(0) > 0, nodes.std(0), 1.0))
    tab = f[cv.ALL].to_numpy(float)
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


# ------------------------------------------------------------------------------------------- experiments

def rolling_eval(a, c, configs, seeds, epochs, device, vectors) -> pd.DataFrame:
    rows = []
    for i, sub, y, train in cv.rolling_folds(a, c, cv.K):
        info = {"fold": i, "n_train": int(train.sum()), "n_test": int((~train).sum()),
                "test_positive_share": round(float(y[~train].mean()), 3)}
        est, grid = cv.tabular("lr")
        x = sub[cv.ALL].to_numpy(float)
        score, _, _ = cv.fit_predict(est, grid, x[train], y[train], x[~train])
        rows.append({**info, "model": "lr", "auc": roc_auc_score(y[~train], score),
                     "pr_auc": average_precision_score(y[~train], score)})
        graphs = article_graphs(sub, c, cv.K, vectors)
        for name, (p, _) in fit_configs(sub, y, train, graphs, configs, seeds, epochs, device).items():
            rows.append({**info, "model": name, "auc": roc_auc_score(y[~train], p),
                         "pr_auc": average_precision_score(y[~train], p)})
    return pd.DataFrame(rows)


def heldout(a, c, configs, seeds, epochs, device, vectors) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    f, y, train = cv.prepare(a, c, k=cv.K)
    yt = y[~train]
    rows, scores = [], {}
    m, scores["early_p_neg"] = cv.run_baseline(cv.BASELINES["early_p_neg"], f, y, train)
    rows.append({"model": "early_p_neg", **m})
    m, scores["lr"], _ = cv.run_tabular("lr", f, y, train, cv.ALL)
    rows.append({"model": "lr", **m})
    graphs = article_graphs(f, c, cv.K, vectors)
    for name, (p, t) in fit_configs(f, y, train, graphs, configs, seeds, epochs, device).items():
        scores[name] = p
        rows.append({"model": name, **cv.evaluate(yt, p, (p >= t).astype(int)), "threshold": round(t, 4)})
    paired = pd.DataFrame([{"a": name, "b": ref, **cv.bootstrap_auc_diff(yt, scores[name], scores[ref], cv.N_BOOT)}
                           for name in configs for ref in ("lr", "early_p_neg")])
    paired["p_bh"] = cv.bh(paired["p"])
    paired["significant"] = paired["p_bh"] <= cv.FDR_Q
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
    a, c = cv.load()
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
               "k": cv.K, "label": cv.DEFINITION, "text_features": bool(text), "limit": limit, "seeds": seeds,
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
