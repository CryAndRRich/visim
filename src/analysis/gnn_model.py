from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

HIDDEN = 64
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 30


class Batch:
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
        loops = np.arange(n)
        r, c = np.concatenate([src, loops]), np.concatenate([dst, loops])
        deg = np.bincount(r, minlength=n).astype(np.float32)
        w = 1.0 / np.sqrt(deg[r] * deg[c])
        self.gcn = torch.sparse_coo_tensor(np.vstack([r, c]), w.astype(np.float32), (n, n)).coalesce().to(device)
        deg_nb = np.maximum(np.bincount(src, minlength=n), 1).astype(np.float32)
        self.mean = torch.sparse_coo_tensor(np.vstack([src, dst]), (1.0 / deg_nb[src]).astype(np.float32),
                                            (n, n)).coalesce().to(device)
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
