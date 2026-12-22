from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..classifiers.common import N_BOOT, SEED
from .controversy_features import ALL, DEFINITION, GROUPS, K, TOP, base_frame, make_label, split_features, time_split
from .controversy_models import BASELINES, fit_predict, run_baseline, tabular
from .stats import Q, bh

ROLL_BLOCKS = 6


def rolling_folds(a, c, k: int = K, label: str = DEFINITION, label_after_k: bool = True, top: float = TOP,
                  min_comments: int | None = None):
    f0 = base_frame(a, c, k, min_comments, label=label, label_after_k=label_after_k)
    f0 = f0[time_split(f0)].sort_values("published").reset_index(drop=True)
    block = np.minimum((np.arange(len(f0)) * ROLL_BLOCKS) // len(f0), ROLL_BLOCKS - 1)
    for i in range(1, ROLL_BLOCKS):
        sub = f0[block <= i].reset_index(drop=True)
        train = (block[block <= i] < i)
        sub = split_features(sub, c, train, k)
        y = make_label(sub, train, label, top)
        if len(np.unique(y[~train])) < 2 or len(np.unique(y[train])) < 2:
            continue
        yield i, sub, y, train


def rolling(a, c, k: int = K, label: str = DEFINITION, label_after_k: bool = True, top: float = TOP,
            groups: dict | None = None, min_comments: int | None = None) -> pd.DataFrame:
    rows = []
    for i, sub, y, train in rolling_folds(a, c, k, label, label_after_k, top, min_comments):
        test_dates = sub.loc[~train, "published"]
        info = {"fold": i, "n_train": int(train.sum()), "n_test": int((~train).sum()),
                "test_positive_share": round(float(y[~train].mean()), 3),
                "test_start": str(test_dates.min().date()), "test_end": str(test_dates.max().date())}
        for name, feat in BASELINES.items():
            m, _ = run_baseline(feat, sub, y, train)
            rows.append({**info, "model": name, "features": "single", "auc": m["auc"], "pr_auc": m["pr_auc"],
                         "sign": m["sign"], "auc_fixed_sign": m["auc_fixed_sign"]})
        for name in ("lr", "rf", "hgb"):
            est, grid = tabular(name, SEED)
            x = sub[ALL].to_numpy(float)
            score, _, _ = fit_predict(est, grid, x[train], y[train], x[~train])
            rows.append({**info, "model": name, "features": "all", "auc": roc_auc_score(y[~train], score),
                         "pr_auc": average_precision_score(y[~train], score)})
        for cfg, cols in (groups or {}).items():
            if cfg == "all":
                continue
            est, grid = tabular("lr")
            x = sub[cols].to_numpy(float)
            score, _, _ = fit_predict(est, grid, x[train], y[train], x[~train])
            rows.append({**info, "model": "lr", "features": cfg, "auc": roc_auc_score(y[~train], score),
                         "pr_auc": average_precision_score(y[~train], score)})
    return pd.DataFrame(rows)


def rolling_summary(r: pd.DataFrame) -> pd.DataFrame:
    if r.empty:
        return r
    base = r[r["model"] == "hours_to_k"].set_index("fold")["auc"]
    r = r.assign(gain_vs_hours_to_k=r["auc"] - r["fold"].map(base))
    g = r.groupby(["model", "features"])
    out = pd.DataFrame({"folds": g.size(), "auc_mean": g["auc"].mean(), "auc_std": g["auc"].std(ddof=1),
                        "pr_auc_mean": g["pr_auc"].mean(), "gain_mean": g["gain_vs_hours_to_k"].mean(),
                        "gain_std": g["gain_vs_hours_to_k"].std(ddof=1),
                        "gain_positive_folds": g["gain_vs_hours_to_k"].apply(lambda v: int((v > 0).sum()))})
    return out.reset_index().sort_values("auc_mean", ascending=False)


def bootstrap_auc_diff(y, a, b, n: int = N_BOOT, seed: int = SEED) -> dict:
    y, a, b = np.asarray(y), np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.asarray(d)
    p = min(1.0, (2 * min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))
    return {"auc_a": float(roc_auc_score(y, a)), "auc_b": float(roc_auc_score(y, b)),
            "delta": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
            "ci95_low": float(np.percentile(d, 2.5)), "ci95_high": float(np.percentile(d, 97.5)), "p": float(p)}


def paired_tests(scores: pd.DataFrame, n: int = N_BOOT) -> pd.DataFrame:
    y = scores["y"].to_numpy()
    base = [b for b in BASELINES if b in scores]
    strongest = max(base, key=lambda b: roc_auc_score(y, scores[b])) if base else None
    models = [m for m in scores.columns if m not in ("article_id", "y", "majority") and m not in BASELINES
              and ":" not in m]
    pairs = [("model_vs_baseline", m, b) for m in models for b in base]
    for name in ("lr", "rf", "hgb"):
        if f"{name}:all" not in scores:
            continue
        for g in GROUPS:
            for fam, cfg in (("all_vs_only_group", f"only_{g}"), ("all_vs_minus_group", f"all_minus_{g}")):
                if f"{name}:{cfg}" in scores:
                    pairs.append((fam, f"{name}:all", f"{name}:{cfg}"))
    rows = [{"family": fam, "a": a, "b": b, **bootstrap_auc_diff(y, scores[a], scores[b], n),
             "strongest_baseline": b == strongest} for fam, a, b in pairs]
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_bh"], out["significant"] = np.nan, False
    for _, g in out.groupby("family"):
        adj = bh(g["p"])
        out.loc[g.index, "p_bh"], out.loc[g.index, "significant"] = adj, adj <= Q
    return out
