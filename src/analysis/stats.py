from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm

from ..classifiers.common import N_BOOT, SEED

Q = 0.05
POWER = 0.8


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def delta_interval(x: np.ndarray, y: np.ndarray, level: float = 0.90, n: int = N_BOOT) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    d = [cliffs_delta(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(n)]
    tail = (1 - level) / 2 * 100
    return float(np.percentile(d, tail)), float(np.percentile(d, 100 - tail))


def detectable_delta(n1: int, n2: int, alpha: float = Q, power: float = POWER) -> float:
    se = np.sqrt((n1 + n2 + 1) / (12 * n1 * n2))
    return float(2 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)


def bh(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = p[order] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def bh_by_family(out: pd.DataFrame, by: list | None = None) -> pd.DataFrame:
    out["p_bh"], out["significant"] = np.nan, False
    for _, g in out[out["p"].notna()].groupby((by or []) + ["family"]):
        adj = bh(g["p"])
        out.loc[g.index, "p_bh"], out.loc[g.index, "significant"] = adj, adj <= Q
    return out
