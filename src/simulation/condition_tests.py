from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, spearmanr, wilcoxon

from ..analysis.stats import bh, cliffs_delta
from ..classifiers.common import N_BOOT, SEED
from .thread_table import BASELINES, CONDITIONS, metric_names


def wide(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    return table.pivot(index="article_id", columns="source", values=metric)


def distribution_tests(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        for src in CONDITIONS + ["retrieval"]:
            d = w[["real", src]].dropna()
            x, y = d[src].to_numpy(), d["real"].to_numpy()
            diff = x - y
            try:
                p_w = wilcoxon(x, y).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p_w = math.nan
            rows.append({"metric": m, "source": src, "n": len(d), "median_real": np.median(y),
                         "median_source": np.median(x), "cliffs_delta": cliffs_delta(x, y),
                         "p_mannwhitney": mannwhitneyu(x, y, alternative="two-sided").pvalue,
                         "p_ks": ks_2samp(x, y).pvalue, "median_paired_difference": float(np.median(diff)),
                         "source_higher_share": float((diff > 0).mean()), "p_wilcoxon": p_w})
    out = pd.DataFrame(rows)
    for col in ("p_mannwhitney", "p_ks", "p_wilcoxon"):
        out[col + "_bh"] = bh(out[col])
    return out


def condition_tests(table: pd.DataFrame) -> pd.DataFrame:
    present = set(table["source"])
    pairs = [("A", "B", "all"), ("A", "C", "all"), ("A", "C", "clickbait"), ("A", "C", "other"), ("A", "D", "all"),
             ("B", "D", "all"), ("A", "AR", "all"), ("AR", "D", "all")]
    pairs += [("A", c, "all") for c in CONDITIONS if "_" in c]
    pairs = [x for x in pairs if x[0] in present and x[1] in present]
    pairs += [(c, b, "all") for c in CONDITIONS for b in BASELINES]
    clickbait = table.drop_duplicates("article_id").set_index("article_id")["clickbait"]
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        err = w.drop(columns="real").sub(w["real"], axis=0).abs()
        for a, b, group in pairs:
            d = err[[a, b]].dropna()
            if group != "all":
                d = d[clickbait.reindex(d.index).eq(1 if group == "clickbait" else 0)]
            diff = d[a] - d[b]
            try:
                p = wilcoxon(d[a], d[b]).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p = math.nan
            rows.append({"metric": m, "source_a": a, "source_b": b, "articles": group, "n": len(d),
                         "mae_a": d[a].mean(), "mae_b": d[b].mean(), "median_error_a": d[a].median(),
                         "median_error_b": d[b].median(), "a_better_share": float((diff < 0).mean()), "p": p})
    out = pd.DataFrame(rows)
    ok = out["p"].notna()
    out["p_bh"] = np.nan
    out.loc[ok, "p_bh"] = bh(out.loc[ok, "p"])
    return out


def spearman_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        for src in CONDITIONS + BASELINES:
            d = w[["real", src]].dropna()
            rho, p = spearmanr(d[src], d["real"]) if d[src].nunique() > 1 else (math.nan, math.nan)
            rows.append({"metric": m, "source": src, "n": len(d), "rho": rho, "p": p})
    out = pd.DataFrame(rows)
    ok = out["p"].notna()
    out["p_bh"] = np.nan
    out.loc[ok, "p_bh"] = bh(out.loc[ok, "p"])
    return out


def spearman_diff(table: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        for c in CONDITIONS:
            for b in BASELINES:
                d = w[["real", c, b]].dropna()
                if len(d) < 10 or d[c].nunique() < 2 or d[b].nunique() < 2:
                    continue
                x = d.to_numpy()
                rho = lambda v: spearmanr(v[:, 1], v[:, 0])[0] - spearmanr(v[:, 2], v[:, 0])[0]
                boot = []
                for _ in range(N_BOOT):
                    v = x[rng.integers(0, len(x), len(x))]
                    if len(np.unique(v[:, 1])) > 1 and len(np.unique(v[:, 2])) > 1:
                        boot.append(rho(v))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({"metric": m, "source": c, "baseline": b, "n": len(d), "rho_source":
                             spearmanr(d[c], d["real"])[0], "rho_baseline": spearmanr(d[b], d["real"])[0],
                             "difference": rho(x), "ci_low": lo, "ci_high": hi,
                             "source_better": bool(lo > 0), "baseline_better": bool(hi < 0)})
    return pd.DataFrame(rows)
