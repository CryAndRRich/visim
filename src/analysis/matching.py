from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..classifiers.common import N_BOOT, SEED
from .stats import bh_by_family, cliffs_delta

PRIMARY = ["size", "p_neg", "reply_ratio", "title_minus_body"]
EQUIVALENCE = 0.147
MATCH_DAYS = 7
CALIPER = 0.9
NOT_MEASURABLE = {"title_complaint"}


def family(metric: str) -> str:
    return "primary" if metric.replace("_hard", "") in PRIMARY else "secondary"


def equivalence_fields(name: str, lo: float, hi: float) -> dict:
    if name in NOT_MEASURABLE:
        return {"equivalent": np.nan, "measurable": False}
    return {"equivalent": bool(-EQUIVALENCE < lo and hi < EQUIVALENCE), "measurable": True}


def match(df: pd.DataFrame) -> pd.DataFrame:
    from ..features.embeddings import ARTICLE_VECTORS, load_article_vectors
    if not ARTICLE_VECTORS.exists():
        return pd.DataFrame()
    ids, body, _ = load_article_vectors()
    pos = {a: i for i, a in enumerate(ids)}
    d = df[df["article_id"].isin(pos)].copy()
    d["published"] = pd.to_datetime(d["published_at"], utc=True)
    treated, control = d[d["clickbait"] == 1], d[d["clickbait"] == 0]
    cand = []
    for t in treated.itertuples():
        c = control[(control["category"] == t.category)
                    & ((control["published"] - t.published).abs() <= pd.Timedelta(days=MATCH_DAYS))]
        if len(c):
            sim = body[[pos[x] for x in c["article_id"]]] @ body[pos[t.article_id]]
            cand += [(float(v), t.article_id, cid) for v, cid in zip(sim, c["article_id"])]
    pairs, used_t, used_c = [], set(), set()
    for sim, t, c in sorted(cand, reverse=True):
        if t not in used_t and c not in used_c:
            pairs.append({"article_id": t, "match_id": c, "cosine": sim})
            used_t.add(t)
            used_c.add(c)
    return pd.DataFrame(pairs, columns=["article_id", "match_id", "cosine"])


def sign_effect(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sign(a - b).mean())


def paired_effects(df: pd.DataFrame, pairs: pd.DataFrame, metrics: list, scope: str) -> pd.DataFrame:
    by = df.set_index("article_id")
    rows = []
    for m in metrics:
        a = by.loc[pairs["article_id"], m].to_numpy(float)
        b = by.loc[pairs["match_id"], m].to_numpy(float)
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        diff = a - b
        row = {"scope": scope, "metric": m, "family": family(m), "pairs": int(ok.sum())}
        if len(a) < 2:
            rows.append(row)
            continue
        rng = np.random.default_rng(SEED)
        boot = np.array([(sign_effect(a[i], b[i]), cliffs_delta(a[i], b[i]))
                         for i in (rng.integers(0, len(a), len(a)) for _ in range(N_BOOT))])
        lo, hi = np.percentile(boot, [5, 95], axis=0)
        row.update({"mean_clickbait": a.mean(), "mean_match": b.mean(), "mean_difference": diff.mean(),
                    "median_difference": np.median(diff), "clickbait_higher_share": float((diff > 0).mean()),
                    "tied_share": float((diff == 0).mean()),
                    "sign_effect": sign_effect(a, b), "sign_ci90_low": lo[0], "sign_ci90_high": hi[0],
                    "cliffs_delta": cliffs_delta(a, b), "delta_ci90_low": lo[1], "delta_ci90_high": hi[1],
                    **equivalence_fields(m, lo[0], hi[0]),
                    "p": float(wilcoxon(a, b).pvalue) if (diff != 0).any() else 1.0})
        rows.append(row)
    out = pd.DataFrame(rows)
    if "p" not in out:
        out["p"] = np.nan
    return bh_by_family(out, by=["scope"])


def matched_tests(df: pd.DataFrame, pairs: pd.DataFrame, metrics: list) -> pd.DataFrame:
    return pd.concat([paired_effects(df, pairs, metrics, "all pairs"),
                      paired_effects(df, pairs[pairs["cosine"] >= CALIPER], metrics, f"cosine>={CALIPER}")],
                     ignore_index=True)


def smd(x: np.ndarray, y: np.ndarray) -> float:
    s = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2) if len(x) > 1 and len(y) > 1 else np.nan
    return float((np.mean(x) - np.mean(y)) / s) if s and s > 0 else 0.0


def balance(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(log_words=np.log1p(df["word_count"].fillna(0)), weekend=(df["weekday"] >= 5).astype(int))
    for cat in sorted(d["category"].dropna().unique()):
        d[f"category={cat}"] = (d["category"] == cat).astype(int)
    for wd in range(7):
        d[f"weekday={wd}"] = (d["weekday"] == wd).astype(int)
    if d["period"].nunique() > 1:
        for per in sorted(d["period"].unique()):
            d[f"period={per}"] = (d["period"] == per).astype(int)
    covs = (["hour", "weekday", "weekend", "log_words"] + [c for c in d if c.startswith("category=")]
            + [c for c in d if c.startswith("weekday=")] + [c for c in d if c.startswith("period=")])
    by = d.set_index("article_id")
    treated, others = d[d["clickbait"] == 1], d[d["clickbait"] == 0]
    rows = []
    for scope, pr in (("all pairs", pairs), (f"cosine>={CALIPER}", pairs[pairs["cosine"] >= CALIPER])):
        t, m = by.loc[pr["article_id"]], by.loc[pr["match_id"]]
        for cov in covs:
            rows.append({"scope": scope, "covariate": cov, "pairs": len(pr),
                         "mean_clickbait_all": treated[cov].mean(), "mean_other_all": others[cov].mean(),
                         "smd_before": smd(treated[cov].to_numpy(float), others[cov].to_numpy(float)),
                         "mean_clickbait_matched": t[cov].mean(), "mean_match": m[cov].mean(),
                         "smd_after": smd(t[cov].to_numpy(float), m[cov].to_numpy(float))})
        gap = ((pd.to_datetime(t["published_at"], utc=True).reset_index(drop=True)
                - pd.to_datetime(m["published_at"], utc=True).reset_index(drop=True)).dt.total_seconds()
               .to_numpy() / 86400)
        for name, v in (("cosine", pr["cosine"].to_numpy()), ("abs_days_apart", np.abs(gap))):
            rows.append({"scope": scope, "covariate": name, "pairs": len(pr), "mean_match": float(np.mean(v)),
                         "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))})
    return pd.DataFrame(rows)
