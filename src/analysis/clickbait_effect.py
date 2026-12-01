"""Clickbait effect: do threads under clickbait headlines differ from threads under other headlines?

Articles are split by the clickbait label of data/tasks/clickbait/corpus_labels.csv. Thread metrics come from
threads.parquet (structure, reconstructed tree, first 48 hours) and thread_sentiment.parquet (sentiment from the
models' probabilities, headline complaints, relevance of the comments to the title and to the body). They are
fixed in advance in two families, each with its own Benjamini-Hochberg correction (q = 0.05):
    primary     size, p_neg, reply_ratio, title_minus_body
    secondary   max_depth, structural_virality, p_uncivil, polarization, neg_reply_share, title_complaint
(title_complaint is secondary because a read check of the comments its keyword rule flags found almost none
that complain about the headline: see thread_sentiment --complaint-summary; for the same reason it is never
declared "equivalent": its equivalence column is left empty and `measurable` is False)
(metrics that are missing, e.g. relevance before src.features.embeddings has run, are left out).
For each metric: Mann-Whitney U (two-sided) and Cliff's delta (P(clickbait > other) - P(clickbait < other)),
a 90% bootstrap interval of delta and an equivalence decision (TOST at the 5% level: the 90% interval lies
inside +-EQUIVALENCE, the bound of a "small" effect), and the smallest |delta| the test detects with 80% power.
Done on all articles, per category (also corrected together, column p_bh_categories) and per collection period.
Only articles whose comments were fetched are used; metrics undefined for empty threads are computed on threads
with at least one comment.

Further analyses:
    matched       each clickbait article paired with the most similar other article (cosine of E5 article
                  vectors, same category, published within MATCH_DAYS days, without replacement), threads with no
                  comment included (they count for size; other metrics use the pairs where both threads have
                  comments); paired Wilcoxon signed-rank on each metric, the paired sign effect
                  P(clickbait > match) - P(clickbait < match) and Cliff's delta between the matched groups, each
                  with a 90% bootstrap interval over pairs and the same equivalence rule; repeated on the pairs
                  with cosine >= CALIPER (matched_tests.csv, scope column); covariate balance before and after
                  matching (matched_balance.csv: means and standardized mean differences)
                  (needs data/processed/article_embeddings.npz)
    regression    OLS of each metric (log1p for size) on clickbait + category + publication hour + weekday +
                  log article length (+ collection period when there are several), HC3 standard errors
    hard labels   the unpaired, matched and regression analyses on the hard-label versions of the sentiment
                  metrics (*_hard: shares of comments labelled negative / uncivil), hard_*.csv
    threshold     clickbait = score >= 0.3 / 0.5 / 0.7, and Spearman between the score and each metric
    dev labels    only the articles of the clickbait dev set, with their dev labels; test labels likewise
    tree version  structural metrics on the two-level tree instead of the reconstructed tree

Usage (from the project root, after `python -m src.analysis.thread_sentiment`):
    python -m src.analysis.clickbait_effect     # writes results/clickbait_effect/
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, norm, spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

from ..classifiers.common import CSV_ENCODING, N_BOOT, RESULTS_DIR, SEED, TASKS_DIR, load_dev, run_info
from ..processing.snapshot import PROCESSED_DIR

OUT = RESULTS_DIR / "clickbait_effect"
STRUCTURE = {"size": "size", "reply_ratio": "reply_ratio", "max_depth": "max_depth_rec",
             "structural_virality": "structural_virality_rec"}
STRUCTURE_2L = {"max_depth": "max_depth_2l", "structural_virality": "structural_virality_2l"}
SENTIMENT = ["p_neg", "p_uncivil", "polarization", "neg_reply_share", "title_complaint", "title_minus_body"]
ALL_METRICS = list(STRUCTURE) + SENTIMENT
PRIMARY = ["size", "p_neg", "reply_ratio", "title_minus_body"]
THRESHOLDS = [0.3, 0.5, 0.7]
Q = 0.05
EQUIVALENCE = 0.147   # |Cliff's delta| below this is "negligible" (Romano et al., 2006)
POWER = 0.8
MATCH_DAYS = 7
CALIPER = 0.9          # sensitivity: only pairs at least this similar
NOT_MEASURABLE = {"title_complaint"}   # the keyword rule does not find headline complaints (read check)
HARD = ["p_neg_hard", "p_uncivil_hard", "polarization_hard", "neg_reply_share_hard"]
METRICS = list(ALL_METRICS)   # narrowed to the metrics present in the data by article_table()


def article_table() -> pd.DataFrame:
    """One row per article with fetched comments: clickbait label/score, metadata and thread metrics."""
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet")
    a = a[[c for c in ["article_id", "category", "published_at", "word_count", "comments_status", "period"]
           if c in a.columns]]
    a = a[a["comments_status"] == "done"].drop(columns="comments_status")
    if "period" not in a:
        a["period"] = "p1"
    t = pd.read_parquet(PROCESSED_DIR / "threads.parquet").drop(columns=["window"], errors="ignore")
    s = pd.read_parquet(PROCESSED_DIR / "thread_sentiment.parquet")
    cb = pd.read_csv(TASKS_DIR / "clickbait" / "corpus_labels.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    cb = cb.rename(columns={"id": "article_id", "label": "clickbait", "score": "clickbait_score"})
    a["article_id"] = a["article_id"].astype(str)
    t["article_id"] = t["article_id"].astype(str)
    s["article_id"] = s["article_id"].astype(str)
    df = (a.merge(t.drop(columns=["category", "published_at"]), on="article_id", how="left")
           .merge(s, on="article_id", how="left").merge(cb, on="article_id", how="left"))
    if df["clickbait"].isna().any():
        raise ValueError("articles without a clickbait label")
    local = pd.to_datetime(df["published_at"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    df["hour"], df["weekday"] = local.dt.hour, local.dt.weekday
    for k, col in STRUCTURE.items():
        df[k] = df[col]
    METRICS[:] = [m for m in ALL_METRICS if m in df and df[m].notna().any()]
    empty = df["size"] == 0
    undefined = ([m for m in METRICS if m != "size"] + [c for c in STRUCTURE.values() if c != "size"]
                 + [m for m in HARD if m in df])
    df.loc[empty, sorted(set(undefined) | set(STRUCTURE_2L.values()))] = np.nan
    return df


def family(metric: str) -> str:
    return "primary" if metric.replace("_hard", "") in PRIMARY else "secondary"


def equivalence_fields(name: str, lo: float, hi: float) -> dict:
    """TOST decision from a 90% interval; left empty for metrics that do not measure what they name."""
    if name in NOT_MEASURABLE:
        return {"equivalent": np.nan, "measurable": False}
    return {"equivalent": bool(-EQUIVALENCE < lo and hi < EQUIVALENCE), "measurable": True}


def delta_interval(x: np.ndarray, y: np.ndarray, level: float = 0.90, n: int = N_BOOT) -> tuple[float, float]:
    """Percentile bootstrap interval of Cliff's delta, resampling each group."""
    rng = np.random.default_rng(SEED)
    d = [cliffs_delta(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(n)]
    tail = (1 - level) / 2 * 100
    return float(np.percentile(d, tail)), float(np.percentile(d, 100 - tail))


def detectable_delta(n1: int, n2: int, alpha: float = Q, power: float = POWER) -> float:
    """Smallest |Cliff's delta| a two-sided Mann-Whitney test detects with the given power (normal approximation:
    delta = 2 AUC - 1 and SE(AUC) = sqrt((n1 + n2 + 1) / (12 n1 n2)) under the null)."""
    se = np.sqrt((n1 + n2 + 1) / (12 * n1 * n2))
    return float(2 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)


def bh_by_family(out: pd.DataFrame, p_col: str = "p", by: list | None = None) -> pd.DataFrame:
    """BH-corrected p (p_bh) and decision within each metric family (and within groups `by`)."""
    out["p_bh"], out["significant"] = np.nan, False
    keys = (by or []) + ["family"]
    for _, g in out[out[p_col].notna()].groupby(keys):
        rej, p_bh, _, _ = multipletests(g[p_col], alpha=Q, method="fdr_bh")
        out.loc[g.index, "p_bh"], out.loc[g.index, "significant"] = p_bh, rej
    return out


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) - P(X < Y), from the Mann-Whitney U statistic."""
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def compare(df: pd.DataFrame, group: pd.Series, metrics: dict, scope: str, equivalence: bool = False) -> pd.DataFrame:
    """Mann-Whitney U and Cliff's delta for each metric; BH correction within each family of this call.
    With `equivalence`: 90% bootstrap interval of delta, TOST decision and detectable delta."""
    rows = []
    for name, col in metrics.items():
        d = df[[col]].assign(g=group.to_numpy()).dropna()
        x, y = d.loc[d["g"] == 1, col].to_numpy(), d.loc[d["g"] == 0, col].to_numpy()
        row = {"scope": scope, "metric": name, "n_clickbait": len(x), "n_other": len(y),
               "median_clickbait": np.median(x) if len(x) else np.nan,
               "median_other": np.median(y) if len(y) else np.nan,
               "mean_clickbait": x.mean() if len(x) else np.nan, "mean_other": y.mean() if len(y) else np.nan}
        row["family"] = family(name)
        if len(x) >= 2 and len(y) >= 2:
            row["p"] = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
            row["cliffs_delta"] = cliffs_delta(x, y)
            if equivalence:
                lo, hi = delta_interval(x, y)
                row.update({"delta_ci90_low": lo, "delta_ci90_high": hi, **equivalence_fields(name, lo, hi),
                            "detectable_delta_80": detectable_delta(len(x), len(y))})
        rows.append(row)
    out = pd.DataFrame(rows)
    if "p" not in out:
        out["p"] = np.nan
    return bh_by_family(out)


def main_tests(df: pd.DataFrame, metrics: list | None = None) -> pd.DataFrame:
    metrics = {m: m for m in (metrics or METRICS)}
    parts = [compare(df, df["clickbait"], metrics, "all", equivalence=True)]
    for cat, g in df.groupby("category"):
        parts.append(compare(g, g["clickbait"], metrics, f"category={cat}", equivalence=True))
    if df["period"].nunique() > 1:
        for period, g in df.groupby("period"):
            parts.append(compare(g, g["clickbait"], metrics, f"period={period}", equivalence=True))
    out = pd.concat(parts, ignore_index=True)
    # p_bh corrects within one scope and family; p_bh_categories over all per-category tests of a family
    cat = out["scope"].str.startswith("category=") & out["p"].notna()
    out["p_bh_categories"] = np.nan
    for _, g in out[cat].groupby("family"):
        out.loc[g.index, "p_bh_categories"] = multipletests(g["p"], alpha=Q, method="fdr_bh")[1]
    return out


def match(df: pd.DataFrame) -> pd.DataFrame:
    """Clickbait articles paired with the most similar other article of the same category published within
    MATCH_DAYS days (cosine of the E5 article vectors, greedy by similarity, without replacement). Threads with no
    comment take part. Greedy matching handles the candidates in decreasing similarity, so the pairs with
    cosine >= c are exactly those a matching with caliper c would form."""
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
    """P(a > b) - P(a < b) over the pairs (Cliff's delta restricted to the matched pairs)."""
    return float(np.sign(a - b).mean())


def paired_effects(df: pd.DataFrame, pairs: pd.DataFrame, metrics: list, scope: str) -> pd.DataFrame:
    """For each metric, on the pairs where both values exist: Wilcoxon signed-rank on clickbait minus match,
    the sign effect and Cliff's delta between the matched groups, each with a 90% bootstrap interval over pairs
    (TOST against +-EQUIVALENCE on the sign effect). BH within each family."""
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
    """paired_effects on all pairs and on the pairs with cosine >= CALIPER."""
    return pd.concat([paired_effects(df, pairs, metrics, "all pairs"),
                      paired_effects(df, pairs[pairs["cosine"] >= CALIPER], metrics, f"cosine>={CALIPER}")],
                     ignore_index=True)


def smd(x: np.ndarray, y: np.ndarray) -> float:
    """Standardized mean difference (pooled standard deviation of the two groups)."""
    s = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2) if len(x) > 1 and len(y) > 1 else np.nan
    return float((np.mean(x) - np.mean(y)) / s) if s and s > 0 else 0.0


def balance(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Covariate means of the clickbait articles, all other articles and the matched other articles, with the
    standardized mean difference before (clickbait vs all others) and after matching (matched clickbait vs their
    matches), for all pairs and the pairs with cosine >= CALIPER; plus the pair similarity and time gap."""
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


def regression(df: pd.DataFrame, metrics: list | None = None) -> pd.DataFrame:
    rows = []
    d = df.assign(log_words=np.log1p(df["word_count"].fillna(0)))
    formula = "y ~ clickbait + C(category) + C(hour) + C(weekday) + log_words"
    if d["period"].nunique() > 1:
        formula += " + C(period)"
    for m in metrics or METRICS:
        y = np.log1p(d[m]) if m == "size" else d[m]
        dd = d.assign(y=y).dropna(subset=["y"])
        fit = smf.ols(formula, data=dd).fit(cov_type="HC3")
        lo, hi = fit.conf_int().loc["clickbait"]
        rows.append({"metric": m, "outcome": "log1p(size)" if m == "size" else m, "n": int(fit.nobs),
                     "coef_clickbait": fit.params["clickbait"], "ci95_low": lo, "ci95_high": hi,
                     "p": fit.pvalues["clickbait"], "family": family(m), "controls": formula.split("~ ")[1]})
    return bh_by_family(pd.DataFrame(rows))


def thresholds(df: pd.DataFrame) -> pd.DataFrame:
    metrics = {m: m for m in METRICS}
    parts = [compare(df, (df["clickbait_score"] >= t).astype(int), metrics, f"score>={t}") for t in THRESHOLDS]
    out = pd.concat(parts, ignore_index=True)
    rho = []
    for m in METRICS:
        d = df[["clickbait_score", m]].dropna()
        r = spearmanr(d["clickbait_score"], d[m])
        rho.append({"metric": m, "spearman_rho": float(r.correlation), "p": float(r.pvalue), "n": len(d),
                    "family": family(m)})
    return out, bh_by_family(pd.DataFrame(rho))


def dev_labels(df: pd.DataFrame) -> pd.DataFrame:
    dev = load_dev("clickbait")
    titles = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title"])
    titles["article_id"] = titles["article_id"].astype(str)
    lab = dev[["title", "label"]].merge(titles, on="title", how="inner")
    d = df.merge(lab[["article_id", "label"]], on="article_id", how="inner")
    parts = [compare(d, d["label"].astype(int), {m: m for m in METRICS}, "dev labels")]
    test = TASKS_DIR / "clickbait" / "test.csv"
    if test.exists():
        t = pd.read_csv(test, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
        t = t[t["label"].str.strip().isin(["0", "1"])]
        dt = df.merge(t[["id", "label"]].rename(columns={"id": "article_id"}), on="article_id", how="inner")
        if dt["label"].nunique() == 2:
            parts.append(compare(dt, dt["label"].astype(int), {m: m for m in METRICS}, "test labels"))
    return pd.concat(parts, ignore_index=True)


def tree_version(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([compare(df, df["clickbait"], {k: v for k, v in STRUCTURE.items() if k in STRUCTURE_2L},
                              "reconstructed tree"),
                      compare(df, df["clickbait"], STRUCTURE_2L, "two-level tree")], ignore_index=True)


def run() -> dict:
    df = article_table()
    tables = {"tests.csv": main_tests(df), "regression.csv": regression(df)}
    tables["threshold_tests.csv"], tables["spearman.csv"] = thresholds(df)
    tables["dev_label_tests.csv"] = dev_labels(df)
    tables["tree_version.csv"] = tree_version(df)
    hard = [m for m in HARD if m in df and df[m].notna().any()]
    if hard:
        tables["hard_tests.csv"] = main_tests(df, hard)
        tables["hard_regression.csv"] = regression(df, hard)
    pairs = match(df)
    if len(pairs):
        tables["matched_pairs.csv"] = pairs
        tables["matched_tests.csv"] = matched_tests(df, pairs, METRICS)
        tables["matched_balance.csv"] = balance(df, pairs)
        if hard:
            tables["hard_matched_tests.csv"] = matched_tests(df, pairs, hard)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.round(4).to_csv(OUT / name, index=False, encoding=CSV_ENCODING)
    overall = tables["tests.csv"].query("scope == 'all'")
    summary = {
        **run_info(), "articles": int(len(df)), "clickbait": int(df["clickbait"].sum()),
        "threads_with_comments": int((df["size"] > 0).sum()),
        "clickbait_with_comments": int(((df["size"] > 0) & (df["clickbait"] == 1)).sum()),
        "metrics": METRICS, "primary": [m for m in PRIMARY if m in METRICS],
        "periods": df["period"].value_counts().to_dict(),
        "overall": overall[["metric", "family", "median_clickbait", "median_other", "cliffs_delta", "delta_ci90_low",
                            "delta_ci90_high", "equivalent", "detectable_delta_80", "p", "p_bh",
                            "significant"]].round(4).to_dict("records"),
        "matched": (tables["matched_tests.csv"][["scope", "metric", "pairs", "mean_difference", "sign_effect",
                                                 "sign_ci90_low", "sign_ci90_high", "equivalent", "p", "p_bh"]]
                    .round(4).to_dict("records") if "matched_tests.csv" in tables else "no article embeddings"),
        "matched_pairs": int(len(pairs)),
        "matched_pairs_caliper": int((pairs["cosine"] >= CALIPER).sum()) if len(pairs) else 0,
        "max_abs_smd_after": (float(tables["matched_balance.csv"]["smd_after"].abs().max())
                              if "matched_balance.csv" in tables else None),
        "regression": tables["regression.csv"][["metric", "coef_clickbait", "ci95_low", "ci95_high", "p_bh"]]
                      .round(4).to_dict("records"),
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    return summary


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Compare threads under clickbait and other headlines").parse_args(argv)
    print(json.dumps(run(), indent=2, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
