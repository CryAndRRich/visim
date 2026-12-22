from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
import statsmodels.formula.api as smf

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, TASKS_DIR, load_dev, run_info
from ..processing.snapshot import PROCESSED_DIR
from .matching import CALIPER, PRIMARY, balance, equivalence_fields, family, match, matched_tests
from .stats import bh, bh_by_family, cliffs_delta, delta_interval, detectable_delta

OUT = RESULTS_DIR / "clickbait_effect"
STRUCTURE = {"size": "size", "reply_ratio": "reply_ratio", "max_depth": "max_depth_rec",
             "structural_virality": "structural_virality_rec"}
STRUCTURE_2L = {"max_depth": "max_depth_2l", "structural_virality": "structural_virality_2l"}
SENTIMENT = ["p_neg", "p_uncivil", "polarization", "neg_reply_share", "title_complaint", "title_minus_body"]
ALL_METRICS = list(STRUCTURE) + SENTIMENT
THRESHOLDS = [0.3, 0.5, 0.7]
HARD = ["p_neg_hard", "p_uncivil_hard", "polarization_hard", "neg_reply_share_hard"]
METRICS = list(ALL_METRICS)


def article_table() -> pd.DataFrame:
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


def compare(df: pd.DataFrame, group: pd.Series, metrics: dict, scope: str, equivalence: bool = False) -> pd.DataFrame:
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
    cat = out["scope"].str.startswith("category=") & out["p"].notna()
    out["p_bh_categories"] = np.nan
    for _, g in out[cat].groupby("family"):
        out.loc[g.index, "p_bh_categories"] = bh(g["p"])
    return out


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
