from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon

from ..analysis.stats import Q, bh
from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, run_info
from .evaluate import OUT
from .prompts import GENERATED, SIM_DIR, chosen_articles
from .thread_table import metric_names, simulated_comments, simulated_table

BASE = GENERATED / "rewrite"
DIRECTIONS = {"neutral": SIM_DIR / "rewritten_neutral.csv", "clickbait": SIM_DIR / "rewritten_clickbait.csv"}
EFFECT = RESULTS_DIR / "clickbait_effect"
ALPHA, POWER = 0.05, 0.80


def replicate_table(kind: str) -> pd.DataFrame:
    parts = []
    for d in sorted(BASE.glob(f"{kind}_r*")):
        if (d / "sentiment_scores.csv").exists() and (d / "incivility_scores.csv").exists():
            parts.append(simulated_table(simulated_comments(d), d).assign(replicate=d.name.rsplit("_r", 1)[1]))
    if not parts:
        raise FileNotFoundError(f"no labelled {kind}_r* runs in {BASE}")
    return pd.concat(parts, ignore_index=True)


def expected_directions(matched: bool = True) -> dict:
    path = EFFECT / ("matched_tests.csv" if matched else "tests.csv")
    if not path.exists():
        return {}
    t = pd.read_csv(path, encoding=CSV_ENCODING)
    if "scope" in t:
        t = t[t["scope"] == "all"]
    t = t[t["significant"].astype(bool)]
    col = "mean_difference" if matched and "mean_difference" in t else "cliffs_delta"
    return {m: float(np.sign(v)) for m, v in zip(t["metric"], t[col]) if np.sign(v)}


def real_gaps() -> dict:
    path = EFFECT / "tests.csv"
    if not path.exists():
        return {}
    t = pd.read_csv(path, encoding=CSV_ENCODING)
    if "scope" in t:
        t = t[t["scope"] == "all"]
    if not {"mean_clickbait", "mean_other"} <= set(t.columns):
        return {}
    return {m: abs(float(a - b)) for m, a, b in zip(t["metric"], t["mean_clickbait"], t["mean_other"])}


def matched_differences() -> dict:
    path = EFFECT / "matched_tests.csv"
    if not path.exists():
        return {}
    t = pd.read_csv(path, encoding=CSV_ENCODING)
    return dict(zip(t["metric"], t["mean_difference"])) if "mean_difference" in t else {}


def paired_power(diff: pd.Series, margin: float | None) -> dict:
    n = len(diff)
    if n < 3:
        return {}
    df = n - 1
    se = float(diff.std(ddof=1) / np.sqrt(n))
    mean = float(diff.mean())
    q90 = student_t.ppf(0.95, df)
    out = {"sd_change": float(diff.std(ddof=1)), "se_change": se, "ci90_low": mean - q90 * se,
           "ci90_high": mean + q90 * se, "mde_80": (student_t.ppf(1 - ALPHA / 2, df) + student_t.ppf(POWER, df)) * se,
           "margin": margin if margin else np.nan, "p_tost": np.nan, "equivalent": np.nan}
    if margin and se > 0:
        p_low = 1 - student_t.cdf((mean + margin) / se, df)
        p_high = student_t.cdf((mean - margin) / se, df)
        out["p_tost"] = float(max(p_low, p_high))
        out["equivalent"] = bool(out["p_tost"] < ALPHA)
    return out


def run() -> dict:
    original = replicate_table("original")
    metrics = metric_names(original)
    expected, unmatched = expected_directions(True), expected_directions(False)
    gaps, matched_diff = real_gaps(), matched_differences()
    rows, noise = [], []
    spread = original.groupby(["source", "article_id"])[metrics].std(ddof=1).groupby("source").mean()
    for direction, path in DIRECTIONS.items():
        if not path.exists() or not any(BASE.glob(f"{direction}_r*")):
            continue
        ids = set(pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"])
        new = replicate_table(direction)
        for cond in sorted(new["source"].unique()):
            o = original[(original["source"] == cond) & original["article_id"].isin(ids)]
            n = new[new["source"] == cond]
            o_mean = o.groupby("article_id")[metrics].mean()
            n_mean = n.groupby("article_id")[metrics].mean()
            for m in [m for m in metrics if m in n_mean and n_mean[m].notna().any()]:
                d = pd.DataFrame({"original": o_mean[m], "rewritten": n_mean[m]}).dropna()
                diff = d["rewritten"] - d["original"]
                p = float(wilcoxon(d["rewritten"], d["original"]).pvalue) if (diff != 0).any() else 1.0
                sign = expected.get(m, 0.0)
                exp = (-sign if direction == "neutral" else sign) if sign else np.nan
                sign_u = unmatched.get(m, 0.0)
                exp_u = (-sign_u if direction == "neutral" else sign_u) if sign_u else np.nan
                rows.append({"direction": direction, "condition": cond, "metric": m, "articles": len(d),
                             "replicates": int(n["replicate"].nunique()), "mean_original": d["original"].mean(),
                             "mean_rewritten": d["rewritten"].mean(), "mean_change": diff.mean(),
                             "median_change": diff.median(), "share_up": float((diff > 0).mean()),
                             "share_down": float((diff < 0).mean()), "replicate_sd": spread.loc[cond, m],
                             "change_over_noise": abs(diff.mean()) / spread.loc[cond, m] if spread.loc[cond, m] else np.nan,
                             **paired_power(diff, gaps.get(m)),
                             "real_matched_difference": matched_diff.get(m, np.nan),
                             "p": p, "expected_direction": exp,
                             "moved_as_expected": bool(np.sign(diff.median()) == exp) if exp == exp else np.nan,
                             "expected_direction_unmatched": exp_u,
                             "moved_as_expected_unmatched": bool(np.sign(diff.median()) == exp_u)
                             if exp_u == exp_u else np.nan})
    out = pd.DataFrame(rows)
    out["p_bh"] = np.nan
    for _, g in out.groupby(["direction", "condition"]):
        out.loc[g.index, "p_bh"] = bh(g["p"])
    out["significant"] = out["p_bh"] < Q
    noise = spread.reset_index().rename(columns={"source": "condition"})
    OUT.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(OUT / "rewrite.csv", index=False, encoding=CSV_ENCODING)
    noise.round(4).to_csv(OUT / "rewrite_noise.csv", index=False, encoding=CSV_ENCODING)
    checks = {}
    for direction, path in DIRECTIONS.items():
        check = path.with_name(path.stem + "_check.csv")
        if check.exists():
            c = pd.read_csv(check, encoding=CSV_ENCODING)
            checks[direction] = {"titles": len(c), "mean_score_original": round(float(c["score_original"].mean()), 4),
                                 "mean_score_rewritten": round(float(c["score_rewritten"].mean()), 4)}
    eq = out[out["margin"].notna()]
    summary = {**run_info(), "expected_from_matched_clickbait_effect": expected,
               "expected_from_unmatched_clickbait_effect": unmatched, "equivalence_margins": gaps,
               "title_checks": checks,
               "significant": out[out["significant"]][["direction", "condition", "metric", "mean_change", "p_bh"]]
               .round(4).to_dict("records"),
               "equivalent": f"{int(eq['equivalent'].fillna(False).astype(bool).sum())} of {len(eq)} tests with a margin",
               "not_equivalent": eq[~eq["equivalent"].fillna(False).astype(bool)][
                   ["direction", "condition", "metric", "mean_change", "ci90_low", "ci90_high", "margin", "mde_80"]]
               .round(4).to_dict("records")}
    (OUT / "rewrite.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return summary


def sheets() -> dict:
    from ..processing.snapshot import PROCESSED_DIR
    chosen = chosen_articles()
    titles = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title"])
    titles = titles.assign(article_id=titles["article_id"].astype(str)).rename(columns={"title": "original_title"})
    cb = chosen[chosen["clickbait"] == 1]
    other = chosen[chosen["clickbait"] == 0]
    counts = cb["category"].value_counts()
    picked = [g.sample(min(len(g), int(counts.get(cat, 0))), random_state=42) for cat, g in other.groupby("category")]
    short = len(cb) - sum(len(x) for x in picked)
    if short > 0:
        rest = other.drop(pd.concat(picked).index)
        picked.append(rest.sample(min(short, len(rest)), random_state=42))
    out = {}
    for direction, frame in (("neutral", cb), ("clickbait", pd.concat(picked))):
        path = DIRECTIONS[direction]
        if path.exists():
            old = pd.read_csv(path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
            if "title" in old and (old["title"].str.strip() != "").any():
                raise FileExistsError(f"{path} already has titles; delete it by hand to draw new sheets")
        sheet = frame[["article_id"]].merge(titles, on="article_id").assign(title="")
        sheet.to_csv(path, index=False, encoding=CSV_ENCODING)
        out[direction] = len(sheet)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Headline rewrite scenario, both directions")
    p.add_argument("command", choices=["sheets", "evaluate"])
    a = p.parse_args(argv)
    if a.command == "sheets":
        try:
            print(json.dumps(sheets()))
        except FileExistsError as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    print(json.dumps(run(), indent=2, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
