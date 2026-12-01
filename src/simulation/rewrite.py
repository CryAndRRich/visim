"""Headline rewrite scenario of the reader simulation, in both directions and with replicates.

Clickbait articles of the simulated set get a neutral headline (data/simulation/rewritten_neutral.csv) and as many
other articles get a clickbait headline (rewritten_clickbait.csv); both files hold article_id,title. Threads are
generated for conditions A and C with the original and the rewritten headline, REPLICATES times each with other
sampling seeds (`generate run --seed-offset k`), in data/simulation/generated/rewrite/:
    original_r0, original_r1, original_r2     original headlines of all rewritten articles
    neutral_r0 ...                            neutral headlines
    clickbait_r0 ...                          clickbait headlines
each labelled like any run (src.simulation.label). Per article and condition, every thread metric is averaged over
the replicates, then rewritten vs original is tested with the Wilcoxon signed-rank test (BH within each direction
and condition). Threads the generator gave up on are left out (src.simulation.evaluate.INCLUDE_FAILED).

Noise and power, per direction, condition and metric, from the per-article changes (rewritten mean minus original
mean, the unit of the test):
    replicate_sd, change_over_noise   the spread of a single thread between replicates of the original headline, and
                       |mean change| over it (kept for comparison; it is not the precision of the mean change)
    se_change          paired standard error of the mean change over articles (SD of the changes / sqrt(articles))
    ci90_low/high      90% t interval of the mean change
    mde_80             smallest true mean change the paired t test (two-sided 5%) detects with 80% power:
                       (t_0.975 + t_0.80) * se_change
    margin, p_tost, equivalent   two one-sided t tests (TOST, 5%) against +-margin, the equivalence margin being the
                       raw gap between clickbait and other articles of the real threads (results/clickbait_effect/
                       tests.csv, all articles, mean_clickbait - mean_other): the headline gap that real readers show
                       before any topic matching, an upper bound of the headline effect. Equivalent means the
                       simulated change is smaller than that gap (90% interval inside +-margin). Metrics without a real
                       gap (e.g. self_bleu_4) get no margin.

The expected direction comes from the topic-matched clickbait-effect comparison (results/clickbait_effect/
matched_tests.csv: each clickbait article against its most similar other article): for a metric with a significant
matched difference, a neutral headline should move it against the sign of that difference and a clickbait headline
with it. The unmatched comparison (tests.csv, all articles) is kept as a second column (expected_direction_unmatched,
moved_as_expected_unmatched); it mixes the headline with the topics that clickbait headlines come with. Without a
significant difference no direction is expected: real readers then showed no headline effect, and a simulation that
also shows none (an equivalent change) agrees with them.

    python -m src.simulation.rewrite sheets     # the two title sheets (article_id, original_title, empty title)
    (write the titles: neutral = same facts without curiosity gaps or emotional words, information from the title
     and sapo only; clickbait = the same facts with a curiosity gap or emotional wording, nothing invented; then
     check them with `python -m src.simulation.label titles --titles <file>`)
    python -m src.simulation.rewrite evaluate   # -> results/simulation_eval/rewrite.csv, rewrite_noise.csv, rewrite.json
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, run_info
from .evaluate import GENERATED, OUT, Q, metric_names, multipletests, simulated_comments, simulated_table
from .prompts import SIM_DIR

BASE = GENERATED / "rewrite"
DIRECTIONS = {"neutral": SIM_DIR / "rewritten_neutral.csv", "clickbait": SIM_DIR / "rewritten_clickbait.csv"}
EFFECT = RESULTS_DIR / "clickbait_effect"
ALPHA, POWER = 0.05, 0.80


def replicate_table(kind: str) -> pd.DataFrame:
    """Thread metrics of every replicate of one kind (original, neutral, clickbait), with a replicate column."""
    parts = []
    for d in sorted(BASE.glob(f"{kind}_r*")):
        if (d / "sentiment_scores.csv").exists() and (d / "incivility_scores.csv").exists():
            parts.append(simulated_table(simulated_comments(d), d).assign(replicate=d.name.rsplit("_r", 1)[1]))
    if not parts:
        raise FileNotFoundError(f"no labelled {kind}_r* runs in {BASE}")
    return pd.concat(parts, ignore_index=True)


def expected_directions(matched: bool = True) -> dict:
    """metric -> sign of the significant real clickbait difference: topic-matched pairs (matched_tests.csv,
    mean_difference) or all articles (tests.csv, Cliff's delta)."""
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
    """metric -> |mean_clickbait - mean_other| over all real articles (tests.csv): the equivalence margins."""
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
    """Paired standard error, 90% interval, 80%-power minimum detectable mean change and TOST against +-margin."""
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
        p_low = 1 - student_t.cdf((mean + margin) / se, df)    # H0: change <= -margin
        p_high = student_t.cdf((mean - margin) / se, df)       # H0: change >= +margin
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
        out.loc[g.index, "p_bh"] = multipletests(g["p"], alpha=Q, method="fdr_bh")[1]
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
    """Title sheets: every clickbait article of the simulated set (neutral direction) and, for the clickbait
    direction, as many other articles with the same category counts (seed 42). Refuses to overwrite filled titles."""
    from ..processing.snapshot import PROCESSED_DIR
    chosen = pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)
    titles = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title"])
    titles = titles.assign(article_id=titles["article_id"].astype(str)).rename(columns={"title": "original_title"})
    cb = chosen[chosen["clickbait"] == 1]
    other = chosen[chosen["clickbait"] == 0]
    counts = cb["category"].value_counts()
    picked = [g.sample(min(len(g), int(counts.get(cat, 0))), random_state=42) for cat, g in other.groupby("category")]
    short = len(cb) - sum(len(x) for x in picked)
    if short > 0:                       # categories without enough other articles: fill from the rest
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
