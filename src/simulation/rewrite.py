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
and condition). The replicate spread (mean over articles of the standard deviation between replicates of the
original headline) tells how large a change has to be to stand out from sampling noise.

The expected direction comes from the clickbait-effect analysis (results/clickbait_effect/tests.csv, all articles):
for a metric with a significant clickbait difference, a neutral headline should move it against the sign of that
difference and a clickbait headline with it. Without a significant difference the test is two-sided and no
direction is expected; real readers then showed no headline effect, and a simulation that also shows none agrees
with them.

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
from scipy.stats import wilcoxon

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, run_info
from .evaluate import GENERATED, OUT, Q, metric_names, multipletests, simulated_comments, simulated_table
from .prompts import SIM_DIR

BASE = GENERATED / "rewrite"
DIRECTIONS = {"neutral": SIM_DIR / "rewritten_neutral.csv", "clickbait": SIM_DIR / "rewritten_clickbait.csv"}
SKIP = {"semantic_mean_cosine", "cos_body", "title_minus_body"}   # GPU metrics are not computed for these runs


def replicate_table(kind: str) -> pd.DataFrame:
    """Thread metrics of every replicate of one kind (original, neutral, clickbait), with a replicate column."""
    parts = []
    for d in sorted(BASE.glob(f"{kind}_r*")):
        if (d / "sentiment_scores.csv").exists() and (d / "incivility_scores.csv").exists():
            parts.append(simulated_table(simulated_comments(d), d).assign(replicate=d.name.rsplit("_r", 1)[1]))
    if not parts:
        raise FileNotFoundError(f"no labelled {kind}_r* runs in {BASE}")
    return pd.concat(parts, ignore_index=True)


def expected_directions() -> dict:
    path = RESULTS_DIR / "clickbait_effect" / "tests.csv"
    if not path.exists():
        return {}
    t = pd.read_csv(path)
    t = t[(t["scope"] == "all") & t["significant"].astype(bool)]
    return dict(zip(t["metric"], np.sign(t["cliffs_delta"])))


def run() -> dict:
    original = replicate_table("original")
    metrics = [m for m in metric_names(original) if m not in SKIP]
    expected = expected_directions()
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
            for m in metrics:
                d = pd.DataFrame({"original": o_mean[m], "rewritten": n_mean[m]}).dropna()
                diff = d["rewritten"] - d["original"]
                p = float(wilcoxon(d["rewritten"], d["original"]).pvalue) if (diff != 0).any() else 1.0
                sign = expected.get(m, 0.0)
                exp = (-sign if direction == "neutral" else sign) if sign else np.nan
                rows.append({"direction": direction, "condition": cond, "metric": m, "articles": len(d),
                             "replicates": int(n["replicate"].nunique()), "mean_original": d["original"].mean(),
                             "mean_rewritten": d["rewritten"].mean(), "mean_change": diff.mean(),
                             "median_change": diff.median(), "share_up": float((diff > 0).mean()),
                             "share_down": float((diff < 0).mean()), "replicate_sd": spread.loc[cond, m],
                             "change_over_noise": abs(diff.mean()) / spread.loc[cond, m] if spread.loc[cond, m] else np.nan,
                             "p": p, "expected_direction": exp,
                             "moved_as_expected": bool(np.sign(diff.median()) == exp) if exp == exp else np.nan})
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
    summary = {**run_info(), "expected_from_clickbait_effect": expected, "title_checks": checks,
               "significant": out[out["significant"]][["direction", "condition", "metric", "mean_change", "p_bh"]]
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
