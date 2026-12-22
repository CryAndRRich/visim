from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, run_info
from . import frechet as fr, thread_table
from .condition_tests import condition_tests, distribution_tests, spearman_diff, spearman_table
from .discriminator import discriminator, gpu_discriminator
from .frechet import parse_extra
from .prompts import GENERATED
from .rounds import rejected_by_condition
from .thread_table import BASELINES, metric_names, metric_table

OUT = RESULTS_DIR / "simulation_eval"


def generation_record(run_dir: Path) -> dict:
    with open(Path(run_dir) / "threads.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    out = {"by_condition": rejected_by_condition(records)}
    path = Path(run_dir) / "run.json"
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        problems = info.get("problems_this_run", {})
        out["run_total"] = {"model": info.get("model"), "temperature": info.get("temperature"),
                            "retries": info.get("retries"), "failed": info.get("failed"),
                            "repeats_rejected": problems.get("repeats an earlier comment"),
                            "non_vietnamese_rejected": problems.get("non-Vietnamese characters"),
                            "invalid_json": problems.get("invalid json")}
    return out


def frechet_outputs(run_dir: Path, extra: list[tuple[Path, str]]) -> dict[str, pd.DataFrame]:
    if fr.available(run_dir, extra):
        vectors = [fr.REAL_VECTORS, *[Path(p) / fr.VECTORS for p in [run_dir, *[e[0] for e in extra]]]]
        tables = [run_dir / "frechet.csv", run_dir / "frechet_diff.csv"]
        newest = max(v.stat().st_mtime for v in vectors)
        if not all(t.exists() and t.stat().st_mtime >= newest for t in tables):
            fr.run(run_dir, extra, thread_table.INCLUDE_FAILED)
    return {name: pd.read_csv(run_dir / name, encoding=CSV_ENCODING)
            for name in ("frechet.csv", "frechet_diff.csv") if (run_dir / name).exists()}


def run(run_dir: Path, extra: list[tuple[Path, str]] = ()) -> dict:
    table = metric_table(run_dir, extra)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {"thread_metrics.csv": table, "distribution.csv": distribution_tests(table),
               "conditions.csv": condition_tests(table), "spearman.csv": spearman_table(table),
               "spearman_diff.csv": spearman_diff(table)}
    outputs["discriminator.csv"], outputs["discriminator_features.csv"] = discriminator(run_dir)
    phobert = run_dir / "phobert_discriminator.csv"
    if phobert.exists():
        outputs["discriminator.csv"] = pd.concat([outputs["discriminator.csv"], gpu_discriminator(phobert)],
                                                 ignore_index=True)
    outputs.update(frechet_outputs(run_dir, extra))
    for name, df in outputs.items():
        df.round(4).to_csv(OUT / name, index=False, encoding=CSV_ENCODING)
    means = table.groupby("source")[metric_names(table)].mean().round(4)
    summary = {**run_info(), "run": run_dir.name, "extra": [f"{p}:{s}" for p, s in extra],
               "include_failed": thread_table.INCLUDE_FAILED, "baselines": list(BASELINES),
               "articles": int(table["article_id"].nunique()), "sources": sorted(table["source"].unique()),
               "mean_by_source": means.to_dict("index"),
               "discriminator_auc": outputs["discriminator.csv"].round(3).to_dict("records"),
               "spearman_better_than_baseline": outputs["spearman_diff.csv"].query("source_better")[
                   ["metric", "source", "baseline", "difference"]].round(3).to_dict("records")
               if len(outputs["spearman_diff.csv"]) else [],
               "generation": {p.name if not s else f"{p.name}:{s}": generation_record(p)
                              for p, s in [(run_dir, ""), *extra]}}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluate simulated threads against the real ones")
    p.add_argument("--run", default=str(GENERATED / "main"))
    p.add_argument("--extra", nargs="*", default=[], help="DIR[:SUFFIX] of further runs, e.g. "
                                                          "data/simulation/generated/scale:14b")
    p.add_argument("--include-failed", action="store_true", help="keep the threads the generator gave up on")
    a = p.parse_args(argv)
    thread_table.INCLUDE_FAILED = a.include_failed
    summary = run(Path(a.run), parse_extra(a.extra))
    print(pd.DataFrame(summary["mean_by_source"]).T.to_string())
    print(pd.DataFrame(summary["discriminator_auc"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
