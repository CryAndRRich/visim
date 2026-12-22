from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from joblib import Parallel, delayed
import pandas as pd
import sklearn

from .common import CSV_ENCODING, dev_to_corpus_ids, load_corpus, load_dev, run_info, write_results
from .incivility_collect import GPU_CONFIGS, collect, compare, gpu_run, kaggle_bundle, read_gpu_predictions, write_json
from .incivility_models import (DATA, RESULT, TASK, baseline_scores, data_hashes, evaluate_tfidf, fit_tfidf,
                                group_masks, labels, metric_rows, prediction_table, prevalence_threshold,
                                public_training, tfidf_scores)

SOURCES = ("victsd", "dev", "victsd_plus_dev")
INPUTS = ("comment", "parent")
THRESHOLDS = ("t05", "tf1")


def tfidf_name(source: str, input_name: str, threshold: str) -> str:
    return f"tfidf_lr_{source}_{input_name}_{threshold}"


def timed_tfidf(train: pd.DataFrame, dev: pd.DataFrame, source: str, input_name: str):
    start = time.perf_counter()
    result = evaluate_tfidf(train, dev, source, input_name == "parent")
    return result, round(time.perf_counter() - start, 3)


def local_ladder(jobs: int = 1) -> pd.DataFrame:
    hashes = data_hashes()
    dev = load_dev(TASK)
    train, duplicates = public_training(dev)
    rows, tables = [], {}

    def report(config: str, score, pred, **details):
        predictions = prediction_table(dev, score, pred)
        tables[f"dev_scores_{config}.csv"] = predictions
        rows.extend(metric_rows(dev, predictions, {"config": config, **details}))

    for name in ("majority", "keywords"):
        start = time.perf_counter()
        score = baseline_scores(name, train, dev)
        report(name, score, (score >= 0.5).astype(int), level="baseline", input="comment",
               train="victsd prior" if name == "majority" else "rules",
               threshold="0.5", seconds=round(time.perf_counter() - start, 3))

    settings = [(source, input_name) for source in SOURCES for input_name in INPUTS]
    evaluations = Parallel(n_jobs=min(jobs, len(settings)))(
        delayed(timed_tfidf)(train, dev, source, input_name) for source, input_name in settings
    )
    for (source, input_name), ((score, tuned_pred, parameters), elapsed) in zip(settings, evaluations):
        for threshold_name, pred in (("t05", (score >= 0.5).astype(int)), ("tf1", tuned_pred)):
            report(tfidf_name(source, input_name, threshold_name), score, pred, level="classical",
                   input=input_name, train=source, threshold="0.5" if threshold_name == "t05" else "training F1",
                   seconds=elapsed, folds=parameters)

    table = pd.DataFrame(rows)
    if data_hashes() != hashes:
        raise ValueError("task data changed during evaluation; rerun on the current CSV files")
    payload = {
        **run_info(), **hashes, "task": TASK,
        "dev_n": len(dev), "dev_positives": int(labels(dev).sum()), "train_n": len(train),
        "train_positives": int(labels(train).sum()), "train_rows_excluded": duplicates,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "architecture": platform.machine(), "cpu_jobs": min(jobs, len(settings)), "results": rows,
    }
    write_results(TASK, payload, {"ladder.csv": table, **tables})
    return table


def final_labels(config: str, from_file: str | None = None, prevalence: bool = False) -> dict:
    hashes = data_hashes()
    dev, corpus = load_dev(TASK), load_corpus(TASK)
    mapping = dev_to_corpus_ids(TASK)
    overrides = dict(zip(mapping["corpus_id"], mapping["label"].astype(int)))
    duplicate_groups = int((mapping.groupby("id").size() > 1).sum())
    train, _ = public_training(dev)
    settings = {
        tfidf_name(source, input_name, decision): (source, input_name == "parent", decision)
        for source in SOURCES for input_name in INPUTS for decision in THRESHOLDS
    }
    details = {}
    start = time.perf_counter()
    if from_file:
        k = pd.read_csv(from_file, dtype={"id": str}, encoding=CSV_ENCODING)
        if set(k["id"]) != set(corpus["id"]) or k["id"].duplicated().any():
            raise ValueError(f"{from_file}: ids do not match the comment corpus")
        k = k.set_index("id").loc[corpus["id"]]
        score = k["score"].to_numpy(float)
        threshold = float(json.loads(Path(from_file).with_suffix(".json").read_text())["threshold_f1"]) \
            if Path(from_file).with_suffix(".json").exists() else 0.5
        pred = k["pred"].astype(int).to_numpy() if "pred" in k else (score >= threshold).astype(int)
        details = {"source_file": str(from_file), "decision_threshold": threshold}
    elif config in ("majority", "keywords"):
        score = baseline_scores(config, train, corpus)
        pred = (score >= 0.5).astype(int)
    elif config in settings:
        source, with_parent, decision = settings[config]
        fitted = fit_tfidf(train, dev, source, with_parent)
        score = tfidf_scores(fitted, corpus, with_parent)
        details = fitted[2]
        threshold = 0.5 if decision == "t05" else details["threshold_f1"]
        pred = (score >= threshold).astype(int)
        details["decision_threshold"] = threshold
    else:
        family = next((f for f, configs in GPU_CONFIGS.items() if config in configs), None)
        if family is None:
            raise ValueError(f"unknown model configuration {config!r}")
        run = gpu_run(family, "corpus")
        if config not in run["configs"]:
            raise ValueError(f"Kaggle predictions for {config!r} are missing")
        predictions = read_gpu_predictions(run, f"corpus_scores_{config}.csv", corpus)
        score, pred = predictions["score"].to_numpy(), predictions["pred"].to_numpy()
        details = {"gpu": run["gpu"], "gpu_seconds": run["configs"][config]["seconds"]}

    in_dev = corpus["id"].map(overrides).notna().to_numpy()
    if prevalence:
        target = float(labels(dev)[group_masks(dev)["random"]].mean())
        threshold = prevalence_threshold(score[~in_dev], target)
        pred = (score >= threshold).astype(int)
        details.update({"decision_threshold": threshold, "threshold_rule": "prevalence of the random dev sample",
                        "target_share": round(target, 4)})
    output = prediction_table(corpus, score, pred).rename(columns={"pred": "label"})
    manual = output["id"].map(overrides)
    output["label"] = manual.fillna(output["label"]).astype(int)
    if data_hashes() != hashes:
        raise ValueError("task data changed during inference")
    path = DATA / "corpus_labels.csv"
    temp = path.with_suffix(".csv.tmp")
    output.to_csv(temp, index=False, encoding=CSV_ENCODING)
    temp.replace(path)
    random_dev = group_masks(dev)["random"]
    corpus_replies = corpus["parent_text"].str.strip().ne("").to_numpy()
    summary = {
        **hashes, "config": config, "n": len(output), "dev_rows_overridden": int(in_dev.sum()),
        "dev_duplicate_groups": duplicate_groups, "raw_predicted_positive_share": round(float(pred.mean()), 4),
        "non_dev_predicted_positive_share": round(float(pred[~in_dev].mean()), 4),
        "dev_positive_share": round(float(labels(dev).mean()), 4),
        "dev_random_positive_share": round(float(labels(dev)[random_dev].mean()), 4),
        "final_positive_share": round(float(output["label"].mean()), 4),
        "final_positive_count": int(output["label"].sum()),
        "final_positive_by_type": {
            name: {"n": int(mask.sum()), "positives": int(output["label"][mask].sum())}
            for name, mask in (("root", ~corpus_replies), ("reply", corpus_replies))
        },
        "details": details, "local_seconds": round(time.perf_counter() - start, 3),
    }
    RESULT.mkdir(parents=True, exist_ok=True)
    write_json(RESULT / "final.json", summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Incivility classifiers")
    commands = parser.add_subparsers(dest="action")
    ladder = commands.add_parser("ladder", help="evaluate the CPU ladder and all classical ablations")
    ladder.add_argument("--jobs", type=int, default=1, help="number of independent TF-IDF configurations to run in parallel")
    commands.add_parser("kaggle-bundle", help="prepare the incivility inputs for a private Kaggle dataset")
    commands.add_parser("collect", help="score the GPU outputs and join them to the CPU ladder")
    final = commands.add_parser("final", help="refit the selected model and write corpus_labels.csv")
    final.add_argument("--config", required=True, help="selected configuration from ladder_full.csv (a name for "
                                                        "the record when --from-file is given)")
    final.add_argument("--from-file", help="corpus scores (id, score[, pred]) from src.classifiers.finetune")
    final.add_argument("--prevalence-threshold", action="store_true",
                       help="threshold matching the positive share of the random dev sample")
    comparison = commands.add_parser("compare", help="paired bootstrap of two configurations on dev (A minus B)")
    comparison.add_argument("config_a")
    comparison.add_argument("config_b")
    args = parser.parse_args(argv)
    if args.action is None:
        parser.print_help()
        return 2

    columns = ["config", "group", "n", "f1", "f1_ci95", "pr_auc", "pr_auc_ci95", "seconds"]
    if args.action == "ladder":
        if args.jobs < 1:
            parser.error("--jobs must be a positive integer")
        print(local_ladder(args.jobs).to_string(
            columns=columns, index=False, float_format="%.4f",
        ))
    elif args.action == "kaggle-bundle":
        print(kaggle_bundle())
    elif args.action == "collect":
        print(collect().to_string(columns=columns, index=False, float_format="%.4f"))
    elif args.action == "final":
        print(json.dumps(final_labels(args.config, args.from_file, args.prevalence_threshold), indent=2))
    elif args.action == "compare":
        print(compare(args.config_a, args.config_b).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
