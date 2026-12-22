from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..processing.snapshot import PROJECT_ROOT
from .common import CSV_ENCODING, corpus_path, f1_metric, load_dev, paired_bootstrap
from .incivility_models import (DATA, RESULT, TASK, data_hashes, digest, group_masks, labels, metric_rows,
                                public_training)

KAGGLE = RESULT / "kaggle"
BUNDLE = PROJECT_ROOT / "data" / "kaggle" / TASK
PHOBERT = "phobert_victsd_comment"
PHOBERT_SEEDS = (42, 43, 44)
QWEN_MODES = ("zero", "few", "cot")
GPU_CONFIGS = {
    "phobert": (PHOBERT,),
    "qwen": tuple(f"qwen_{mode}_parent" for mode in QWEN_MODES),
}


def read_predictions(path: Path, frame: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.read_csv(path, dtype={"id": str})
    if list(predictions.columns) != ["id", "pred", "score"]:
        raise ValueError(f"{path.name}: expected id, pred, score columns")
    if predictions["id"].duplicated().any() or set(predictions["id"]) != set(frame["id"]):
        raise ValueError(f"{path.name}: predictions must cover every input ID exactly once")
    if not predictions["pred"].isin([0, 1]).all() or not predictions["score"].between(0, 1).all():
        raise ValueError(f"{path.name}: predictions must be 0 or 1 and scores must be in [0, 1]")
    return predictions.set_index("id").loc[frame["id"]].reset_index()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def kaggle_bundle() -> Path:
    hashes = data_hashes()
    train, duplicates = public_training(load_dev(TASK))
    BUNDLE.mkdir(parents=True, exist_ok=True)
    train_path = BUNDLE / "incivility_train.csv"
    train.to_csv(train_path, index=False, encoding=CSV_ENCODING)
    for name in ("dev", "corpus"):
        shutil.copyfile(corpus_path(TASK) if name == "corpus" else DATA / f"{name}.csv", BUNDLE / f"incivility_{name}.csv")
    if data_hashes() != hashes:
        raise ValueError("task data changed while building the GPU bundle")
    write_json(BUNDLE / "incivility_manifest.json", {
        **hashes, "bundle_train_sha256": digest(train_path), "train_rows_excluded": duplicates,
    })
    return BUNDLE


def gpu_run(family: str, phase: str) -> dict:
    path = KAGGLE / f"{family}_{phase}.json"
    run = read_json(path)
    if run["phase"] != phase or any(run["data"].get(key) != value for key, value in data_hashes().items()):
        raise ValueError(f"{path.name} was produced for different data or a different phase")
    return run


def read_gpu_predictions(run: dict, name: str, frame: pd.DataFrame) -> pd.DataFrame:
    path = KAGGLE / name
    if run["output_sha256"].get(name) != digest(path):
        raise ValueError(f"{name} does not match the corresponding notebook run")
    return read_predictions(path, frame)


def collect() -> pd.DataFrame:
    dev = load_dev(TASK)
    local = read_json(RESULT / "metrics.json")
    if any(local.get(key) != value for key, value in data_hashes().items()):
        raise ValueError("CPU ladder results do not match the current data")
    rows = local["results"]
    for family, configs in GPU_CONFIGS.items():
        run = gpu_run(family, "dev")
        if set(run["configs"]) != set(configs):
            raise ValueError(f"{family}_dev.json is missing a model configuration")
        for config in configs:
            predictions = read_gpu_predictions(run, f"dev_scores_{config}.csv", dev)
            rows.extend(metric_rows(dev, predictions, {
                "config": config, "level": "deep" if family == "phobert" else "llm",
                "input": "comment" if family == "phobert" else "parent",
                "train": "victsd" if family == "phobert" else "prompt", "threshold": "0.5",
                "seconds": run["configs"][config]["seconds"],
            }))

    seeds = []
    phobert_run = gpu_run("phobert", "dev")
    for seed in PHOBERT_SEEDS:
        predictions = read_gpu_predictions(phobert_run, f"dev_scores_{PHOBERT}_seed_{seed}.csv", dev)
        seeds.extend(metric_rows(dev, predictions, {"config": PHOBERT, "seed": seed}))
    seed_table = pd.DataFrame(seeds)
    seed_table.to_csv(RESULT / "phobert_seed_metrics.csv", index=False, encoding=CSV_ENCODING)
    seed_table.groupby("group")[["f1", "pr_auc"]].agg(["mean", "std"]).to_csv(
        RESULT / "phobert_seed_summary.csv", encoding=CSV_ENCODING,
    )
    full = pd.DataFrame(rows)
    full.to_csv(RESULT / "ladder_full.csv", index=False, encoding=CSV_ENCODING)
    return full


def find_scores(config: str) -> Path:
    directories = (RESULT, KAGGLE, RESULT / "server")
    for directory in directories:
        path = directory / f"dev_scores_{config}.csv"
        if path.exists():
            return path
    raise FileNotFoundError(f"dev_scores_{config}.csv not found in {[str(d) for d in directories]}")


def compare(config_a: str, config_b: str) -> pd.DataFrame:
    dev = load_dev(TASK)
    a = read_predictions(find_scores(config_a), dev)
    b = read_predictions(find_scores(config_b), dev)
    y = labels(dev)
    rows = []
    for group, mask in group_masks(dev).items():
        if len(np.unique(y[mask])) < 2:
            continue
        d_f1 = paired_bootstrap(y[mask], a["pred"].to_numpy()[mask], b["pred"].to_numpy()[mask], f1_metric)
        d_ap = paired_bootstrap(y[mask], a["score"].to_numpy()[mask], b["score"].to_numpy()[mask],
                                average_precision_score)
        rows.append({"group": group, "n": int(mask.sum()), "delta_f1": d_f1["delta"], "f1_ci95": d_f1["ci95"],
                     "delta_pr_auc": d_ap["delta"], "pr_auc_ci95": d_ap["ci95"]})
    return pd.DataFrame(rows)
