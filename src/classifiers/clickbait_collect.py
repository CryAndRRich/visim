from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..processing.snapshot import PROJECT_ROOT
from .clickbait_models import EXTRAS_DIR, IN_DOMAIN_DIR, RESULT_DIR, load_dev_y, load_viclickbait, scores_frame
from .common import CSV_ENCODING, binary_metrics, evaluate_binary, f1_metric, load_corpus, paired_bootstrap

KAGGLE_RESULTS = RESULT_DIR / "kaggle"
ENSEMBLE_DIR = RESULT_DIR / "ensemble"
SCORE_DIRS = [RESULT_DIR, KAGGLE_RESULTS, EXTRAS_DIR, IN_DOMAIN_DIR, ENSEMBLE_DIR, RESULT_DIR / "server"]
KAGGLE_DIR = PROJECT_ROOT / "data" / "kaggle" / "clickbait"


def kaggle_bundle() -> None:
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    vc = load_viclickbait()
    vc[["id", "title", "sapo", "source", "y"]].to_csv(KAGGLE_DIR / "viclickbait.csv", index=False)
    dev, y = load_dev_y()
    dev.assign(y=y)[["id", "title", "sapo", "y"]].to_csv(KAGGLE_DIR / "dev_headlines.csv", index=False)
    corpus = load_corpus("clickbait")
    corpus[["id", "title", "sapo"]].to_csv(KAGGLE_DIR / "corpus_headlines.csv", index=False)
    print(f"wrote {len(vc)} + {len(dev)} + {len(corpus)} rows to {KAGGLE_DIR}")


def kaggle_level(config: str) -> str:
    if "bert" in config:
        return "deep_learning"
    if config.startswith("qwen"):
        return "llm"
    return "other"


def read_dev_scores(path: Path, y_by_id: dict) -> pd.DataFrame:
    k = pd.read_csv(path, dtype={"id": str}, encoding=CSV_ENCODING)
    if len(k) != len(y_by_id) or set(k["id"]) != set(y_by_id):
        raise ValueError(f"{path.name}: item ids do not match the dev set")
    k["y"] = k["id"].map(y_by_id)
    return k


def collect() -> pd.DataFrame:
    dev, y = load_dev_y()
    y_by_id = dict(zip(dev["id"], y))
    files = sorted(KAGGLE_RESULTS.glob("dev_scores_*.csv")) if KAGGLE_RESULTS.is_dir() else []
    seed_re = re.compile(r"^(?P<config>.+)_seed(?P<seed>\d+)$")
    rows, scores, seed_files = [], {}, {}
    for f in files:
        config = f.stem[len("dev_scores_"):]
        m = seed_re.match(config)
        if m:
            seed_files.setdefault(m["config"], []).append(f)
            continue
        k = read_dev_scores(f, y_by_id)
        scores[config] = k.set_index("id")
        rows.append({"level": kaggle_level(config), "model": config, "train": "see notebook", "input": "title",
                     **evaluate_binary(k["y"], k["score"], k["pred"]),
                     "note": "threshold tuned on held-out ViClickbait" if config.endswith("_tuned") else ""})

    for config, fs in seed_files.items():
        ms = [binary_metrics(k["y"], k["score"], k["pred"]) for k in (read_dev_scores(f, y_by_id) for f in fs)]
        st = {"seeds": len(ms)}
        for key in ("f1", "pr_auc"):
            v = [m[key] for m in ms]
            st[f"{key}_seed_mean"] = round(float(np.mean(v)), 3)
            st[f"{key}_seed_std"] = round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 3)
        for r in rows:
            if r["model"] == config:
                r.update(st)

    bases = {"tfidf_lr": RESULT_DIR / "dev_scores_tfidf_lr_viclickbait_title.csv",
             "hand_tfidf_lr_dev_oof": IN_DOMAIN_DIR / "dev_scores_hand_tfidf_lr_dev_oof.csv"}
    ens_files = {}
    for base, path in bases.items():
        if not path.exists():
            continue
        t = read_dev_scores(path, y_by_id).set_index("id").loc[dev["id"]]
        for config, k in scores.items():
            if "bert" not in config or config.endswith("_tuned"):
                continue
            mean = (t["score"].to_numpy() + k.loc[dev["id"], "score"].to_numpy()) / 2
            pred = (mean >= 0.5).astype(int)
            name = f"{base}+{config}"
            rows.append({"level": "ensemble", "model": name, "train": "see parts", "input": "title",
                         **evaluate_binary(y, mean, pred),
                         "note": f"{path.name} + dev_scores_{config}.csv; probability mean, pred at 0.5"})
            ens_files[f"dev_scores_{name}.csv"] = scores_frame(dev["id"], pred, mean)
    if ens_files:
        ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
        for fname, df in ens_files.items():
            df.to_csv(ENSEMBLE_DIR / fname, index=False, encoding=CSV_ENCODING)

    parts = []
    for p in (RESULT_DIR / "ladder.csv", EXTRAS_DIR / "extras.csv", IN_DOMAIN_DIR / "in_domain.csv"):
        if p.exists():
            parts.append(pd.read_csv(p, encoding=CSV_ENCODING))
        else:
            print(f"note: {p.relative_to(PROJECT_ROOT)} not found; run the matching subcommand to include it")
    if rows:
        parts.append(pd.DataFrame(rows))
    full = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["level", "model", "train", "input", "f1", "f1_ci95", "pr_auc", "pr_auc_ci95", "predicted_positive_share"])
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    full.to_csv(RESULT_DIR / "ladder_full.csv", index=False, encoding=CSV_ENCODING)
    return full


def find_scores(config: str) -> Path:
    if Path(config).is_file():
        return Path(config)
    name = config if config.startswith("dev_scores_") else f"dev_scores_{config}"
    name = name if name.endswith(".csv") else f"{name}.csv"
    hits = [d / name for d in SCORE_DIRS if (d / name).exists()]
    if not hits:
        raise FileNotFoundError(f"{name} not found in {[str(d.relative_to(PROJECT_ROOT)) for d in SCORE_DIRS]}")
    if len(hits) > 1:
        raise ValueError(f"{name} found in several folders; pass a path: {[str(h.relative_to(PROJECT_ROOT)) for h in hits]}")
    return hits[0]


def compare(a: str, b: str) -> dict:
    dev, y = load_dev_y()
    y_by_id = dict(zip(dev["id"], y))
    pa, pb = find_scores(a), find_scores(b)
    ka, kb = (read_dev_scores(p, y_by_id).set_index("id").loc[dev["id"]] for p in (pa, pb))
    return {"a": str(pa.relative_to(PROJECT_ROOT)) if pa.is_absolute() else str(pa),
            "b": str(pb.relative_to(PROJECT_ROOT)) if pb.is_absolute() else str(pb), "n": int(len(y)),
            "f1_a": round(f1_metric(y, ka["pred"]), 3), "f1_b": round(f1_metric(y, kb["pred"]), 3),
            "pr_auc_a": round(float(average_precision_score(y, ka["score"])), 3),
            "pr_auc_b": round(float(average_precision_score(y, kb["score"])), 3),
            "delta_f1": paired_bootstrap(y, ka["pred"].to_numpy(), kb["pred"].to_numpy(), f1_metric),
            "delta_pr_auc": paired_bootstrap(y, ka["score"].to_numpy(), kb["score"].to_numpy(), average_precision_score)}
