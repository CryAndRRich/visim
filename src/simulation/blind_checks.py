from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..classifiers.common import CSV_ENCODING, N_BOOT, RESULTS_DIR, SEED, run_info
from ..processing.snapshot import PROCESSED_DIR
from .prompts import GENERATED, SIM_DIR, chosen_articles
from .thread_table import simulated_texts

DEFAULT_RUNS = [str(GENERATED / "main")]
CLASSES = ["neg", "neu", "pos"]
TYPES = ["generic_praise", "moralizing", "article_summary", "question", "disagreement", "sarcasm",
         "personal_experience", "fabricated_detail", "other"]
TYPE_CONDITIONS = ["A", "B", "C", "D"]
TYPES_SHEET = SIM_DIR / "comment_types.csv"
TYPES_KEY = SIM_DIR / "comment_types_key.csv"
EVAL_DIR = RESULTS_DIR / "simulation_eval"
CHECK = SIM_DIR / "label_check.csv"
CHECK_KEY = SIM_DIR / "label_check_key.csv"


def refuse_labelled(path: Path, columns: list[str]) -> None:
    if Path(path).exists():
        old = pd.read_csv(path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
        if (old[[c for c in columns if c in old]] != "").any().any():
            raise FileExistsError(f"{path} already has labels; delete it by hand to draw a new sample")


def check_sample(n: int = 200, run: str = DEFAULT_RUNS[0], sheet_path: Path = CHECK,
                 key_path: Path = CHECK_KEY) -> pd.DataFrame:
    refuse_labelled(sheet_path, ["sentiment", "uncivil"])
    chosen = set(chosen_articles()["article_id"])
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "text", "within_48h"])
    c = c[c["article_id"].astype(str).isin(chosen) & c["within_48h"]]
    real = c.sample(n, random_state=42).assign(source="real", key=lambda d: d["comment_id"].astype(str))
    sim = simulated_texts(run)
    per = -(-n // sim["condition"].nunique())
    sim = (sim.groupby("condition").sample(per, random_state=42).head(n)
           .assign(source=lambda d: d["condition"], key=lambda d: d["article_id"] + "|" + d["condition"] + "|" + d["id"]))
    rows = pd.concat([real[["source", "key", "text"]], sim[["source", "key", "text"]]]).sample(frac=1, random_state=43)
    rows["id"] = [f"L{i:04d}" for i in range(1, len(rows) + 1)]
    Path(key_path).parent.mkdir(parents=True, exist_ok=True)
    Path(sheet_path).parent.mkdir(parents=True, exist_ok=True)
    rows[["id", "source", "key"]].to_csv(key_path, index=False, encoding=CSV_ENCODING)
    sheet = rows[["id", "text"]].assign(sentiment="", uncivil="")
    sheet.to_csv(sheet_path, index=False, encoding=CSV_ENCODING)
    return sheet


def boot_interval(values: dict[str, np.ndarray], stat, n: int = N_BOOT, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    size = len(next(iter(values.values())))
    draws = []
    for _ in range(n):
        i = rng.integers(0, size, size)
        draws.append(stat({k: v[i] for k, v in values.items()}))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def check_score(run: str = DEFAULT_RUNS[0], sheet_path: Path = CHECK, key_path: Path = CHECK_KEY,
                out_path: Path | None = None) -> dict:
    from sklearn.metrics import f1_score
    sheet = pd.read_csv(sheet_path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    key = pd.read_csv(key_path, dtype=str, encoding=CSV_ENCODING)
    d = sheet.merge(key, on="id")
    d["sentiment"], d["uncivil"] = d["sentiment"].str.strip(), d["uncivil"].str.strip()
    bad = d[~d["sentiment"].isin(CLASSES) | ~d["uncivil"].isin(["0", "1"])]
    if len(bad):
        raise ValueError(f"{len(bad)} rows without valid labels, e.g. {list(bad['id'][:5])}")
    rs = pd.read_csv(GENERATED / "real_sentiment_scores.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    ru = pd.read_csv(GENERATED / "real_incivility_scores.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    keys = ["article_id", "condition", "id"]
    ss = pd.read_csv(Path(run) / "sentiment_scores.csv", dtype={k: str for k in keys}, encoding=CSV_ENCODING)
    su = pd.read_csv(Path(run) / "incivility_scores.csv", dtype={k: str for k in keys}, encoding=CSV_ENCODING)
    model_s = {**dict(zip(rs["id"], rs["label"])),
               **dict(zip(ss["article_id"] + "|" + ss["condition"] + "|" + ss["id"], ss["label"]))}
    model_u = {**dict(zip(ru["id"], ru["label"].astype(str))),
               **dict(zip(su["article_id"] + "|" + su["condition"] + "|" + su["id"], su["label"].astype(str)))}
    d["model_sentiment"], d["model_uncivil"] = d["key"].map(model_s), d["key"].map(model_u)
    stats = {
        "sentiment_macro_f1": lambda v: f1_score(v["s"], v["ms"], labels=CLASSES, average="macro", zero_division=0),
        "sentiment_agreement": lambda v: float(np.mean(v["s"] == v["ms"])),
        "p_neg_annotator": lambda v: float(np.mean(v["s"] == "neg")),
        "p_neg_model": lambda v: float(np.mean(v["ms"] == "neg")),
        "p_neg_model_minus_annotator": lambda v: float(np.mean(v["ms"] == "neg") - np.mean(v["s"] == "neg")),
        "uncivil_f1": lambda v: f1_score(v["u"], v["mu"], pos_label="1", zero_division=0),
        "p_uncivil_annotator": lambda v: float(np.mean(v["u"] == "1")),
        "p_uncivil_model": lambda v: float(np.mean(v["mu"] == "1")),
    }
    out = {**run_info(), "run": Path(run).name, "sheet": Path(sheet_path).name, "n": int(len(d)),
           "interval": "95% percentile bootstrap over comments", "by_source": {}}
    for name, g in [("real", d[d["source"] == "real"]), ("simulated", d[d["source"] != "real"]),
                    *[(c, g) for c, g in d[d["source"] != "real"].groupby("source")]]:
        v = {"s": g["sentiment"].to_numpy(), "ms": g["model_sentiment"].to_numpy(), "u": g["uncivil"].to_numpy(),
             "mu": g["model_uncivil"].to_numpy()}
        row = {"n": int(len(g))}
        for k, f in stats.items():
            row[k] = round(float(f(v)), 3)
            row[k + "_ci95"] = boot_interval(v, f)
        out["by_source"][name] = row
    real, sim = d[d["source"] == "real"], d[d["source"] != "real"]
    both = {"neg": np.concatenate([real["sentiment"] == "neg", sim["sentiment"] == "neg"]).astype(float),
            "sim": np.r_[np.zeros(len(real)), np.ones(len(sim))]}
    gap = lambda v: float(v["neg"][v["sim"] == 1].mean() - v["neg"][v["sim"] == 0].mean())
    out["p_neg_annotator_simulated_minus_real"] = {"difference": round(gap(both), 3),
                                                    "ci95": boot_interval(both, gap)}
    path = Path(out_path) if out_path else EVAL_DIR / "label_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def types_sample(n: int = 200, run: str = DEFAULT_RUNS[0], sheet_path: Path = TYPES_SHEET,
                 key_path: Path = TYPES_KEY, conditions: list[str] = TYPE_CONDITIONS, seed: int = 44) -> pd.DataFrame:
    refuse_labelled(sheet_path, ["type"])
    used = set()
    if CHECK_KEY.exists():
        used = set(pd.read_csv(CHECK_KEY, dtype=str, encoding=CSV_ENCODING)["key"])
    chosen = set(chosen_articles()["article_id"])
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "text", "within_48h"])
    c = c[c["article_id"].astype(str).isin(chosen) & c["within_48h"]].assign(key=lambda d: d["comment_id"].astype(str))
    real = c[~c["key"].isin(used)].sample(n, random_state=seed).assign(source="real")
    sim = simulated_texts(run, include_failed=False)
    sim = sim[sim["condition"].isin(conditions)].assign(
        key=lambda d: d["article_id"] + "|" + d["condition"] + "|" + d["id"])
    sim = sim[~sim["key"].isin(used)]
    per = n // len(conditions)
    sim = sim.groupby("condition").sample(per, random_state=seed).assign(source=lambda d: d["condition"])
    rows = pd.concat([real[["source", "key", "text"]], sim[["source", "key", "text"]]]).sample(frac=1,
                                                                                                random_state=seed + 1)
    rows["id"] = [f"T{i:04d}" for i in range(1, len(rows) + 1)]
    for path in (sheet_path, key_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows[["id", "source", "key"]].to_csv(key_path, index=False, encoding=CSV_ENCODING)
    sheet = rows[["id", "text"]].assign(type="")
    sheet.to_csv(sheet_path, index=False, encoding=CSV_ENCODING)
    return sheet


def types_score(sheet_path: Path = TYPES_SHEET, key_path: Path = TYPES_KEY) -> tuple[pd.DataFrame, dict]:
    sheet = pd.read_csv(sheet_path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    d = sheet.merge(pd.read_csv(key_path, dtype=str, encoding=CSV_ENCODING), on="id")
    d["type"] = d["type"].str.strip()
    bad = d[~d["type"].isin(TYPES)]
    if len(bad):
        raise ValueError(f"{len(bad)} rows without a valid type, e.g. {list(bad['id'][:5])}")
    groups = [("real", d[d["source"] == "real"]), ("simulated", d[d["source"] != "real"]),
              *[(c, g) for c, g in d[d["source"] != "real"].groupby("source")]]
    rows = []
    for name, g in groups:
        for t in TYPES:
            v = {"x": (g["type"] == t).to_numpy(float)}
            share = lambda v: float(v["x"].mean())
            rows.append({"source": name, "type": t, "n": len(g), "count": int(v["x"].sum()),
                         "share": round(share(v), 3), "ci95": boot_interval(v, share)})
    real, sim = d[d["source"] == "real"], d[d["source"] != "real"]
    for t in TYPES:
        v = {"x": np.r_[(real["type"] == t).to_numpy(float), (sim["type"] == t).to_numpy(float)],
             "sim": np.r_[np.zeros(len(real)), np.ones(len(sim))]}
        gap = lambda v: float(v["x"][v["sim"] == 1].mean() - v["x"][v["sim"] == 0].mean())
        ci = boot_interval(v, gap)
        rows.append({"source": "simulated_minus_real", "type": t, "n": len(d), "count": np.nan,
                     "share": round(gap(v), 3), "ci95": ci})
    table = pd.DataFrame(rows)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(EVAL_DIR / "comment_types.csv", index=False, encoding=CSV_ENCODING)
    wide = table.pivot(index="type", columns="source", values="share").reindex(TYPES)
    summary = {**run_info(), "sheet": Path(sheet_path).name, "n": int(len(d)), "types": TYPES,
               "interval": "95% percentile bootstrap over comments", "share_by_source": wide.to_dict(),
               "differs_from_real": table[(table["source"] == "simulated_minus_real")
                                          & table["ci95"].map(lambda c: c[0] > 0 or c[1] < 0)][
                   ["type", "share", "ci95"]].to_dict("records")}
    (EVAL_DIR / "comment_types.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                                 encoding="utf-8")
    return table, summary
