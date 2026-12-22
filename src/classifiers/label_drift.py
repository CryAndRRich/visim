from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, fisher_exact
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .annotate import read_test
from .common import CONTENT, CSV_ENCODING, LABEL_VALUES, RESULTS_DIR, SEED, load_dev, run_info
from .group_metrics import CLASSES, TASKS, dev_meta, stratum


def share_row(labels: pd.Series, task: str) -> dict:
    if task == "sentiment":
        return {"n": int(len(labels)), **{c: round(float((labels == c).mean()), 4) for c in CLASSES}}
    y = labels.astype(int)
    return {"n": int(len(y)), "positives": int(y.sum()), "positive_share": round(float(y.mean()), 4)}


def fisher(a: pd.Series, b: pd.Series, positive: str) -> dict:
    t = [[int((a == positive).sum()), int((a != positive).sum())], [int((b == positive).sum()), int((b != positive).sum())]]
    odds, p = fisher_exact(t)
    return {"table": t, "odds_ratio": round(float(odds), 3), "p_value": round(float(p), 4)}


def drift() -> dict:
    out = {**run_info(), "tasks": {}}
    for task in TASKS:
        meta = dev_meta(task)
        test = read_test(task)
        res = {"dev_by_stratum": {s: share_row(g["label"], task) for s, g in meta.groupby("stratum")},
               "dev_by_period": {p: share_row(g["label"], task) for p, g in meta.groupby("period")},
               "dev_random_by_period": {p: share_row(g["label"], task) for p, g in meta[meta["random"]].groupby("period")},
               "test": share_row(test["label"], task)}
        r1 = meta.loc[meta["stratum"] == "random_p1", "label"]
        r2 = meta.loc[meta["stratum"] == "random_p2", "label"]
        positive = ["neg", "pos"] if task == "sentiment" else ["1"]
        tests = {}
        for pos in positive:
            if len(r2):
                tests[f"{pos}: random_p1 vs random_p2"] = fisher(r1, r2, pos)
            tests[f"{pos}: random_p1 vs test"] = fisher(r1, test["label"], pos)
            if len(r2):
                tests[f"{pos}: random_p2 vs test"] = fisher(r2, test["label"], pos)
        res["fisher_exact"] = tests
        out["tasks"][task] = res
    (RESULTS_DIR / "label_drift.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def drift_sheet(task: str, out_dir: Path, key_path: Path, n: int = 200) -> pd.DataFrame:
    out_dir, key_path = Path(out_dir), Path(key_path)
    if key_path.resolve().parent == out_dir.resolve() or out_dir.resolve() in key_path.resolve().parents:
        raise ValueError("keep the key file outside the sheet folder")
    sheet_path = out_dir / "sheet.csv"
    if sheet_path.exists():
        old = pd.read_csv(sheet_path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
        if (old["label"].str.strip() != "").any():
            raise FileExistsError(f"{sheet_path} already has labels")
    dev = load_dev(task)
    pool = dev[stratum(dev["id"]) == "random_p1"]
    picked = pool.sample(n=min(n, len(pool)), random_state=SEED).sample(frac=1, random_state=SEED + 1)
    picked = picked.assign(new_id=[f"R{i:03d}" for i in range(1, len(picked) + 1)])
    out_dir.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    sheet = picked[["new_id", *CONTENT[task]]].rename(columns={"new_id": "id"}).assign(label="")
    sheet.to_csv(sheet_path, index=False, encoding=CSV_ENCODING)
    picked[["new_id", "id", "label"]].rename(columns={"new_id": "id", "id": "dev_id", "label": "dev_label"}).to_csv(
        key_path, index=False, encoding=CSV_ENCODING)
    return sheet


def drift_score(task: str, sheet_path: Path, key_path: Path) -> dict:
    sheet = pd.read_csv(sheet_path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    sheet["label"] = sheet["label"].str.strip()
    bad = sheet.loc[~sheet["label"].isin(LABEL_VALUES[task]), "id"]
    if len(bad):
        raise ValueError(f"{len(bad)} rows without a valid label, e.g. ids {list(bad[:5])}")
    key = pd.read_csv(key_path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    m = key.merge(sheet[["id", "label"]], on="id", how="inner")
    if len(m) != len(key):
        raise ValueError(f"{len(key) - len(m)} key ids missing from the sheet")
    labels = LABEL_VALUES[task]
    res = {"task": task, "n": int(len(m)), **run_info(),
           "agreement": round(float((m["label"] == m["dev_label"]).mean()), 3),
           "cohen_kappa": round(float(cohen_kappa_score(m["dev_label"], m["label"], labels=labels)), 3),
           "labels": labels,
           "confusion_rows_dev_cols_new": confusion_matrix(m["dev_label"], m["label"], labels=labels).tolist(),
           "dev_share": share_row(m["dev_label"], task), "new_share": share_row(m["label"], task),
           "disagreeing_dev_ids": sorted(m.loc[m["label"] != m["dev_label"], "dev_id"])}
    if task != "sentiment":
        up = int(((m["dev_label"] == "0") & (m["label"] == "1")).sum())
        down = int(((m["dev_label"] == "1") & (m["label"] == "0")).sum())
        res["direction"] = {"dev0_new1": up, "dev1_new0": down,
                            "sign_test_p": round(float(binomtest(up, up + down, 0.5).pvalue), 4) if up + down else None}
    (RESULTS_DIR / task / "drift_relabel.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
    return res
