from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .common import (RESULTS_DIR, SEED, cross_fold_threshold, f1_metric, f1_threshold, macro_f1, paired_bootstrap,
                     run_info)
from .group_metrics import (CLASSES, CLASSICAL_DEV, MODEL_NAMES, PROBS, TASKS, TRANSFORMER_DEV, binary_group,
                            calibration, calibration_multiclass, dev_meta, final_threshold, paired, read_scores,
                            sentiment_group)
from .heldout_errors import test_classical, test_extras
from .label_drift import drift, drift_score, drift_sheet

FOLDS = 5


def folds_of(y: np.ndarray) -> list:
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(y, y))


def dev_fair(task: str) -> dict:
    meta = dev_meta(task)
    ids = meta["id"]
    big, small = MODEL_NAMES[task]
    tr = read_scores(RESULTS_DIR / task / TRANSFORMER_DEV[task], ids)
    cl = read_scores(RESULTS_DIR / task / CLASSICAL_DEV[task], ids)
    groups = {"all": np.ones(len(meta), bool), "random": meta["random"].to_numpy(),
              **{s: (meta["stratum"] == s).to_numpy() for s in sorted(meta["stratum"].unique())}}
    if "is_reply" in meta:
        groups.update({"root": ~meta["is_reply"].astype(bool).to_numpy(), "reply": meta["is_reply"].astype(bool).to_numpy()})
    out = {"task": task, **run_info(), "n": int(len(meta)), "files": {big: TRANSFORMER_DEV[task], small: CLASSICAL_DEV[task]},
           "fold_split": "StratifiedKFold(5, shuffle=True, random_state=42) over the dev labels, as in every "
                         "out-of-fold score file"}
    if task == "sentiment":
        y = meta["label"].to_numpy()
        probs = {big: tr[PROBS].to_numpy(float), small: cl[PROBS].to_numpy(float)}
        probs["ensemble"] = (probs[big] + probs[small]) / 2
        preds = {k: np.array(CLASSES)[v.argmax(1)] for k, v in probs.items()}
        out["models"] = {k: {g: sentiment_group(y[m], preds[k][m]) for g, m in groups.items()} for k in preds}
        out["paired_macro_f1"] = {
            f"{a}-{b}": {g: paired_bootstrap(y[m], preds[a][m], preds[b][m], macro_f1) for g, m in
                         (("all", groups["all"]), ("random", groups["random"]))}
            for a, b in ((big, small), ("ensemble", big), ("ensemble", small))}
        out["calibration"] = {k: calibration_multiclass(pd.Series(y).map(CLASSES.index).to_numpy(), v)
                              for k, v in probs.items()}
        return out

    y = meta["label"].astype(int).to_numpy()
    folds = folds_of(y)
    scores = {big: tr["score"].to_numpy(float), small: cl["score"].to_numpy(float)}
    scores["ensemble"] = (scores[big] + scores[small]) / 2
    preds, models = {}, {}
    for name, s in scores.items():
        pred, thresholds = cross_fold_threshold(y, s, folds)
        preds[name] = pred
        same = f1_threshold(y, s)
        models[name] = {"threshold_rule": "F1-optimal on the other folds", "fold_thresholds": thresholds,
                        "f1_threshold_on_all_oof": round(same, 4),
                        "f1_with_threshold_on_all_oof": round(f1_metric(y, s >= same), 3),
                        "groups": {g: binary_group(y[m], s[m], pred[m]) for g, m in groups.items() if m.any()}}
    file_pred = cl["pred"].astype(float).astype(int).to_numpy()
    models[small]["nested_cv_threshold_from_file"] = {g: binary_group(y[m], scores[small][m], file_pred[m])
                                                      for g, m in (("all", groups["all"]), ("random", groups["random"]))}
    final_t = final_threshold(task)
    models[big]["at_final_threshold"] = {"threshold": round(final_t, 4), **{
        g: binary_group(y[m], scores[big][m], (scores[big][m] >= final_t).astype(int))
        for g, m in (("all", groups["all"]), ("random", groups["random"]))}}
    out["models"] = models
    out["paired"] = {f"{a}-{b}": {g: paired(y[m], preds[a][m], preds[b][m], scores[a][m], scores[b][m])
                                  for g, m in (("all", groups["all"]), ("random", groups["random"]),
                                               ("random_p1", groups["random_p1"]), ("random_p2", groups["random_p2"]))}
                     for a, b in ((big, small), ("ensemble", big), ("ensemble", small))}
    out["calibration_random"] = {k: calibration(y[groups["random"]], s[groups["random"]]) for k, s in scores.items()}
    return out


def summary_line(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Extra evaluation of the classifiers from saved scores")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("test-classical", "test-extras", "dev-fair"):
        s = sub.add_parser(name)
        s.add_argument("task", choices=TASKS)
    sub.add_parser("drift")
    s = sub.add_parser("drift-sheet")
    s.add_argument("task", choices=["clickbait", "incivility"])
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--key", required=True, type=Path)
    s.add_argument("--n", type=int, default=200)
    s = sub.add_parser("drift-score")
    s.add_argument("task", choices=["clickbait", "incivility"])
    s.add_argument("--sheet", required=True, type=Path)
    s.add_argument("--key", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        if a.command == "test-classical":
            r = test_classical(a.task)
            print(summary_line({k: r[k] for k in r if k in ("sources", "paired", "paired_macro_f1", "classical")}))
        elif a.command == "test-extras":
            test_extras(a.task)
            print(f"wrote {RESULTS_DIR / a.task / 'test_extras.json'}")
        elif a.command == "dev-fair":
            dev_fair_result = dev_fair(a.task)
            (RESULTS_DIR / a.task / "dev_fair.json").write_text(summary_line(dev_fair_result), encoding="utf-8")
            print(f"wrote {RESULTS_DIR / a.task / 'dev_fair.json'}")
        elif a.command == "drift":
            drift()
            print(f"wrote {RESULTS_DIR / 'label_drift.json'}")
        elif a.command == "drift-sheet":
            sheet = drift_sheet(a.task, a.out, a.key, a.n)
            print(f"wrote {a.out / 'sheet.csv'} ({len(sheet)} rows) and {a.key}")
        else:
            print(summary_line(drift_score(a.task, a.sheet, a.key)))
    except FileExistsError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
