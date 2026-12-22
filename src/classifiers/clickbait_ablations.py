from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .clickbait_models import (C_GRID, KINDS, MODELS, default_threshold, dev_folds, fit_in_domain, grid_fit,
                               handcrafted, load_dev_y, load_viclickbait, make_pipe, oof_plus_dev, score_and_pred,
                               scores_frame, text_of, tune_in_domain)
from .common import SEED, evaluate_binary, f1_threshold, hardware, run_info, write_results


def segment(texts: pd.Series) -> pd.Series:
    from pyvi import ViTokenizer
    return texts.map(ViTokenizer.tokenize)


def oof_train_scores(pipe: Pipeline, x, y) -> np.ndarray:
    method = "predict_proba" if hasattr(pipe, "predict_proba") else "decision_function"
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    s = cross_val_predict(pipe, x, y, cv=cv, method=method, n_jobs=1)
    return s[:, 1] if s.ndim == 2 else s


def prior_shift(p: np.ndarray, src: float, tgt: float) -> np.ndarray:
    a = (tgt / src) * p
    b = ((1 - tgt) / (1 - src)) * (1 - p)
    return a / (a + b)


def extras(family: str = "tfidf_lr") -> dict:
    vc = load_viclickbait()
    dev, y = load_dev_y()
    yv = vc["y"].to_numpy()
    xv, xd = text_of(vc, False), text_of(dev, False)
    rate = float(yv.mean())
    vne_rate = float(vc.loc[vc["source"] == "VnExpress", "y"].mean())
    grid = MODELS[family][1]
    rows, per_config = [], {}

    def add(level, group, config, variant, score, pred, seconds, extra=None):
        extra = dict(extra or {})
        r = {"level": level, "group": group, "model": config, "variant": variant,
             "train": extra.pop("train", "viclickbait"), "input": "title"}
        r.update(evaluate_binary(y, score, pred))
        r["seconds"] = round(float(seconds), 1)
        r.update(extra)
        rows.append(r)
        per_config[f"dev_scores_{config}.csv"] = scores_frame(dev["id"], pred, score)
        print(f"  {config:28s} f1={r['f1']:.3f} pr_auc={r['pr_auc']:.3f} share={r['predicted_positive_share']:.3f}"
              f" ({r['seconds']}s)", flush=True)

    t0 = time.time()
    s = np.random.default_rng(SEED).random(len(dev))
    add("baseline", "baseline", "random_stratified", f"pred = U(0,1) < {rate:.3f} (ViClickbait rate)",
        s, (s < rate).astype(int), time.time() - t0, {"train": "-"})

    t0 = time.time()
    hand = Pipeline([("feat", FunctionTransformer(handcrafted)), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    m, params, cv_f1 = grid_fit(hand, {"clf__C": [0.01, 0.1, 1, 10]}, xv, yv)
    add("baseline", "baseline", "handcrafted_lr", "9 handcrafted features + StandardScaler + LR",
        *score_and_pred(m, xd), time.time() - t0, {"params": params, "viclickbait_cv_f1": round(cv_f1, 3)})

    t0 = time.time()
    base, bparams, bcv = grid_fit(make_pipe(family), grid, xv, yv)
    fit_sec = time.time() - t0
    s0, p0 = score_and_pred(base, xd)
    thr0 = default_threshold(base)
    add("ablation", "threshold", f"{family}_thr_0.5", "threshold 0.5 (0 for SVM margin)", s0, p0,
        fit_sec, {"params": bparams, "viclickbait_cv_f1": round(bcv, 3), "threshold": thr0})
    t0 = time.time()
    thr = f1_threshold(yv, oof_train_scores(clone(base), xv, yv))
    add("ablation", "threshold", f"{family}_thr_cv", "F1-optimal threshold on out-of-fold ViClickbait scores",
        s0, (s0 >= thr).astype(int), fit_sec + time.time() - t0, {"params": bparams, "threshold": round(thr, 4)})
    if hasattr(base, "predict_proba"):
        sp = prior_shift(s0, rate, vne_rate)
        add("ablation", "threshold", f"{family}_thr_prior",
            f"prior shift {rate:.3f} -> {vne_rate:.3f} (VnExpress part of ViClickbait), threshold 0.5",
            sp, (sp >= 0.5).astype(int), fit_sec,
            {"params": bparams, "threshold": 0.5, "equivalent_raw_threshold": round(float(
                prior_shift(np.array([0.5]), vne_rate, rate)[0]), 4)})

    t0 = time.time()
    xv_seg, xd_seg = segment(xv), segment(xd)
    mseg, pseg, cvseg = grid_fit(make_pipe(family), grid, xv_seg, yv)
    add("ablation", "segmentation", f"{family}_seg", "pyvi word segmentation", *score_and_pred(mseg, xd_seg),
        time.time() - t0, {"params": pseg, "viclickbait_cv_f1": round(cvseg, 3)})

    if "class_weight" in MODELS[family][0].get_params():
        t0 = time.time()
        mbal, pbal, cvbal = grid_fit(make_pipe(family, balanced=True), grid, xv, yv)
        add("ablation", "class_weight", f"{family}_balanced", 'class_weight="balanced"', *score_and_pred(mbal, xd),
            time.time() - t0, {"params": pbal, "viclickbait_cv_f1": round(cvbal, 3)})

    for frac in (0.25, 0.5, 0.75, 1.0):
        t0 = time.time()
        score, pred, n_used = oof_plus_dev(family, bparams, xv, yv, xd, y, frac)
        add("ablation", "learning_curve", f"{family}_lc_{int(frac * 100):03d}",
            f"ViClickbait + {int(frac * 100)}% of dev training folds (oof)", score, pred, time.time() - t0,
            {"params": bparams, "train": f"viclickbait+{int(frac * 100)}%dev(oof)", "dev_train_items_per_fold": n_used})

    t0 = time.time()
    score, pred, fold_params = np.zeros(len(dev)), np.zeros(len(dev), dtype=int), []
    for tr, te in dev_folds(y):
        m, fp, _ = grid_fit(make_pipe(family), grid, xd.iloc[tr], y[tr])
        score[te], pred[te] = score_and_pred(m, xd.iloc[te])
        fold_params.append(fp)
    add("ablation", "training_data", f"{family}_devonly_oof", "dev only (oof, inner 5-fold CV for C)", score, pred,
        time.time() - t0, {"params": fold_params, "train": "dev(oof)"})

    table = pd.DataFrame(rows)
    payload = {
        **run_info(), "task": "clickbait", "eval_set": "data/tasks/clickbait/dev.csv", "family": family,
        "hardware": hardware(), "dev_n": int(len(y)), "dev_positive_share": round(float(y.mean()), 3),
        "viclickbait_positive_share": round(rate, 3), "viclickbait_vnexpress_positive_share": round(vne_rate, 3),
        "notes": ["seconds: wall-clock for the configuration; threshold rows reuse the threshold-0.5 model and "
                  "include its fit time",
                  "the threshold-0.5 row is also the 0% point of the learning curve and the no-segmentation and "
                  "class_weight=None reference",
                  "threshold rows share one model: PR-AUC identical for 0.5 and cv; the prior shift is monotonic so "
                  "ranking (PR-AUC) is unchanged up to ties"],
        "results": table.to_dict(orient="records"),
    }
    write_results("clickbait/extras", payload, {"extras.csv": table, **per_config})
    return payload


def in_domain() -> dict:
    vc = load_viclickbait()
    dev, y = load_dev_y()
    xd, xv, yv = text_of(dev, False), text_of(vc, False), vc["y"].to_numpy()
    rows, per_config = [], {}
    for kind in KINDS:
        for train in ("dev", "viclickbait+dev"):
            t0 = time.time()
            xe, ye = (None, None) if train == "dev" else (xv, yv)
            score, pred, chosen = np.zeros(len(y)), np.zeros(len(y), dtype=int), []
            for tr, te in dev_folds(y):
                c = tune_in_domain(kind, xd.iloc[tr], y[tr], xe, ye)
                score[te] = fit_in_domain(kind, xd.iloc[tr], y[tr], xe, ye, c["C"]).predict_proba(xd.iloc[te])[:, 1]
                pred[te] = (score[te] >= c["threshold"]).astype(int)
                chosen.append(c)
            name = f"{kind}_{train.replace('viclickbait+', 'vc_plus_')}_oof"
            r = {"level": "classical", "group": "in_domain", "model": name, "train": f"{train}(oof)", "input": "title",
                 **evaluate_binary(y, score, pred), "seconds": round(time.time() - t0, 1),
                 "C_per_fold": [c["C"] for c in chosen], "threshold_per_fold": [round(c["threshold"], 3) for c in chosen]}
            rows.append(r)
            per_config[f"dev_scores_{name}.csv"] = scores_frame(dev["id"], pred, score)
            print(f"  {name:32s} f1={r['f1']:.3f} {r['f1_ci95']} pr_auc={r['pr_auc']:.3f} {r['pr_auc_ci95']} "
                  f"share={r['predicted_positive_share']:.3f} ({r['seconds']}s)", flush=True)
    table = pd.DataFrame(rows)
    payload = {**run_info(), "task": "clickbait", "hardware": hardware(), "C_grid": C_GRID,
               "protocol": "outer 5-fold over dev; inner 5-fold over the dev part of the training fold picks C "
                           "(PR-AUC) and the F1-optimal threshold", "results": table.to_dict(orient="records")}
    write_results("clickbait/in_domain", payload, {"in_domain.csv": table, **per_config})
    return payload
