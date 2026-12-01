"""Extra evaluation of the three classifiers, from score files already on disk (no GPU, no relabelling).

    python -m src.classifiers.report_extras test-classical <task>
        refits the best classical model on all of dev (clickbait: handcrafted + TF-IDF + LR; incivility: TF-IDF + LR
        trained on dev, F1 threshold from inner CV; sentiment: TF-IDF + LR on the comment text), scores test.csv and
        writes results/<task>/test_scores_classical.csv and test_classical.json: the final model, the classical
        model and their mean-probability ensemble on test, with paired bootstrap differences (final minus classical,
        ensemble minus final). The ensemble threshold is the F1-optimal threshold of the out-of-fold dev ensemble.
        Never touches corpus_labels.csv, test.json or test_scores.csv.
    python -m src.classifiers.report_extras test-extras <task>
        results/<task>/test_extras.json: confusion matrix; scores on top-level comments vs replies, per category
        and per period; calibration (mean probability vs true share, Brier score, ECE over 10 equal-width bins);
        F1 at the threshold whose predicted share equals the true test share, at the threshold matching the
        random dev share, and at the best threshold on test (an upper bound, not a usable estimate). Uses
        test_scores.csv (final labels) and, if present, test_scores_classical.csv.
    python -m src.classifiers.report_extras dev-fair <task>
        results/<task>/dev_fair.json: out-of-fold dev scores of the fine-tuned transformer, the best classical
        model and their mean-probability ensemble. Binary tasks: the threshold of each scored fold is the
        F1-optimal threshold on the out-of-fold scores of the other four folds (the transformer's reported F1
        used a threshold chosen on all out-of-fold scores, including the scored fold); scores on all of dev, on
        the random strata only, per stratum and per period; paired bootstrap differences with 95% intervals.
    python -m src.classifiers.report_extras drift
        results/label_drift.json: positive share (sentiment: class shares) of dev by stratum and period and of
        test, with Fisher exact tests of the random first-period sample against the random second-period sample
        and against test.
    python -m src.classifiers.report_extras drift-sheet <task> --out DIR --key FILE [--n 200]
        a blind relabelling sheet of N random first-period dev items: DIR/sheet.csv (new ids R001..., content
        columns, empty label; rows shuffled) and the annotation guide copied next to it; FILE (keep it outside
        DIR) maps the new ids to dev ids and dev labels.
    python -m src.classifiers.report_extras drift-score <task> --sheet FILE --key FILE
        compares the returned labels with the dev labels: agreement, Cohen's kappa, confusion, direction of the
        disagreements (sign test); writes results/<task>/drift_relabel.json.

dev strata (id prefix): digits = random sample of the first period; N = random sample of the second period;
H, E, R = first-period items chosen for likely positives; U = second-period items chosen for uncertain or high
model scores. The fold split is the one used by every out-of-fold score file (5-fold StratifiedKFold over the
dev labels, shuffle, seed 42), so the out-of-fold files can be split back into their folds.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from sklearn.metrics import average_precision_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from ..processing.snapshot import PROCESSED_DIR
from .annotate import metrics as test_metrics
from .annotate import read_test
from .common import (CONTENT, CSV_ENCODING, LABEL_VALUES, RESULTS_DIR, ROOT, SEED, binary_metrics,
                     cross_fold_threshold, dev_to_corpus_ids, evaluate_binary, f1_threshold, load_corpus, load_dev,
                     paired_bootstrap, round_scores, run_info)

TASKS = list(CONTENT)
CLASSES = LABEL_VALUES["sentiment"]
PROBS = [f"p_{c}" for c in CLASSES]
FOLDS = 5
ECE_BINS = 10
GUIDE = ROOT.parent / "docs" / "ANNOTATION_GUIDE.md"
TRANSFORMER_DEV = {"clickbait": "server/dev_scores_phobert_vc_dev.csv", "incivility": "server/dev_scores_phobert_dev.csv",
                   "sentiment": "server/dev_scores_visobert_ft.csv"}
CLASSICAL_DEV = {"clickbait": "in_domain/dev_scores_hand_tfidf_lr_dev_oof.csv",
                 "incivility": "dev_scores_tfidf_lr_dev_comment_tf1.csv",
                 "sentiment": "dev_scores_tfidf_lr_text_oof.csv"}
MODEL_NAMES = {"clickbait": ("phobert", "hand_tfidf_lr"), "incivility": ("phobert", "tfidf_lr"),
               "sentiment": ("visobert", "tfidf_lr")}


# --------------------------------------------------------------------------- item metadata

def stratum(ids: pd.Series) -> pd.Series:
    """digits -> random_p1, N -> random_p2, other prefixes -> stratum_<letter>."""
    prefix = ids.str.extract(r"^([A-Za-z]*)")[0]
    return prefix.map(lambda p: "random_p1" if p == "" else "random_p2" if p == "N" else f"stratum_{p}")


def corpus_meta(task: str, corpus_ids) -> pd.DataFrame:
    """period, category and (comment tasks) is_reply of corpus items, indexed by corpus id (string)."""
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "category", "period"])
    a["article_id"] = a["article_id"].astype(str)
    a = a.set_index("article_id")
    ids = pd.Index([str(i) for i in corpus_ids])
    if task == "clickbait":
        out = pd.DataFrame(index=ids)
        out["article_id"] = ids
    else:
        c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "is_reply"])
        c = c.assign(comment_id=c["comment_id"].astype(str), article_id=c["article_id"].astype(str)).set_index("comment_id")
        out = c.reindex(ids)[["article_id", "is_reply"]]
    out["period"] = out["article_id"].map(a["period"])
    out["category"] = out["article_id"].map(a["category"])
    return out


def dev_meta(task: str) -> pd.DataFrame:
    """dev rows in file order with stratum, period, category, is_reply. A dev item whose text occurs several times
    in the corpus takes the metadata of its earliest-period copy."""
    dev = load_dev(task)
    m = dev_to_corpus_ids(task, ["title"] if task == "clickbait" else None)
    meta = corpus_meta(task, m["corpus_id"])
    m = pd.concat([m.reset_index(drop=True), meta.reset_index(drop=True).drop(columns="article_id")], axis=1)
    m = m.sort_values(["id", "period"]).drop_duplicates("id").set_index("id")
    out = dev[["id", "label"]].copy()
    for col in [c for c in ("period", "category", "is_reply") if c in m]:
        out[col] = out["id"].map(m[col])
    out["stratum"] = stratum(out["id"])
    out["random"] = out["stratum"].isin(["random_p1", "random_p2"])
    return out.reset_index(drop=True)


def read_scores(path: Path, ids) -> pd.DataFrame:
    s = pd.read_csv(path, dtype={"id": str, "pred": str}, encoding=CSV_ENCODING)
    if s["id"].duplicated().any() or set(s["id"]) != set(ids):
        raise ValueError(f"{path}: ids do not match")
    return s.set_index("id").loc[list(ids)].reset_index()


# --------------------------------------------------------------------------- metrics

def folds_of(y: np.ndarray) -> list:
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(y, y))


def calibration(y, p, bins: int = ECE_BINS) -> dict:
    """Binary calibration: mean probability vs share of positives, Brier score, ECE (equal-width bins)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        mask = which == b
        if not mask.any():
            continue
        gap = abs(p[mask].mean() - y[mask].mean())
        ece += mask.mean() * gap
        table.append({"bin": [round(edges[b], 2), round(edges[b + 1], 2)], "n": int(mask.sum()),
                      "mean_p": round(float(p[mask].mean()), 4), "share": round(float(y[mask].mean()), 4)})
    return {"mean_p": round(float(p.mean()), 4), "true_share": round(float(y.mean()), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4), "ece": round(float(ece), 4), "bins": table}


def calibration_multiclass(y_idx, probs, bins: int = ECE_BINS) -> dict:
    """Multiclass Brier score (sum over classes), ECE of the top-class confidence, mean probability vs share."""
    y_idx, probs = np.asarray(y_idx).astype(int), np.asarray(probs, float)
    onehot = np.eye(probs.shape[1])[y_idx]
    conf, correct = probs.max(1), (probs.argmax(1) == y_idx).astype(int)
    top = calibration(correct, conf, bins)
    return {"brier": round(float(np.mean(((probs - onehot) ** 2).sum(1))), 4), "ece_top_class": top["ece"],
            "mean_confidence": top["mean_p"], "accuracy": top["true_share"],
            "per_class": {c: {"mean_p": round(float(probs[:, k].mean()), 4), "true_share": round(float((y_idx == k).mean()), 4)}
                          for k, c in enumerate(CLASSES)}}


def f1_at(y, p, threshold: float) -> dict:
    pred = (np.asarray(p, float) >= threshold).astype(int)
    m = binary_metrics(y, p, pred)
    return {"threshold": round(float(threshold), 4), "f1": round(m["f1"], 3), "precision": round(m["precision"], 3),
            "recall": round(m["recall"], 3), "predicted_positive_share": round(m["predicted_positive_share"], 3)}


def share_threshold(p, share: float) -> float:
    """Threshold at which the share of scores at or above it equals `share`."""
    return float(np.quantile(np.asarray(p, float), 1 - share))


def confusion(y, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(np.asarray(y).astype(int), np.asarray(pred).astype(int), labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def binary_group(y, score, pred) -> dict:
    y = np.asarray(y).astype(int)
    out = {"n": int(len(y)), "positives": int(y.sum()), "label_positive_share": round(float(y.mean()), 3)}
    if len(np.unique(y)) == 2:
        out.update(evaluate_binary(y, score, pred))
    else:
        out.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in binary_metrics(y, score, pred).items()})
    return out


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0))


def macro_f1_idx(y, pred) -> float:
    return float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))


def sentiment_group(y, pred, n_boot: int = 1000) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(SEED)
    boot = [macro_f1(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return {"n": int(len(y)), "macro_f1": round(macro_f1(y, pred), 3),
            "macro_f1_ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            **{f"f1_{c}": round(float(f), 3) for c, f in
               zip(CLASSES, f1_score(y, pred, labels=CLASSES, average=None, zero_division=0))},
            "label_share": {c: round(float((y == c).mean()), 3) for c in CLASSES},
            "pred_share": {c: round(float((pred == c).mean()), 3) for c in CLASSES}}


def f1_metric(t, p) -> float:
    return float(f1_score(t, p, zero_division=0))


def paired(y, a_pred, b_pred, a_score, b_score) -> dict:
    return {"f1": paired_bootstrap(y, a_pred, b_pred, f1_metric),
            "pr_auc": paired_bootstrap(y, a_score, b_score, average_precision_score)}


# --------------------------------------------------------------------------- final threshold

def final_threshold(task: str) -> float:
    final = json.loads((RESULTS_DIR / task / "final.json").read_text())
    if task == "incivility":
        return float(final["details"]["decision_threshold"])
    src = final.get("source_file")
    sidecar = (ROOT / src).with_suffix(".json") if src else None
    if sidecar and sidecar.exists():
        return float(json.loads(sidecar.read_text())["threshold_f1"])
    return float(final.get("threshold", 0.5))


def used_threshold(task: str, source: str) -> float:
    """Decision threshold of the final labels, or of the classical model (from test_classical.json)."""
    if source == "final":
        return final_threshold(task)
    return float(json.loads((RESULTS_DIR / task / "test_classical.json").read_text())["classical"]["threshold"])


def random_dev_share(task: str) -> float:
    meta = dev_meta(task)
    return float(meta.loc[meta["random"], "label"].astype(int).mean())


# --------------------------------------------------------------------------- dev: fair comparison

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


# --------------------------------------------------------------------------- test: classical model

def fit_classical(task: str, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit the best classical configuration on all of dev and score `test` (id + content columns)."""
    dev = load_dev(task)
    if task == "clickbait":
        from .clickbait import fit_in_domain, text_of, tune_in_domain
        yd = dev["label"].astype(int).to_numpy()
        c = tune_in_domain("hand_tfidf_lr", text_of(dev, False), yd, None, None)
        model = fit_in_domain("hand_tfidf_lr", text_of(dev, False), yd, None, None, c["C"])
        score = model.predict_proba(text_of(test, False))[:, 1]
        info = {"config": "hand_tfidf_lr trained on dev, title", "C": c["C"], "threshold": round(c["threshold"], 4),
                "threshold_rule": "F1-optimal on inner 5-fold out-of-fold dev scores"}
        return pd.DataFrame({"id": test["id"], "pred": (score >= c["threshold"]).astype(int),
                             "score": round_scores(score)}), info
    if task == "incivility":
        from .incivility import fit_tfidf, public_training, tfidf_scores
        train, _ = public_training(dev)
        fitted = fit_tfidf(train, dev, "dev", False)
        score = tfidf_scores(fitted, test, False)
        corpus = load_corpus(task)
        in_dev = corpus["id"].isin(set(dev_to_corpus_ids(task)["corpus_id"]))
        corpus_score = tfidf_scores(fitted, corpus[~in_dev], False)
        prev_t = share_threshold(corpus_score, random_dev_share(task))
        info = {"config": "tfidf_lr_dev_comment_tf1", **{k: (round(v, 4) if isinstance(v, float) else v)
                                                          for k, v in fitted[2].items()},
                "threshold": round(fitted[2]["threshold_f1"], 4),
                "threshold_rule": "F1-optimal on inner 5-fold out-of-fold dev scores",
                "prevalence_threshold": round(prev_t, 4),
                "prevalence_rule": "share of non-dev corpus comments at or above it = random dev positive share"}
        return pd.DataFrame({"id": test["id"], "pred": (score >= fitted[2]["threshold_f1"]).astype(int),
                             "score": round_scores(score), "pred_prevalence": (score >= prev_t).astype(int)}), info
    from .sentiment import tfidf_fit
    y = dev["label"].map(CLASSES.index).to_numpy()
    model, params = tfidf_fit(dev[["text", "parent_text"]], y, False)
    proba = model.predict_proba(test[["text", "parent_text"]])
    frame = pd.DataFrame({"id": test["id"], "pred": np.array(CLASSES)[proba.argmax(1)]})
    for k, col in enumerate(PROBS):
        frame[col] = round_scores(proba[:, k])
    return frame, {"config": "tfidf_lr_text", "params": {k: str(v) for k, v in params.items()}}


def final_test_scores(task: str, test: pd.DataFrame) -> pd.DataFrame:
    s = pd.read_csv(RESULTS_DIR / task / "test_scores.csv", dtype={"id": str, "pred": str, "label": str},
                    encoding=CSV_ENCODING)
    s = s[s["source"] == "final"].drop(columns=["source"])
    return s.set_index("id").loc[test["id"]].reset_index()


def test_classical(task: str) -> dict:
    test = read_test(task)
    cl, info = fit_classical(task, test)
    out_dir = RESULTS_DIR / task
    cl.merge(test[["id", "label"]], on="id").to_csv(out_dir / "test_scores_classical.csv", index=False,
                                                     encoding=CSV_ENCODING)
    fin = final_test_scores(task, test)
    y = test["label"].to_numpy()
    meta = dev_meta(task)
    big, small = MODEL_NAMES[task]
    dev_tr = read_scores(RESULTS_DIR / task / TRANSFORMER_DEV[task], meta["id"])
    dev_cl = read_scores(RESULTS_DIR / task / CLASSICAL_DEV[task], meta["id"])
    result = {"task": task, "n": int(len(test)), **run_info(), "classical": info, "sources": {}}
    if task == "sentiment":
        ens_p = (fin[PROBS].to_numpy(float) + cl[PROBS].to_numpy(float)) / 2
        ens = pd.DataFrame({"id": test["id"], "pred": np.array(CLASSES)[ens_p.argmax(1)]})
        for k, col in enumerate(PROBS):
            ens[col] = ens_p[:, k]
        frames = {"final": fin, "classical": cl, "ensemble": ens}
        for name, f in frames.items():
            result["sources"][name] = test_metrics(task, y, f)
        result["paired_macro_f1"] = {
            f"{a}-{b}": paired_bootstrap(y, frames[a]["pred"].to_numpy(), frames[b]["pred"].to_numpy(), macro_f1)
            for a, b in (("final", "classical"), ("ensemble", "final"))}
    else:
        dev_y = meta["label"].astype(int).to_numpy()
        dev_ens = (dev_tr["score"].to_numpy(float) + dev_cl["score"].to_numpy(float)) / 2
        ens_t = f1_threshold(dev_y, dev_ens)
        ens_s = (fin["score"].to_numpy(float) + cl["score"].to_numpy(float)) / 2
        frames = {"final": fin, "classical": cl,
                  "ensemble": pd.DataFrame({"id": test["id"], "pred": (ens_s >= ens_t).astype(int).astype(str),
                                            "score": ens_s})}
        if task == "incivility":
            frames["classical_prevalence"] = cl.assign(pred=cl["pred_prevalence"])
        result["ensemble_threshold"] = {"threshold": round(ens_t, 4),
                                        "rule": "F1-optimal on the out-of-fold dev ensemble (mean of probabilities)"}
        for name, f in frames.items():
            result["sources"][name] = test_metrics(task, y, f.assign(pred=f["pred"].astype(str)))
        yy = y.astype(int)
        p = {k: f["pred"].astype(float).astype(int).to_numpy() for k, f in frames.items()}
        s = {k: f["score"].to_numpy(float) for k, f in frames.items()}
        pairs = [("final", "classical"), ("ensemble", "final"), ("ensemble", "classical")]
        if task == "incivility":
            pairs.append(("final", "classical_prevalence"))
        result["paired"] = {f"{a}-{b}": paired(yy, p[a], p[b], s[a], s[b]) for a, b in pairs}
    (out_dir / "test_classical.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                                 encoding="utf-8")
    return result


# --------------------------------------------------------------------------- test: error analysis

def test_extras(task: str) -> dict:
    test = read_test(task)
    meta = corpus_meta(task, test["id"]).reset_index(drop=True)
    sources = {"final": final_test_scores(task, test)}
    cl_path = RESULTS_DIR / task / "test_scores_classical.csv"
    if cl_path.exists():
        cl = pd.read_csv(cl_path, dtype={"id": str, "pred": str, "label": str}, encoding=CSV_ENCODING)
        sources["classical"] = cl.set_index("id").loc[test["id"]].reset_index()
    groups = {"all": np.ones(len(test), bool)}
    if "is_reply" in meta:
        reply = meta["is_reply"].astype(bool).to_numpy()
        groups.update({"root": ~reply, "reply": reply})
    by_cat = {f"category={c}": (meta["category"] == c).to_numpy() for c in sorted(meta["category"].dropna().unique())}
    by_per = {f"period={p}": (meta["period"] == p).to_numpy() for p in sorted(meta["period"].dropna().unique())}
    out = {"task": task, "n": int(len(test)), **run_info(),
           "note": "test.csv is a random sample of the second period only, so the period split has one level",
           "sources": {}}
    for name, s in sources.items():
        res = {}
        if task == "sentiment":
            y = test["label"].to_numpy()
            probs = s[PROBS].to_numpy(float)
            pred = s["pred"].to_numpy() if "pred" in s else np.array(CLASSES)[probs.argmax(1)]
            res["confusion_rows_true_cols_pred"] = {"labels": CLASSES,
                                                    "matrix": confusion_matrix(y, pred, labels=CLASSES).tolist()}
            res["groups"] = {g: sentiment_group(y[m], pred[m]) for g, m in {**groups, **by_cat, **by_per}.items()
                             if m.sum() >= 10}
            res["calibration"] = calibration_multiclass(pd.Series(y).map(CLASSES.index).to_numpy(), probs)
        else:
            y = test["label"].astype(int).to_numpy()
            score = s["score"].to_numpy(float)
            pred = s["pred"].astype(float).astype(int).to_numpy()
            res["confusion"] = confusion(y, pred)
            res["groups"] = {g: binary_group(y[m], score[m], pred[m]) for g, m in {**groups, **by_cat, **by_per}.items()
                             if m.sum() >= 10}
            res["calibration"] = calibration(y, score)
            true_share = float(y.mean())
            res["thresholds"] = {
                "used": f1_at(y, score, used_threshold(task, name)),
                "test_share_matched": {"target_share": round(true_share, 4),
                                       **f1_at(y, score, share_threshold(score, true_share))},
                "random_dev_share_matched": {"target_share": round(random_dev_share(task), 4),
                                             **f1_at(y, score, share_threshold(score, random_dev_share(task)))},
                "best_on_test_upper_bound": f1_at(y, score, f1_threshold(y, score)),
            }
        out["sources"][name] = res
    (RESULTS_DIR / task / "test_extras.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str),
                                                         encoding="utf-8")
    return out


# --------------------------------------------------------------------------- label drift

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
    """Blind relabelling sheet of `n` random first-period dev items (no label, no stratum, new ids)."""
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
    if GUIDE.exists():
        shutil.copyfile(GUIDE, out_dir / GUIDE.name)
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


# --------------------------------------------------------------------------- CLI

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
