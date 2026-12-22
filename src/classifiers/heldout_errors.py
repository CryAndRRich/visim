from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .annotate import metrics as test_metrics, read_test
from .common import (CSV_ENCODING, RESULTS_DIR, binary_metrics, dev_to_corpus_ids, f1_threshold, load_corpus, load_dev,
                     macro_f1, paired_bootstrap, round_scores, run_info)
from .group_metrics import (CLASSES, CLASSICAL_DEV, MODEL_NAMES, PROBS, TRANSFORMER_DEV, binary_group, calibration,
                            calibration_multiclass, corpus_meta, dev_meta, final_threshold, paired, random_dev_share,
                            read_scores, sentiment_group)


def f1_at(y, p, threshold: float) -> dict:
    pred = (np.asarray(p, float) >= threshold).astype(int)
    m = binary_metrics(y, p, pred)
    return {"threshold": round(float(threshold), 4), "f1": round(m["f1"], 3), "precision": round(m["precision"], 3),
            "recall": round(m["recall"], 3), "predicted_positive_share": round(m["predicted_positive_share"], 3)}


def share_threshold(p, share: float) -> float:
    return float(np.quantile(np.asarray(p, float), 1 - share))


def confusion(y, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(np.asarray(y).astype(int), np.asarray(pred).astype(int), labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def used_threshold(task: str, source: str) -> float:
    if source == "final":
        return final_threshold(task)
    return float(json.loads((RESULTS_DIR / task / "test_classical.json").read_text())["classical"]["threshold"])


def fit_classical(task: str, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dev = load_dev(task)
    if task == "clickbait":
        from .clickbait_models import fit_in_domain, text_of, tune_in_domain
        yd = dev["label"].astype(int).to_numpy()
        c = tune_in_domain("hand_tfidf_lr", text_of(dev, False), yd, None, None)
        model = fit_in_domain("hand_tfidf_lr", text_of(dev, False), yd, None, None, c["C"])
        score = model.predict_proba(text_of(test, False))[:, 1]
        info = {"config": "hand_tfidf_lr trained on dev, title", "C": c["C"], "threshold": round(c["threshold"], 4),
                "threshold_rule": "F1-optimal on inner 5-fold out-of-fold dev scores"}
        return pd.DataFrame({"id": test["id"], "pred": (score >= c["threshold"]).astype(int),
                             "score": round_scores(score)}), info
    if task == "incivility":
        from .incivility_models import fit_tfidf, public_training, tfidf_scores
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
    from .sentiment_models import tfidf_fit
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
