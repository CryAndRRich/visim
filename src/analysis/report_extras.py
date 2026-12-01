"""Extra analyses of saved early controversy results (no model is refitted).

For every results/controversy/ folder with a test_scores.csv (main setting, full_label/, label_volume/,
legacy/period_p1/, ...):
    paired_tests.csv       paired bootstrap tests of the test AUC (controversy.paired_tests): every model against
                           every single-feature baseline, and, when ablation_scores.csv exists, all features
                           against each feature group alone and against all minus each group; BH per family
    baselines_fixed_sign.csv  test AUC of each single-feature baseline with the sign chosen on train and with the
                           sign fixed in advance (controversy.FIXED_SIGNS)
    calibration.csv        Brier score (and the Brier score of the constant train prevalence), expected calibration
                           error over deciles of the score, calibration intercept and slope (logistic regression
                           of the label on the logit of the score) for the probabilistic models
    reliability.csv        the decile bins: mean predicted probability and observed positive share
    category_errors.csv    per category: positives, AUC, F1, predicted positive share, false positive and false
                           negative rates at the model's F1 threshold (from ladder.csv), Brier score
The first-period regression check (legacy/period_p1/round1_comparison.csv) compares the test labels and scores
with the frozen first-round results (results/round1/results/controversy/, when present) and splits the change of
each model's test AUC into the part due to the labels that changed and the part due to the scores.

Usage (from the project root, after src.analysis.controversy):
    python -m src.analysis.report_extras      # writes into each results/controversy/ folder and report_extras.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, run_info
from ..processing.snapshot import PROCESSED_DIR
from .controversy import BASELINES, FIXED_SIGNS, paired_tests

OUT = RESULTS_DIR / "controversy"
ROUND1 = RESULTS_DIR / "round1" / "results" / "controversy"
BINS = 10
PROBABILISTIC = ["majority", "lr", "rf", "hgb", "tfidf_lr", "tfidf_plus_features_lr", "embedding_plus_features_lr"]


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)


def result_dirs(root: Path = OUT) -> list[Path]:
    """Folders under root with test scores of the tabular models (the graph network folder has its own tests)."""
    return sorted(p.parent for p in root.rglob("test_scores.csv") if "gnn" not in p.parent.parts)


def scores_with_ablations(d: Path) -> pd.DataFrame:
    s = read(d / "test_scores.csv")
    if (d / "ablation_scores.csv").exists():
        ab = read(d / "ablation_scores.csv")
        if not (ab["article_id"].to_numpy() == s["article_id"].to_numpy()).all():
            raise ValueError(f"{d}: ablation and test scores are not aligned")
        s = pd.concat([s, ab.drop(columns=["article_id", "y"])], axis=1)
    return s


def fixed_sign(d: Path) -> pd.DataFrame:
    """Single-feature baselines with the train-chosen and the fixed sign. test_scores.csv stores sign * feature."""
    s, lad = read(d / "test_scores.csv"), read(d / "ladder.csv").set_index("model")
    rows = []
    for name, feat in BASELINES.items():
        if name not in s or name not in lad.index:
            continue
        sign = float(lad.loc[name, "sign"]) if pd.notna(lad.loc[name, "sign"]) else 1.0
        raw = s[name].to_numpy(float) * sign
        rows.append({"model": name, "feature": feat, "sign_chosen_on_train": int(sign),
                     "fixed_sign": int(FIXED_SIGNS[feat]), "auc": roc_auc_score(s["y"], sign * raw),
                     "auc_fixed_sign": roc_auc_score(s["y"], FIXED_SIGNS[feat] * raw)})
    return pd.DataFrame(rows)


def decile_bins(p: np.ndarray, bins: int = BINS) -> np.ndarray:
    """Bin index by quantile of the score (ties kept together)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    return np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))


def calibration_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Intercept and slope of the logistic regression of y on logit(p) (1 and 0 for a calibrated model)."""
    import statsmodels.api as sm
    q = np.clip(p, 1e-4, 1 - 1e-4)
    x = np.log(q / (1 - q))
    if np.ptp(x) == 0:
        return np.nan, np.nan
    try:
        fit = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
        return float(fit.params[0]), float(fit.params[1])
    except Exception:   # perfect separation or no convergence on a tiny set
        return np.nan, np.nan


def calibration(d: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = read(d / "test_scores.csv")
    y = s["y"].to_numpy()
    rows, rel = [], []
    prior = float(s["majority"].iloc[0]) if "majority" in s else float(y.mean())
    for m in [x for x in s.columns if x in PROBABILISTIC or x.startswith("gnn")]:
        p = s[m].to_numpy(float)
        b = decile_bins(p)
        ece = 0.0
        for i in np.unique(b):
            sel = b == i
            ece += sel.mean() * abs(p[sel].mean() - y[sel].mean())
            rel.append({"model": m, "bin": int(i), "n": int(sel.sum()), "mean_predicted": p[sel].mean(),
                        "observed_share": y[sel].mean()})
        icpt, slope = calibration_slope(y, p) if m != "majority" else (np.nan, np.nan)
        rows.append({"model": m, "brier": float(np.mean((p - y) ** 2)),
                     "brier_train_prevalence": float(np.mean((prior - y) ** 2)), "ece_deciles": float(ece),
                     "mean_predicted": float(p.mean()), "observed_share": float(y.mean()),
                     "calibration_intercept": icpt, "calibration_slope": slope})
    return pd.DataFrame(rows), pd.DataFrame(rel)


def category_errors(d: Path) -> pd.DataFrame:
    s, lad = read(d / "test_scores.csv"), read(d / "ladder.csv").set_index("model")
    cat = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "category"])
    cat["article_id"] = cat["article_id"].astype(str)
    s = s.merge(cat, on="article_id", how="left")
    rows = []
    for m in [x for x in s.columns if x in PROBABILISTIC and x != "majority"]:
        if m not in lad.index or pd.isna(lad.loc[m].get("threshold", np.nan)):
            continue
        t = float(lad.loc[m, "threshold"])
        for scope, g in [("all", s)] + [(c, g) for c, g in s.groupby("category")]:
            y, p = g["y"].to_numpy(), g[m].to_numpy(float)
            pred = (p >= t).astype(int)
            neg, pos = (y == 0).sum(), (y == 1).sum()
            rows.append({"model": m, "category": scope, "n": len(g), "positives": int(pos),
                         "positive_share": float(y.mean()),
                         "auc": roc_auc_score(y, p) if 0 < pos < len(y) else np.nan,
                         "f1": f1_score(y, pred, zero_division=0), "predicted_positive_share": float(pred.mean()),
                         "false_positive_rate": float(((pred == 1) & (y == 0)).sum() / neg) if neg else np.nan,
                         "false_negative_rate": float(((pred == 0) & (y == 1)).sum() / pos) if pos else np.nan,
                         "brier": float(np.mean((p - y) ** 2)), "threshold": t})
    return pd.DataFrame(rows)


def round1_comparison(d: Path, r1: Path = ROUND1) -> pd.DataFrame:
    """Test AUC of each model shared with the first round, split into a label part (new scores on the old
    labels vs on the new labels) and a score part (new vs old scores on the old labels)."""
    old, new = read(r1 / "test_scores.csv"), read(d / "test_scores.csv")
    m = old.merge(new, on="article_id", suffixes=("_old", "_new"))
    changed = int((m["y_old"] != m["y_new"]).sum())
    rows = []
    for model in [c for c in old.columns if c not in ("article_id", "y", "majority") and c in new.columns]:
        auc = lambda y, s: roc_auc_score(m[y], m[s])
        old_old, new_old, new_new = (auc("y_old", f"{model}_old"), auc("y_old", f"{model}_new"),
                                     auc("y_new", f"{model}_new"))
        rows.append({"model": model, "articles_in_both": len(m), "labels_changed": changed,
                     "positives_old": int(m["y_old"].sum()), "positives_new": int(m["y_new"].sum()),
                     "auc_round1": old_old, "auc_new_scores_old_labels": new_old, "auc_now": new_new,
                     "change": new_new - old_old, "change_from_scores": new_old - old_old,
                     "change_from_labels": new_new - new_old})
    return pd.DataFrame(rows)


def run(root: Path = OUT) -> dict:
    summary = {**run_info(), "folders": {}}
    for d in result_dirs(root):
        tables = {"paired_tests.csv": paired_tests(scores_with_ablations(d)), "baselines_fixed_sign.csv": fixed_sign(d),
                  "category_errors.csv": category_errors(d)}
        tables["calibration.csv"], tables["reliability.csv"] = calibration(d)
        if d == root / "legacy" / "period_p1" and (ROUND1 / "test_scores.csv").exists():
            tables["round1_comparison.csv"] = round1_comparison(d)
        for name, t in tables.items():
            t.round(4).to_csv(d / name, index=False, encoding=CSV_ENCODING)
        pt = tables["paired_tests.csv"]
        key = str(d.relative_to(root)) if d != root else "main"
        summary["folders"][key] = {
            "paired_vs_strongest_baseline": pt[pt["strongest_baseline"]][
                ["a", "b", "auc_a", "auc_b", "delta", "ci95_low", "ci95_high", "p_bh"]].round(3).to_dict("records"),
            "all_vs_groups": pt[pt["family"] != "model_vs_baseline"][
                ["family", "a", "b", "delta", "ci95_low", "ci95_high", "p_bh"]].round(3).to_dict("records"),
            "fixed_sign": tables["baselines_fixed_sign.csv"].round(3).to_dict("records"),
            "calibration": tables["calibration.csv"][["model", "brier", "brier_train_prevalence", "ece_deciles",
                                                     "calibration_slope"]].round(3).to_dict("records"),
        }
        if "round1_comparison.csv" in tables:
            summary["folders"][key]["round1_comparison"] = tables["round1_comparison.csv"].round(3).to_dict("records")
    (root / "report_extras.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                             encoding="utf-8")
    return summary


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Paired tests, calibration and per-category errors of saved early "
                                        "controversy results").parse_args(argv)
    print(json.dumps(run(), indent=2, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
