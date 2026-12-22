from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, SEED, hardware, paired_bootstrap, run_info
from .controversy_features import ALL, DEFINITION, GROUPS, K, LABEL_COLUMNS, TOP, group_configs, load, prepare
from .controversy_models import ladder, run_tabular
from .controversy_tests import paired_tests, rolling, rolling_summary

OUT = RESULTS_DIR / "controversy"


def group_ablation(f, y, train) -> tuple[pd.DataFrame, dict]:
    rows, scores = [], {}
    for cfg, cols in group_configs().items():
        for name in ("lr", "rf", "hgb"):
            m, s, _ = run_tabular(name, f, y, train, cols)
            rows.append({"features": cfg, "model": name, **m})
            scores[f"{name}:{cfg}"] = s
    return pd.DataFrame(rows), scores


def design_ablation(a, c, label: str = DEFINITION, label_after_k: bool = True) -> pd.DataFrame:
    rows = []

    def add(kind, value, **kw):
        kw = {"label": label, "label_after_k": label_after_k, **kw}
        f, y, train = prepare(a, c, **kw)
        for name in ("lr", "rf", "hgb"):
            m, _, _ = run_tabular(name, f, y, train, ALL)
            rows.append({"ablation": kind, "value": value, "model": name, "n_train": int(train.sum()),
                         "n_test": int((~train).sum()), "test_positive_share": round(float(y[~train].mean()), 3),
                         **m})

    for tree in ("rec", "2l"):
        add("tree", tree, k=K, tree=tree)
    for k in (5, 10, 20):
        add("k (articles with >= 20 comments)", k, k=k, min_comments=20)
    for top in (0.20, 0.25, 0.33):
        add("label top share", top, k=K, top=top)
    for definition in LABEL_COLUMNS:
        if definition != label:
            add("label definition", definition, k=K, label=definition)
    add("label window", "whole thread (overlaps the features)", k=K, label_after_k=not label_after_k)
    for split in ("time", "random"):
        add("split", split, k=K, split=split)
    return pd.DataFrame(rows)


def interpretation(f, y, train, fitted) -> tuple[pd.DataFrame, pd.DataFrame]:
    lr = fitted["lr"]
    coef = pd.DataFrame({"feature": ALL, "coef_standardized": lr.named_steps["clf"].coef_[0]})
    coef = coef.reindex(coef["coef_standardized"].abs().sort_values(ascending=False).index)
    rows = []
    for name in ("lr", "hgb"):
        pi = permutation_importance(fitted[name], f.loc[~train, ALL].to_numpy(float), y[~train],
                                    scoring="roc_auc", n_repeats=30, random_state=SEED)
        rows += [{"model": name, "feature": ft, "auc_drop_mean": pi.importances_mean[i],
                  "auc_drop_std": pi.importances_std[i]} for i, ft in enumerate(ALL)]
    imp = pd.DataFrame(rows).sort_values(["model", "auc_drop_mean"], ascending=[True, False])
    return coef, imp


def run(skip_ablations: bool = False, label_after_k: bool = True, label: str = DEFINITION,
        period: str | None = None, out=None, min_comments: int | None = None) -> dict:
    t0 = time.time()
    out = out or OUT
    a, c = load(period)
    f, y, train = prepare(a, c, k=K, label=label, label_after_k=label_after_k, min_comments=min_comments)
    tables = {}
    tables["ladder.csv"], scores, fitted = ladder(f, y, train)
    yt = y[~train]
    best = tables["ladder.csv"].query("level != 'baseline'").sort_values("cv_auc", ascending=False).iloc[0]["model"]
    paired = [{"a": m, "b": "hours_to_k", **paired_bootstrap(yt, scores[m], scores["hours_to_k"], roc_auc_score)}
              for m in scores if m not in ("majority", "hours_to_k")]
    tables["paired_auc.csv"] = pd.DataFrame(paired)
    tables["lr_coefficients.csv"], tables["permutation_importance.csv"] = interpretation(f, y, train, fitted)
    roll = rolling(a, c, K, label, label_after_k, groups=None if skip_ablations else group_configs(),
                   min_comments=min_comments)
    tables["rolling_folds.csv"], tables["rolling_summary.csv"] = roll, rolling_summary(roll)
    test_ids = f.loc[~train, "article_id"].to_numpy()
    ablation_scores = {}
    if not skip_ablations:
        tables["ablation_groups.csv"], ablation_scores = group_ablation(f, y, train)
        tables["ablation_design.csv"] = design_ablation(a, c, label, label_after_k)
        tables["ablation_scores.csv"] = pd.DataFrame({"article_id": test_ids, "y": yt, **ablation_scores})
    test_scores = pd.DataFrame({"article_id": test_ids, "y": yt, **scores})
    tables["paired_tests.csv"] = paired_tests(pd.concat([test_scores, pd.DataFrame(ablation_scores)], axis=1))
    tables["test_scores.csv"] = test_scores
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.round(4).to_csv(out / name, index=False, encoding=CSV_ENCODING)
    rs = tables["rolling_summary.csv"]
    pt = tables["paired_tests.csv"]
    summary = {"label": label, "label_after_k": label_after_k, "period": period or "all", "groups": list(GROUPS),
        "min_comments": min_comments,
        **run_info(), "hardware": hardware(), "k": K, "top_share": TOP,
        "articles": int(len(f)), "train": int(train.sum()), "test": int((~train).sum()),
        "train_period": [str(f.loc[train, "published"].min()), str(f.loc[train, "published"].max())],
        "test_period": [str(f.loc[~train, "published"].min()), str(f.loc[~train, "published"].max())],
        "train_positive_share": round(float(y[train].mean()), 3), "test_positive_share": round(float(yt.mean()), 3),
        "model_chosen_by_train_cv_auc": best,
        "ladder": tables["ladder.csv"][["model", "auc", "auc_ci95", "pr_auc", "f1", "cv_auc"]].to_dict("records"),
        "rolling": (rs[rs["features"].isin(["all", "single"])].round(3).to_dict("records") if len(rs) else []),
        "baselines_fixed_sign": tables["ladder.csv"].query("level == 'baseline' and model != 'majority'")
                                [["model", "sign", "auc", "auc_fixed_sign"]].to_dict("records"),
        "paired_vs_strongest_baseline": (pt[pt["strongest_baseline"]][["a", "b", "delta", "ci95_low", "ci95_high",
                                                                        "p_bh"]].round(3).to_dict("records")
                                         if len(pt) else []),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Early controversy prediction")
    p.add_argument("--skip-ablations", action="store_true", help="only the ladders, rolling CV and interpretation")
    p.add_argument("--label-full", action="store_true",
                   help="label from the whole 48-hour thread (overlaps the features; results/controversy/full_label/)")
    p.add_argument("--label", default=DEFINITION, choices=list(LABEL_COLUMNS))
    p.add_argument("--period", help="only the articles of this collection period (p1, p2)")
    p.add_argument("--min-comments", type=int,
                   help="only articles with at least this many comments in 48 hours (with --label-full: 15 keeps "
                        "the articles of the main setting; results in a min<N>/ subfolder)")
    a = p.parse_args(argv)
    out = OUT
    if a.label_full:
        out = out / "full_label"
    if a.label != DEFINITION:
        out = out / f"label_{a.label}"
    if a.period:
        out = out / f"period_{a.period}"
    if a.min_comments:
        out = out / f"min{a.min_comments}"
    print(json.dumps(run(a.skip_ablations, not a.label_full, a.label, a.period, out, a.min_comments), indent=2,
                     ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
