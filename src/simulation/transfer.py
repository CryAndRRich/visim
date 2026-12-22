from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.controversy_features import GROUPS, K, LATER_MIN, early_features, load, make_label, thread_labels
from ..analysis.controversy_models import evaluate, fit_predict, tabular
from ..analysis.controversy_tests import bootstrap_auc_diff
from ..analysis.thread_sentiment import POLARITY
from ..classifiers.common import CSV_ENCODING, run_info
from ..features.structure import tree_metrics
from ..processing.trees import ROOT, reconstructed_parents
from . import thread_table
from .evaluate import OUT
from .prompts import GENERATED, chosen_articles, retrieval_baseline
from .thread_table import load_threads, read_scores

CONTENT = list(GROUPS["content"])
FEATURES = CONTENT + ["reply_share", "max_depth", "structural_virality"] + GROUPS["sentiment"]
LABELS = (("after_k", K), ("all", 0))


def model_labelled(c: pd.DataFrame) -> pd.DataFrame:
    key = c["comment_id"].astype(str)
    s = read_scores(GENERATED / "real_sentiment_scores.csv", ["id"]).set_index("id")["label"]
    u = read_scores(GENERATED / "real_incivility_scores.csv", ["id"]).set_index("id")["label"]
    c = c.assign(sentiment=key.map(s).to_numpy(), uncivil=key.map(u).astype(int).to_numpy())
    return c.assign(polarity=c["sentiment"].map(POLARITY))


def early_row(texts_parents: list[tuple], sentiment: list, uncivil: list) -> dict:
    parents = dict(texts_parents)
    tree = tree_metrics(parents)
    pol = np.array([POLARITY[s] for s in sentiment])
    return {"reply_share": float(np.mean([p != ROOT for p in parents.values()])), "max_depth": tree["max_depth"],
            "structural_virality": tree["structural_virality"], "p_neg": float(np.mean(np.array(sentiment) == "neg")),
            "p_uncivil": float(np.mean(uncivil)), "polarization": float(pol.var())}


def real_early(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for aid, g in c.groupby("article_id", sort=False):
        if len(g) < K:
            continue
        e = g.iloc[:K]
        parents, _ = reconstructed_parents(e.to_dict("records"))
        rows.append({"article_id": aid, **early_row(list(parents.items()), e["sentiment"].tolist(),
                                                     e["uncivil"].tolist())})
    return pd.DataFrame(rows)


def simulated_early(run: Path) -> pd.DataFrame:
    keys = ["article_id", "condition", "id"]
    s = read_scores(run / "sentiment_scores.csv", keys).set_index(keys)["label"]
    u = read_scores(run / "incivility_scores.csv", keys).set_index(keys)["label"]
    rows = []
    for r in load_threads(run):
        e = r["comments"][:K]
        k = [(r["article_id"], r["condition"], x["id"]) for x in e]
        rows.append({"article_id": r["article_id"], "source": r["condition"], **early_row(
            [(x["id"], ROOT if x["parent"] is None else x["parent"]) for x in e], [s[i] for i in k],
            [int(u[i]) for i in k])})
    return pd.DataFrame(rows)


def run(run_dir: Path) -> pd.DataFrame:
    a, c = load()
    c = model_labelled(c)
    content = early_features(a, c, K)[["article_id", *GROUPS["content"]]]
    chosen = chosen_articles()
    retrieval = retrieval_baseline()
    ids = set(chosen["article_id"])
    real = real_early(c)
    sources = [real[real["article_id"].isin(ids)].assign(source="real"), simulated_early(run_dir),
               retrieval.merge(real.rename(columns={"article_id": "baseline_article_id"}), on="baseline_article_id")
               .drop(columns=["baseline_article_id", "size", "baseline_size"]).assign(source="retrieval")]
    test = pd.concat(sources, ignore_index=True)
    rows = []
    for label_name, skip in LABELS:
        labels = thread_labels(c, skip)
        if skip:
            labels = labels[labels["n_48h"] >= LATER_MIN]
        frame = real.merge(content, on="article_id").merge(labels, on="article_id")
        train_mask = ~frame["article_id"].isin(ids).to_numpy()
        frame["y"] = make_label(frame, train_mask)
        tr = frame[train_mask]
        est, grid = tabular("lr")
        truth = frame.loc[~train_mask, ["article_id", "y"]]
        t = test.merge(content, on="article_id").merge(truth, on="article_id")
        _, threshold, info = fit_predict(est, grid, tr[FEATURES].to_numpy(float), tr["y"].to_numpy(),
                                            t[FEATURES].to_numpy(float)[:1])
        model = info["fitted"]
        c_est, c_grid = tabular("lr")
        _, c_threshold, c_info = fit_predict(c_est, c_grid, tr[CONTENT].to_numpy(float), tr["y"].to_numpy(),
                                                t[CONTENT].to_numpy(float)[:1])
        per_article = truth.merge(content, on="article_id").dropna(subset=CONTENT)
        content_score = pd.Series(c_info["fitted"].predict_proba(per_article[CONTENT].to_numpy(float))[:, 1],
                                  index=per_article["article_id"].to_numpy())
        sources = ["real", *sorted(set(test["source"]) - {"real", "retrieval"}), "retrieval"]
        for src in [*sources, "content_only"]:
            if src == "content_only":
                d = per_article[per_article["article_id"].isin(set(t.loc[t["source"] == "real", "article_id"]))]
                score, thr, cv_auc = content_score.loc[d["article_id"]].to_numpy(), c_threshold, c_info["cv_auc"]
            else:
                d = t[t["source"] == src].dropna(subset=FEATURES)
                score, thr, cv_auc = model.predict_proba(d[FEATURES].to_numpy(float))[:, 1], threshold, info["cv_auc"]
            y = d["y"].to_numpy()
            m = evaluate(y, score, (score >= thr).astype(int))
            gain = ({"delta": math.nan, "ci95_low": math.nan, "ci95_high": math.nan} if src == "content_only"
                    else bootstrap_auc_diff(y, score, content_score.loc[d["article_id"]].to_numpy()))
            rows.append({"label": label_name, "main": label_name == "after_k", "source": src, "articles": len(d),
                         "positives": int(y.sum()), "train_articles": int(train_mask.sum()), "train_cv_auc": cv_auc,
                         "auc": m["auc"], "auc_ci95": m["auc_ci95"], "pr_auc": m["pr_auc"], "f1": m["f1"],
                         "mean_score": round(float(score.mean()), 4), "auc_minus_content": round(gain["delta"], 4),
                         "auc_minus_content_ci95": [round(gain["ci95_low"], 4), round(gain["ci95_high"], 4)]})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Early controversy prediction on simulated threads")
    p.add_argument("--run", default=str(GENERATED / "main"))
    p.add_argument("--include-failed", action="store_true", help="keep the threads the generator gave up on")
    a = p.parse_args(argv)
    thread_table.INCLUDE_FAILED = a.include_failed
    out = run(Path(a.run))
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "controversy_transfer.csv", index=False, encoding=CSV_ENCODING)
    (OUT / "controversy_transfer.json").write_text(json.dumps({**run_info(), "k": K, "features": FEATURES,
                                                               "content_features": CONTENT, "main_label": "after_k",
                                                               "include_failed": a.include_failed},
                                                              indent=2), encoding="utf-8")
    print(out.drop(columns=["train_articles"]).to_string(index=False))
    return 0 if not math.isnan(out["auc"].iloc[0]) else 1


if __name__ == "__main__":
    sys.exit(main())
