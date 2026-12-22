from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..processing.snapshot import PROJECT_ROOT
from .clickbait_ablations import extras, in_domain
from .clickbait_collect import collect, compare, kaggle_bundle
from .clickbait_models import (KINDS, MODELS, RESULT_DIR, fit_in_domain, grid_fit, keyword_score, load_dev_y,
                               load_viclickbait, make_pipe, oof_plus_dev, score_and_pred, scores_frame, text_of,
                               tune_in_domain)
from .common import (CSV_ENCODING, dev_to_corpus_ids, evaluate_binary, hardware, load_corpus, round_scores, run_info,
                     task_dir, write_results)

CORPUS_LABELS_PATH = task_dir("clickbait") / "corpus_labels.csv"


def ladder() -> dict:
    vc = load_viclickbait()
    dev, y = load_dev_y()
    yv = vc["y"].to_numpy()
    rows, per_config, fitted = [], {}, {}

    def add(level, model, train_name, use_sapo, score, pred, extra=None):
        r = {"level": level, "model": model, "train": train_name, "input": "title+sapo" if use_sapo else "title"}
        r.update(evaluate_binary(y, score, pred))
        r.update(extra or {})
        rows.append(r)
        name = f"{model}_{train_name}_{r['input']}".replace("+", "_plus_").replace("(oof)", "_oof").replace("-", "")
        per_config[f"dev_scores_{name}.csv"] = scores_frame(dev["id"], pred, score)

    add("baseline", "majority", "-", False, np.zeros(len(dev)), np.zeros(len(dev), dtype=int))
    kw = keyword_score(dev["title"])
    add("baseline", "keywords", "-", False, kw, (kw >= 1).astype(int))

    for use_sapo in (False, True):
        for name, (_, grid) in MODELS.items():
            model, params, cv_f1 = grid_fit(make_pipe(name), grid, text_of(vc, use_sapo), yv)
            add("classical", name, "viclickbait", use_sapo, *score_and_pred(model, text_of(dev, use_sapo)),
                {"params": params, "viclickbait_cv_f1": round(cv_f1, 3)})
            fitted[(name, use_sapo)] = (model, params)

    main = pd.DataFrame(rows).query("level == 'classical' and input == 'title'")
    best = main.sort_values("pr_auc", ascending=False).iloc[0]["model"]
    vne = vc[vc["source"] == "VnExpress"]
    for use_sapo in (False, True):
        _, params = fitted[(best, use_sapo)]
        m2, p2, cv2 = grid_fit(make_pipe(best), MODELS[best][1], text_of(vne, use_sapo), vne["y"].to_numpy())
        add("ablation", best, "viclickbait_vnexpress_only", use_sapo, *score_and_pred(m2, text_of(dev, use_sapo)),
            {"params": p2, "viclickbait_cv_f1": round(cv2, 3)})
        s, p, _ = oof_plus_dev(best, params, text_of(vc, use_sapo), yv, text_of(dev, use_sapo), y)
        add("ablation", best, "viclickbait+vnexpress_dev(oof)", use_sapo, s, p, {"params": params})

    table = pd.DataFrame(rows)
    ablation = table[(table.model == best) & (table.level.isin(["classical", "ablation"]))]

    titles = load_corpus("clickbait")
    _, p_all = score_and_pred(fitted[(best, False)][0], text_of(titles, False))
    share = {"model": best, "train": "viclickbait", "input": "title", "share": round(float(p_all.mean()), 3),
             "n_articles": int(len(titles))}

    payload = {
        **run_info(), "task": "clickbait", "eval_set": "data/tasks/clickbait/dev.csv", "hardware": hardware(),
        "dev_positive_share": round(float(y.mean()), 3), "dev_n": int(len(y)),
        "viclickbait_n": int(len(vc)), "viclickbait_positive_share": round(float(yv.mean()), 3),
        "best_classical_by_dev_pr_auc": best, "corpus_predicted_share": share,
        "results": table.to_dict(orient="records"),
    }
    write_results("clickbait", payload, {"ladder.csv": table[table.level != "ablation"],
                                         "ablation.csv": ablation, **per_config})
    return payload


def final(config: str | None = None, from_file: str | None = None, in_domain_train: str = "dev") -> dict:
    t0 = time.time()
    corpus = load_corpus("clickbait")
    dev, yd = load_dev_y()
    if from_file:
        k = pd.read_csv(from_file, dtype={"id": str})
        if not {"id", "score", "pred"} <= set(k.columns):
            raise ValueError(f"{from_file}: needs columns id, pred, score")
        if len(k) != len(corpus) or k["id"].duplicated().any() or set(k["id"]) != set(corpus["id"]):
            raise ValueError(f"{from_file}: ids do not match corpus.csv exactly")
        k = k.set_index("id").loc[corpus["id"]]
        score, pred = k["score"].to_numpy(float), k["pred"].astype(int).to_numpy()
        info = {"config": Path(from_file).name, "source_file": str(from_file), "threshold_rule": "from file"}
    else:
        if config not in KINDS:
            raise ValueError(f"--config must be one of {list(KINDS)} (or use --from-file)")
        xd = text_of(dev, False)
        xe, ye = (None, None)
        if in_domain_train == "viclickbait+dev":
            vc = load_viclickbait()
            xe, ye = text_of(vc, False), vc["y"].to_numpy()
        c = tune_in_domain(config, xd, yd, xe, ye)
        score = fit_in_domain(config, xd, yd, xe, ye, c["C"]).predict_proba(text_of(corpus, False))[:, 1]
        pred = (score >= c["threshold"]).astype(int)
        info = {"config": config, "train": in_domain_train, "C": c["C"], "threshold": round(c["threshold"], 4),
                "threshold_rule": "F1-optimal on inner 5-fold out-of-fold dev scores", "inner_pr_auc": c["inner_pr_auc"],
                "train_n": int(len(yd) + (0 if ye is None else len(ye))), "score": "probability"}

    out = pd.DataFrame({"id": corpus["id"].to_numpy(), "label": pred.astype(int).astype(str), "score": round_scores(score)})
    dev_labels = dev_to_corpus_ids("clickbait", keys=["title"]).set_index("corpus_id")["label"]
    is_dev = out["id"].isin(dev_labels.index).to_numpy()
    from_dev = out.loc[is_dev, "id"].map(dev_labels).to_numpy()
    agree = float((out.loc[is_dev, "label"].to_numpy() == from_dev).mean())
    out.loc[is_dev, "label"] = from_dev
    out.to_csv(CORPUS_LABELS_PATH, index=False, encoding=CSV_ENCODING)
    info.update({
        "n": int(len(out)), "n_dev_matched": int(is_dev.sum()),
        "model_positive_share_all": round(float(pred.mean()), 4),
        "label_positive_share_all": round(float((out["label"] == "1").mean()), 4),
        "model_positive_share_non_dev": round(float(pred[~is_dev].mean()), 4),
        "model_positive_share_dev_rows": round(float(pred[is_dev].mean()), 4),
        "dev_label_positive_share": round(float(yd.mean()), 4),
        "model_agrees_with_dev_label": round(agree, 4),
        "seconds": round(time.time() - t0, 1), "hardware": hardware(), "output": str(CORPUS_LABELS_PATH.relative_to(PROJECT_ROOT)),
    })
    payload = {**run_info(), "task": "clickbait", **info}
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "final.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Clickbait models on the VnExpress dev set")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("ladder", help="baselines, classical models and the input / training-data ablations")
    ex = sub.add_parser("extras", help="extra baselines and ablations (threshold, pyvi, class_weight, learning curve)")
    ex.add_argument("--family", default="tfidf_lr", choices=list(MODELS))
    sub.add_parser("in-domain", help="models trained on dev, scored out of fold with nested CV")
    sub.add_parser("kaggle-bundle", help="write the input files for the Kaggle notebooks to data/kaggle/clickbait/")
    sub.add_parser("collect", help="re-score Kaggle outputs, ensembles, merged table ladder_full.csv")
    fi = sub.add_parser("final", help="label corpus.csv into data/tasks/clickbait/corpus_labels.csv")
    src = fi.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", choices=list(KINDS), help="in-domain model to retrain")
    src.add_argument("--from-file", help="corpus scores file with columns id, pred, score (e.g. from Kaggle)")
    fi.add_argument("--in-domain", default="dev", choices=["dev", "viclickbait+dev"],
                    help="with --config: training data; C and threshold by 5-fold CV over dev (default dev)")
    co = sub.add_parser("compare", help="paired bootstrap of two configurations on dev (a minus b)")
    co.add_argument("a", help="config name (dev_scores_<config>.csv) or path")
    co.add_argument("b", help="config name (dev_scores_<config>.csv) or path")
    args = parser.parse_args(argv)
    show = ["model", "f1", "f1_ci95", "precision", "recall", "pr_auc", "pr_auc_ci95", "predicted_positive_share"]

    if args.cmd is None:
        parser.print_help()
        return 2
    if args.cmd in ("ladder", "extras", "in-domain"):
        t0 = time.time()
        payload, columns = {"ladder": lambda: (ladder(), ["level", "train", "input", *show]),
                            "extras": lambda: (extras(args.family), ["group", *show, "seconds"]),
                            "in-domain": lambda: (in_domain(), [*show, "seconds"])}[args.cmd]()
        print(pd.DataFrame(payload["results"])[columns].to_string(index=False))
        if args.cmd == "ladder":
            print("corpus predicted share:", payload["corpus_predicted_share"])
        print(f"total {time.time() - t0:.0f}s")
    elif args.cmd == "kaggle-bundle":
        kaggle_bundle()
    elif args.cmd == "collect":
        print(collect()[["level", "train", "input", "model", "f1", "f1_ci95", "pr_auc", "pr_auc_ci95",
                         "predicted_positive_share"]].to_string(index=False))
    elif args.cmd == "final":
        payload = final(args.config, args.from_file, args.in_domain)
        print(json.dumps({k: v for k, v in payload.items() if k != "hardware"}, indent=2, ensure_ascii=False))
    elif args.cmd == "compare":
        print(json.dumps(compare(args.a, args.b), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
