from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold

from ..processing.anonymize import generic_mentions
from .common import (CSV_ENCODING, LABEL_VALUES, RESULTS_DIR, SEED, cross_fold_threshold, f1_threshold, load_corpus,
                     load_dev, load_train, prefer_ipv4, round_scores, run_info)
from .transformer import device, free_memory, load_tokenizer, predict_proba, train_classifier, word_segmenter

FOLDS = 5


def predict_saved(weights: str, texts: list[str], batch: int = 128) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder = Path(weights)
    settings = json.loads((folder / "settings.json").read_text())
    segment = word_segmenter(settings["segment"])
    texts = [segment(generic_mentions(t)) for t in texts]
    probs = []
    for seed_dir in sorted(folder.glob("seed*")):
        tok = AutoTokenizer.from_pretrained(seed_dir)
        model = AutoModelForSequenceClassification.from_pretrained(seed_dir).to(device()).eval()
        probs.append(predict_proba(model, tok, texts, settings["max_len"], batch)[:, settings["head"]])
        del model
    if not probs:
        raise FileNotFoundError(f"no seed*/ folders in {folder}")
    return np.mean(probs, 0)


def scores_frame(task: str, ids, probs: np.ndarray, threshold: float | None) -> pd.DataFrame:
    if task == "sentiment":
        classes = LABEL_VALUES[task]
        out = pd.DataFrame({"id": list(ids), "pred": [classes[k] for k in probs.argmax(1)]})
        for j, c in enumerate(classes):
            out[f"p_{c}"] = round_scores(probs[:, j])
        return out
    score = probs[:, 1]
    return pd.DataFrame({"id": list(ids), "pred": (score >= threshold).astype(int), "score": round_scores(score)})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fine-tune a transformer on dev (GPU server)")
    p.add_argument("task", choices=list(LABEL_VALUES))
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True, help="configuration name used in the output file names")
    p.add_argument("--segment", action="store_true", help="word-segment the input with pyvi (PhoBERT)")
    p.add_argument("--with-train", action="store_true", help="add the public train.csv to every training set")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--no-save", action="store_true", help="do not keep the weights")
    a = p.parse_args(argv)

    import torch
    from transformers import AutoConfig

    prefer_ipv4()
    classes = LABEL_VALUES[a.task]
    col = "title" if a.task == "clickbait" else "text"
    tok = load_tokenizer(a.model)
    segment = word_segmenter(a.segment)
    names = {str(v).lower(): int(k) for k, v in (AutoConfig.from_pretrained(a.model).id2label or {}).items()}
    reuse_head = len(names) == len(classes) and set(names) == set(classes)
    head = [names[c] for c in classes] if reuse_head else list(range(len(classes)))
    options = {} if reuse_head else {"num_labels": len(classes), "ignore_mismatched_sizes": True}

    def train(texts, labels, seed):
        return train_classifier(a.model, tok, [segment(generic_mentions(t)) for t in texts],
                                [head[int(label)] for label in labels], seed, a.epochs, a.lr, a.batch, a.max_len,
                                **options)

    def predict(model, texts):
        return predict_proba(model, tok, [segment(generic_mentions(t)) for t in texts], a.max_len)[:, head]

    began = time.time()
    dev = load_dev(a.task)
    y = dev["label"].map(classes.index).to_numpy()
    extra_x, extra_y = [], np.array([], int)
    if a.with_train:
        tr = load_train(a.task)
        extra_x, extra_y = tr[col].tolist(), tr["label"].astype(str).map(classes.index).to_numpy()
    corpus = load_corpus(a.task)
    oof = np.zeros((len(dev), len(classes)))
    corpus_p = []
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(y, y))
    for seed in a.seeds:
        for k, (fit, val) in enumerate(folds):
            model = train(dev[col].iloc[fit].tolist() + extra_x, np.concatenate([y[fit], extra_y]), seed)
            oof[val] += predict(model, dev[col].iloc[val].tolist()) / len(a.seeds)
            del model
            free_memory()
            print(f"seed {seed} fold {k + 1}/{FOLDS} done, {time.time() - began:.0f} s", flush=True)
        model = train(dev[col].tolist() + extra_x, np.concatenate([y, extra_y]), seed)
        corpus_p.append(predict(model, corpus[col].tolist()))
        if not a.no_save:
            folder = RESULTS_DIR / "models" / a.task / a.name
            model.save_pretrained(folder / f"seed{seed}", safe_serialization=True)
            tok.save_pretrained(folder / f"seed{seed}")
            (folder / "settings.json").write_text(json.dumps(
                {"model": a.model, "segment": a.segment, "max_len": a.max_len, "head": head, "classes": classes}),
                encoding="utf-8")
        del model
        free_memory()
        print(f"seed {seed} all-dev model done, {time.time() - began:.0f} s", flush=True)
    corpus_p = np.mean(corpus_p, 0)

    out_dir = RESULTS_DIR / a.task / "server"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {**run_info(), "task": a.task, "model": a.model, "name": a.name, "segment": a.segment,
              "with_train": a.with_train, "seeds": a.seeds, "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
              "max_len": a.max_len, "input": col, "dev_rows": len(dev),
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}

    threshold = None
    if a.task != "sentiment":
        threshold = f1_threshold(y, oof[:, 1])
        report["threshold_f1"] = threshold
        cv_pred, cv_thresholds = cross_fold_threshold(y, oof[:, 1], folds)
        report["oof"] = {"f1": round(float(f1_score(y, oof[:, 1] >= threshold)), 4),
                         "pr_auc": round(float(average_precision_score(y, oof[:, 1])), 4),
                         "f1_cross_fold_threshold": round(float(f1_score(y, cv_pred)), 4),
                         "cross_fold_thresholds": cv_thresholds}
    else:
        report["oof"] = {"macro_f1": round(float(f1_score(y, oof.argmax(1), average="macro")), 4)}
    scores_frame(a.task, dev["id"], oof, threshold).to_csv(out_dir / f"dev_scores_{a.name}.csv", index=False, encoding=CSV_ENCODING)
    scores_frame(a.task, corpus["id"], corpus_p, threshold).to_csv(out_dir / f"corpus_scores_{a.name}.csv", index=False,
                                                                   encoding=CSV_ENCODING)
    report["minutes"] = round((time.time() - began) / 60, 1)
    (out_dir / f"corpus_scores_{a.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                          encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
