"""Fine-tune a transformer classifier on dev for one task (GPU server), score dev out of fold and the corpus.

Replaces the Kaggle notebooks for the second round of models and keeps the weights. For each seed:
5-fold stratified cross-validation on dev (seed 42 split) gives out-of-fold dev scores; a model fitted on all
of dev (plus the public train.csv with --with-train) scores the whole corpus. Probabilities are averaged over
seeds. Binary tasks get the F1-optimal threshold of the out-of-fold scores; the report also gives the
out-of-fold F1 when each fold's threshold is chosen on the other folds (the first F1 is optimistic).

    python -m src.classifiers.finetune incivility --model vinai/phobert-base-v2 --segment --name phobert_dev
    python -m src.classifiers.finetune clickbait --model vinai/phobert-base-v2 --with-train --name phobert_vc_dev
    python -m src.classifiers.finetune sentiment --model 5CD-AI/Vietnamese-Sentiment-visobert --name visobert_ft

Output:
    results/<task>/server/dev_scores_<name>.csv     id, pred, score (binary) or pred, p_neg, p_neu, p_pos
    results/<task>/server/corpus_scores_<name>.csv  same columns for every corpus item (test.csv items included)
    results/<task>/server/corpus_scores_<name>.json settings, threshold_f1, out-of-fold metrics, minutes
    results/models/<task>/<name>/seed<k>/           weights of the all-dev models (safetensors)
Then locally: `<task> compare` / `annotate test-score --scores ...` and `<task> final --from-file ...`.
Input: clickbait uses the title only (the sapo lowered scores in every earlier test); comment tasks use the
comment text only (the parent text lowered scores).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .common import (CSV_ENCODING, LABEL_VALUES, RESULTS_DIR, SEED, cross_fold_threshold, f1_threshold,
                     load_corpus, load_dev, load_train, round_scores, run_info)

MENTION = re.compile(r"@USER_[0-9a-f]+\s*:?", re.IGNORECASE)
FOLDS = 5


def text_column(task: str) -> str:
    return "title" if task == "clickbait" else "text"


def predict_saved(weights: str, texts: list[str], batch: int = 128) -> np.ndarray:
    """Class probabilities (task class order) averaged over the seed*/ models saved in `weights` by this module."""
    import torch
    from pathlib import Path
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    folder = Path(weights)
    settings = json.loads((folder / "settings.json").read_text())
    segment = (lambda t: t)
    if settings["segment"]:
        from pyvi import ViTokenizer
        segment = ViTokenizer.tokenize
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probs = []
    for seed_dir in sorted(folder.glob("seed*")):
        tok = AutoTokenizer.from_pretrained(seed_dir)
        model = AutoModelForSequenceClassification.from_pretrained(seed_dir).to(device).eval()
        collate = DataCollatorWithPadding(tok)
        items = [dict(tok(segment(MENTION.sub(" @user ", str(t)).strip()), truncation=True,
                          max_length=settings["max_len"])) for t in texts]
        out = []
        with torch.no_grad():
            for b in DataLoader(items, batch_size=batch, collate_fn=collate):
                out.append(torch.softmax(model(**{k: v.to(device) for k, v in b.items()}).logits.float(), -1)
                           .cpu().numpy())
        probs.append(np.concatenate(out)[:, settings["head"]])
        del model
    if not probs:
        raise FileNotFoundError(f"no seed*/ folders in {folder}")
    return np.mean(probs, 0)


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
    from torch.utils.data import DataLoader
    from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              PreTrainedTokenizerFast, get_linear_schedule_with_warmup)

    from ..simulation.generate import prefer_ipv4

    prefer_ipv4()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = LABEL_VALUES[a.task]
    col = text_column(a.task)
    try:
        tok = AutoTokenizer.from_pretrained(a.model)
    except TypeError:          # ViSoBERT's tokenizer under transformers 5
        tok = PreTrainedTokenizerFast.from_pretrained(a.model)
    segment = (lambda t: t)
    if a.segment:
        from pyvi import ViTokenizer
        segment = ViTokenizer.tokenize
    cfg = AutoConfig.from_pretrained(a.model)
    names = {str(v).lower(): int(k) for k, v in (cfg.id2label or {}).items()}
    reuse_head = len(names) == len(classes) and set(names) == set(classes)
    head = [names[c] for c in classes] if reuse_head else list(range(len(classes)))
    collate = DataCollatorWithPadding(tok)

    def clean(t):
        return segment(MENTION.sub(" @user ", str(t)).strip())

    def encode(texts, labels=None):
        items = []
        for i, t in enumerate(texts):
            item = dict(tok(clean(t), truncation=True, max_length=a.max_len))
            if labels is not None:
                item["labels"] = head[int(labels[i])]
            items.append(item)
        return items

    def train(texts, labels, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        kw = {} if reuse_head else {"num_labels": len(classes), "ignore_mismatched_sizes": True}
        model = AutoModelForSequenceClassification.from_pretrained(a.model, **kw).to(device)
        dl = DataLoader(encode(texts, labels), batch_size=a.batch, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        steps = a.epochs * len(dl)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        model.train()
        for _ in range(a.epochs):
            for b in dl:
                model(**{k: v.to(device) for k, v in b.items()}).loss.backward()
                opt.step()
                sch.step()
                opt.zero_grad()
        return model.eval()

    @torch.no_grad()
    def predict(model, texts):
        dl = DataLoader(encode(texts), batch_size=128, collate_fn=collate)
        probs = [torch.softmax(model(**{k: v.to(device) for k, v in b.items()}).logits.float(), -1).cpu().numpy()
                 for b in dl]
        return np.concatenate(probs)[:, head]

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
            if device == "cuda":
                torch.cuda.empty_cache()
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
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"seed {seed} all-dev model done, {time.time() - began:.0f} s", flush=True)
    corpus_p = np.mean(corpus_p, 0)

    out_dir = RESULTS_DIR / a.task / "server"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {**run_info(), "task": a.task, "model": a.model, "name": a.name, "segment": a.segment,
              "with_train": a.with_train, "seeds": a.seeds, "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
              "max_len": a.max_len, "input": col, "dev_rows": len(dev),
              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}

    def frame(ids, probs, threshold=None):
        if a.task == "sentiment":
            d = pd.DataFrame({"id": list(ids), "pred": [classes[k] for k in probs.argmax(1)]})
            for j, c in enumerate(classes):
                d[f"p_{c}"] = round_scores(probs[:, j])
            return d
        score = probs[:, 1]
        return pd.DataFrame({"id": list(ids), "pred": (score >= threshold).astype(int), "score": round_scores(score)})

    threshold = None
    if a.task != "sentiment":
        threshold = f1_threshold(y, oof[:, 1])
        report["threshold_f1"] = threshold
        from sklearn.metrics import average_precision_score, f1_score
        cv_pred, cv_thresholds = cross_fold_threshold(y, oof[:, 1], folds)
        report["oof"] = {"f1": round(float(f1_score(y, oof[:, 1] >= threshold)), 4),
                         "pr_auc": round(float(average_precision_score(y, oof[:, 1])), 4),
                         # threshold of each fold chosen on the other folds: an estimate free of the optimism of
                         # choosing the threshold on the scores it is evaluated on
                         "f1_cross_fold_threshold": round(float(f1_score(y, cv_pred)), 4),
                         "cross_fold_thresholds": cv_thresholds}
    else:
        from sklearn.metrics import f1_score
        report["oof"] = {"macro_f1": round(float(f1_score(y, oof.argmax(1), average="macro")), 4)}
    frame(dev["id"], oof, threshold).to_csv(out_dir / f"dev_scores_{a.name}.csv", index=False, encoding=CSV_ENCODING)
    frame(corpus["id"], corpus_p, threshold).to_csv(out_dir / f"corpus_scores_{a.name}.csv", index=False,
                                                    encoding=CSV_ENCODING)
    report["minutes"] = round((time.time() - began) / 60, 1)
    (out_dir / f"corpus_scores_{a.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                          encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
