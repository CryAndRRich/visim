"""Sentiment and incivility labels for simulated comments, from the same final models as the real corpus.

    incivility   the final TF-IDF + logistic regression model (trained on dev, comment text only, F1 threshold),
                 refitted here (deterministic, CPU, under a minute). Checks that the refit reproduces the corpus
                 labels on non-dev comments.
    sentiment    the final ViSoBERT model (5CD-AI/Vietnamese-Sentiment-visobert fine-tuned on dev, comment text
                 only, 4 epochs, lr 2e-5, batch 16, max length 256, mean probabilities of seeds 42, 43, 44),
                 retrained here because its weights were not kept (GPU, a few minutes). It scores the simulated
                 comments and every real comment, so real and simulated threads are compared with one model;
                 the agreement with the corpus labels on non-dev comments measures how close the retrained model
                 is to the original one.

Output, next to each run's threads.jsonl: <task>_scores.csv (article_id, condition, id, label, score...). The model
scores of every real comment go to data/simulation/generated/real_<task>_scores.csv (model labels, without the
dev overrides of corpus_labels.csv, so real and simulated comments are labelled the same way).

    python -m src.simulation.label incivility                         # local
    python -m src.simulation.label sentiment                          # GPU server
    python -m src.simulation.label sentiment --runs data/simulation/generated/main data/simulation/generated/rewrite
    python -m src.simulation.label sentiment --weights results/models/sentiment/visobert_ft --runs ...
                                         # use the weights saved by src.classifiers.finetune instead of retraining
    python -m src.simulation.label titles --titles data/simulation/rewritten_neutral.csv
                                         # clickbait probability of original vs rewritten headlines
    python -m src.simulation.label sentiment --weights ... --runs data/simulation/generated/ar --skip-real
                                         # label new runs only; the real-comment scores stay as they are
    python -m src.simulation.label check-sample [--n 200] [--runs RUN] [--sheet CSV --key CSV]
    python -m src.simulation.label check-score [--runs RUN] [--sheet CSV --key CSV]
    python -m src.simulation.label types-sample --sheet CSV [--key CSV]
    python -m src.simulation.label types-score --sheet CSV [--key CSV]

Classifier check on simulated text. The two classifiers were trained on real comments; simulated comments are
politer and more regular, so their labels may be biased. `check-sample` draws N real comments of the simulated
articles and N simulated comments of the main run (evenly over its conditions), shuffles them into
data/simulation/label_check.csv (id, text, empty sentiment and uncivil columns) and keeps the source of each row in
label_check_key.csv. The sheet is labelled blind (sentiment neg/neu/pos, uncivil 0/1, following the annotation guide).
`check-score` compares the model labels with these labels separately on real and simulated comments (macro-F1,
F1, the negative and uncivil shares by each, each with a 95% bootstrap interval over comments, and the model minus
annotator share), and writes results/simulation_eval/label_check.json. --sheet and --key draw or score another sheet
(e.g. from another run given by --runs) without touching label_check.csv.

Comment types. `types-sample` draws N real comments of the simulated articles and N simulated comments of the run
(N / 4 from each of the conditions A to D; failed threads and the comments of the classifier-check sheet left out),
shuffles them into a blind sheet (id, text, empty type) and keeps the source of each row in a key file. Each comment
gets one primary type (TYPES): generic_praise, moralizing, article_summary, question, disagreement, sarcasm,
personal_experience, fabricated_detail, other. `types-score` gives the share of each type by source (real, simulated,
each condition) with 95% bootstrap intervals over comments, and simulated minus real
(results/simulation_eval/comment_types.csv, comment_types.json).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..classifiers.common import CSV_ENCODING, N_BOOT, SEED, dev_to_corpus_ids, load_corpus, load_dev, run_info
from ..processing.snapshot import PROCESSED_DIR
from .prompts import SIM_DIR

GENERATED = SIM_DIR / "generated"
DEFAULT_RUNS = [str(GENERATED / "main")]
CLASSES = ["neg", "neu", "pos"]
SENTIMENT_MODEL = "5CD-AI/Vietnamese-Sentiment-visobert"
SEEDS = [42, 43, 44]
EPOCHS, LR, BATCH, MAX_LEN = 4, 2e-5, 16, 256
INCIVILITY_CONFIG = "tfidf_lr_dev_comment_tf1"
FINAL_CLICKBAIT = "hand_tfidf_lr"
MENTION = re.compile(r"@USER_[0-9a-f]+\s*:?", re.IGNORECASE)
TYPES = ["generic_praise", "moralizing", "article_summary", "question", "disagreement", "sarcasm",
         "personal_experience", "fabricated_detail", "other"]
TYPE_CONDITIONS = ["A", "B", "C", "D"]
TYPES_SHEET = SIM_DIR / "comment_types.csv"
TYPES_KEY = SIM_DIR / "comment_types_key.csv"
EVAL_DIR = SIM_DIR.parent.parent / "results" / "simulation_eval"


def simulated(run: str, include_failed: bool = True) -> pd.DataFrame:
    """Every simulated comment of a run (labels are written for all of them; samples leave failed threads out)."""
    rows = []
    with open(Path(run) / "threads.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if include_failed or r.get("failed") is None:
                rows += [{"article_id": r["article_id"], "condition": r["condition"], "id": c["id"], "text": c["text"]}
                         for c in r["comments"]]
    return pd.DataFrame(rows)


def non_dev_agreement(task: str, ids: pd.Series, labels: np.ndarray) -> dict:
    """Agreement of new labels with corpus_labels.csv on comments outside dev (dev rows keep their dev label)."""
    old = pd.read_csv(SIM_DIR.parent / "tasks" / task / "corpus_labels.csv", dtype=str, encoding=CSV_ENCODING)
    dev_ids = set(dev_to_corpus_ids(task)["corpus_id"].astype(str))
    new = pd.DataFrame({"id": ids.astype(str).to_numpy(), "new": np.asarray(labels).astype(str)})
    m = new.merge(old, on="id")
    m = m[~m["id"].isin(dev_ids)]
    return {"non_dev_comments": len(m), "agreement": round(float((m["new"] == m["label"]).mean()), 4)}


def incivility(runs: list[str], weights: str | None = None, skip_real: bool = False) -> dict:
    """The final incivility model of results/incivility/final.json: its TF-IDF configuration refitted here, or
    (with `weights`, on the GPU server) the transformer saved by src.classifiers.finetune; the decision threshold
    is the one final.json recorded (F1 or prevalence rule)."""
    from ..classifiers import incivility as inc

    final_path = SIM_DIR.parent.parent / "results" / "incivility" / "final.json"
    final = json.loads(final_path.read_text()) if final_path.exists() else {}
    config = final.get("config", INCIVILITY_CONFIG)
    corpus = load_corpus("incivility")
    if weights:
        from ..classifiers.finetune import predict_saved
        scorer = lambda frame: predict_saved(weights, frame["text"].tolist())[:, 1]
        info = {"weights": weights}
    else:
        if not config.startswith("tfidf_lr_dev_comment"):
            raise ValueError(f"final incivility model {config} is not a TF-IDF dev configuration; pass --weights")
        dev = load_dev("incivility")
        train, _ = inc.public_training(dev)
        fitted = inc.fit_tfidf(train, dev, "dev", False)
        scorer = lambda frame: inc.tfidf_scores(fitted, frame.assign(parent_text=""), False)
        info = dict(fitted[2])
    threshold = final.get("details", {}).get("decision_threshold") or info.get("threshold_f1", 0.5)
    report = {"config": config, **info, "decision_threshold": threshold}
    if not skip_real:
        real_score = scorer(corpus)
        real = corpus[["id"]].assign(label=(real_score >= threshold).astype(int), score=np.round(real_score, 4))
        real.to_csv(GENERATED / "real_incivility_scores.csv", index=False, encoding=CSV_ENCODING)
        report["reproduction"] = non_dev_agreement("incivility", real["id"], real["label"].to_numpy())
    for run in runs:
        sim = simulated(run)
        score = scorer(sim)
        out = sim.drop(columns="text").assign(label=(score >= threshold).astype(int), score=np.round(score, 4))
        out.to_csv(Path(run) / "incivility_scores.csv", index=False, encoding=CSV_ENCODING)
        report[Path(run).name] = {"comments": len(out), "uncivil_share": round(float(out["label"].mean()), 4)}
    return report


def sentiment(runs: list[str], weights: str | None = None, skip_real: bool = False) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              PreTrainedTokenizerFast, get_linear_schedule_with_warmup)

    from .generate import prefer_ipv4

    prefer_ipv4()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tok = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    except TypeError:   # transformers 5 reads ViSoBERT's BPE tokenizer.json only this way
        tok = PreTrainedTokenizerFast.from_pretrained(SENTIMENT_MODEL)
    id2label = AutoConfig.from_pretrained(SENTIMENT_MODEL).id2label          # not in our class order
    head = [{v.lower(): k for k, v in id2label.items()}[c] for c in CLASSES]
    collate = DataCollatorWithPadding(tok)

    def clean(t):
        return MENTION.sub(" @user ", str(t)).strip()

    def encode(texts, labels=None):
        items = []
        for i, t in enumerate(texts):
            item = dict(tok(clean(t), truncation=True, max_length=MAX_LEN))
            if labels is not None:
                item["labels"] = head[int(labels[i])]
            items.append(item)
        return items

    def train(texts, labels, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL).to(device)
        dl = DataLoader(encode(texts, labels), batch_size=BATCH, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        steps = EPOCHS * len(dl)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        model.train()
        for _ in range(EPOCHS):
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
    dev = load_dev("sentiment")
    y = dev["label"].map(CLASSES.index).to_numpy()
    corpus = load_corpus("sentiment")
    sims = {run: simulated(run) for run in runs}
    real_p, sim_p = [], {run: [] for run in runs}
    seed_dirs = sorted(Path(weights).glob("seed*")) if weights else []
    if weights:                          # the saved final model: the corpus labels and these come from one model
        from ..classifiers.finetune import predict_saved
        if not skip_real:
            real_p.append(predict_saved(weights, corpus["text"].tolist()))
        for run, sim in sims.items():
            sim_p[run].append(predict_saved(weights, sim["text"].tolist()))
    for seed in ([] if weights else SEEDS):
        model = train(dev["text"].tolist(), y, seed)
        real_p.append(predict(model, corpus["text"].tolist()))
        for run, sim in sims.items():
            sim_p[run].append(predict(model, sim["text"].tolist()))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"seed {seed} done, {time.time() - began:.0f} s", flush=True)

    def table(frame, probs):
        p = np.mean(probs, 0)
        out = frame.assign(label=[CLASSES[k] for k in p.argmax(1)])
        for k, c in enumerate(CLASSES):
            out[f"p_{c}"] = p[:, k].round(4)
        return out

    report = {"model": SENTIMENT_MODEL, "weights": weights, "seeds": [str(x) for x in (seed_dirs or SEEDS)],
              "epochs": EPOCHS, "lr": LR, "batch": BATCH,
              "max_len": MAX_LEN, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    if real_p:
        real = table(corpus[["id"]], real_p)
        real.to_csv(GENERATED / "real_sentiment_scores.csv", index=False, encoding=CSV_ENCODING)
        report["reproduction"] = non_dev_agreement("sentiment", real["id"], real["label"].to_numpy())
    for run, sim in sims.items():
        out = table(sim.drop(columns="text"), sim_p[run])
        out.to_csv(Path(run) / "sentiment_scores.csv", index=False, encoding=CSV_ENCODING)
        report[Path(run).name] = {"comments": len(out), **out["label"].value_counts(normalize=True).round(4).to_dict()}
    report["minutes"] = round((time.time() - began) / 60, 1)
    return report


def titles(path: Path) -> dict:
    """Clickbait probability of the original and the rewritten headlines under the final clickbait model
    (refitted on dev headlines, as for corpus_labels.csv). Writes <path stem>_check.csv next to the file."""
    from ..classifiers import clickbait as cb

    dev, yd = cb.load_dev_y()
    xd = cb.text_of(dev, False)
    tuned = cb.tune_in_domain(FINAL_CLICKBAIT, xd, yd, None, None)
    model = cb.fit_in_domain(FINAL_CLICKBAIT, xd, yd, None, None, tuned["C"])
    new = pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title"])
    arts["article_id"] = arts["article_id"].astype(str)
    d = new.merge(arts.rename(columns={"title": "original"}), on="article_id", how="left")
    if d["original"].isna().any():
        raise ValueError(f"unknown article ids in {path}")
    for col, name in (("original", "score_original"), ("title", "score_rewritten")):   # input: the headline only
        d[name] = np.round(model.predict_proba(d[col].fillna("").astype(str))[:, 1], 4)
    d["lower"] = d["score_rewritten"] < d["score_original"]
    d["below_threshold"] = d["score_rewritten"] < tuned["threshold"]
    d.to_csv(path.with_name(path.stem + "_check.csv"), index=False, encoding=CSV_ENCODING)
    return {"model": FINAL_CLICKBAIT, "threshold": round(tuned["threshold"], 4), "titles": len(d),
            "lower_than_original": int(d["lower"].sum()), "below_threshold": int(d["below_threshold"].sum()),
            "higher_than_original": int((d["score_rewritten"] > d["score_original"]).sum()),
            "original_below_threshold": int((d["score_original"] < tuned["threshold"]).sum()),
            "mean_original": round(float(d["score_original"].mean()), 4),
            "mean_rewritten": round(float(d["score_rewritten"].mean()), 4)}


CHECK = SIM_DIR / "label_check.csv"
CHECK_KEY = SIM_DIR / "label_check_key.csv"


def refuse_labelled(path: Path, columns: list[str]) -> None:
    if Path(path).exists():
        old = pd.read_csv(path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
        if (old[[c for c in columns if c in old]] != "").any().any():
            raise FileExistsError(f"{path} already has labels; delete it by hand to draw a new sample")


def check_sample(n: int = 200, run: str = DEFAULT_RUNS[0], sheet_path: Path = CHECK,
                 key_path: Path = CHECK_KEY) -> pd.DataFrame:
    """Blind sheet of n real and n simulated comments (see the module docstring)."""
    refuse_labelled(sheet_path, ["sentiment", "uncivil"])
    chosen = set(pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"])
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "text", "within_48h"])
    c = c[c["article_id"].astype(str).isin(chosen) & c["within_48h"]]
    real = c.sample(n, random_state=42).assign(source="real", key=lambda d: d["comment_id"].astype(str))
    sim = simulated(run)            # failed threads included, as when label_check.csv was drawn
    per = -(-n // sim["condition"].nunique())
    sim = (sim.groupby("condition").sample(per, random_state=42).head(n)
           .assign(source=lambda d: d["condition"], key=lambda d: d["article_id"] + "|" + d["condition"] + "|" + d["id"]))
    rows = pd.concat([real[["source", "key", "text"]], sim[["source", "key", "text"]]]).sample(frac=1, random_state=43)
    rows["id"] = [f"L{i:04d}" for i in range(1, len(rows) + 1)]
    Path(key_path).parent.mkdir(parents=True, exist_ok=True)
    Path(sheet_path).parent.mkdir(parents=True, exist_ok=True)
    rows[["id", "source", "key"]].to_csv(key_path, index=False, encoding=CSV_ENCODING)
    sheet = rows[["id", "text"]].assign(sentiment="", uncivil="")
    sheet.to_csv(sheet_path, index=False, encoding=CSV_ENCODING)
    return sheet


def boot_interval(values: dict[str, np.ndarray], stat, n: int = N_BOOT, seed: int = SEED) -> list[float]:
    """95% percentile interval of stat(resampled columns), resampling rows (comments) with replacement."""
    rng = np.random.default_rng(seed)
    size = len(next(iter(values.values())))
    draws = []
    for _ in range(n):
        i = rng.integers(0, size, size)
        draws.append(stat({k: v[i] for k, v in values.items()}))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def check_score(run: str = DEFAULT_RUNS[0], sheet_path: Path = CHECK, key_path: Path = CHECK_KEY,
                out_path: Path | None = None) -> dict:
    from sklearn.metrics import f1_score
    sheet = pd.read_csv(sheet_path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    key = pd.read_csv(key_path, dtype=str, encoding=CSV_ENCODING)
    d = sheet.merge(key, on="id")
    d["sentiment"], d["uncivil"] = d["sentiment"].str.strip(), d["uncivil"].str.strip()
    bad = d[~d["sentiment"].isin(CLASSES) | ~d["uncivil"].isin(["0", "1"])]
    if len(bad):
        raise ValueError(f"{len(bad)} rows without valid labels, e.g. {list(bad['id'][:5])}")
    rs = pd.read_csv(GENERATED / "real_sentiment_scores.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    ru = pd.read_csv(GENERATED / "real_incivility_scores.csv", dtype={"id": str}, encoding=CSV_ENCODING)
    keys = ["article_id", "condition", "id"]
    ss = pd.read_csv(Path(run) / "sentiment_scores.csv", dtype={k: str for k in keys}, encoding=CSV_ENCODING)
    su = pd.read_csv(Path(run) / "incivility_scores.csv", dtype={k: str for k in keys}, encoding=CSV_ENCODING)
    model_s = {**dict(zip(rs["id"], rs["label"])),
               **dict(zip(ss["article_id"] + "|" + ss["condition"] + "|" + ss["id"], ss["label"]))}
    model_u = {**dict(zip(ru["id"], ru["label"].astype(str))),
               **dict(zip(su["article_id"] + "|" + su["condition"] + "|" + su["id"], su["label"].astype(str)))}
    d["model_sentiment"], d["model_uncivil"] = d["key"].map(model_s), d["key"].map(model_u)
    stats = {
        "sentiment_macro_f1": lambda v: f1_score(v["s"], v["ms"], labels=CLASSES, average="macro", zero_division=0),
        "sentiment_agreement": lambda v: float(np.mean(v["s"] == v["ms"])),
        "p_neg_annotator": lambda v: float(np.mean(v["s"] == "neg")),
        "p_neg_model": lambda v: float(np.mean(v["ms"] == "neg")),
        "p_neg_model_minus_annotator": lambda v: float(np.mean(v["ms"] == "neg") - np.mean(v["s"] == "neg")),
        "uncivil_f1": lambda v: f1_score(v["u"], v["mu"], pos_label="1", zero_division=0),
        "p_uncivil_annotator": lambda v: float(np.mean(v["u"] == "1")),
        "p_uncivil_model": lambda v: float(np.mean(v["mu"] == "1")),
    }
    out = {**run_info(), "run": Path(run).name, "sheet": Path(sheet_path).name, "n": int(len(d)),
           "interval": "95% percentile bootstrap over comments", "by_source": {}}
    for name, g in [("real", d[d["source"] == "real"]), ("simulated", d[d["source"] != "real"]),
                    *[(c, g) for c, g in d[d["source"] != "real"].groupby("source")]]:
        v = {"s": g["sentiment"].to_numpy(), "ms": g["model_sentiment"].to_numpy(), "u": g["uncivil"].to_numpy(),
             "mu": g["model_uncivil"].to_numpy()}
        row = {"n": int(len(g))}
        for k, f in stats.items():
            row[k] = round(float(f(v)), 3)
            row[k + "_ci95"] = boot_interval(v, f)
        out["by_source"][name] = row
    real, sim = d[d["source"] == "real"], d[d["source"] != "real"]
    both = {"neg": np.concatenate([real["sentiment"] == "neg", sim["sentiment"] == "neg"]).astype(float),
            "sim": np.r_[np.zeros(len(real)), np.ones(len(sim))]}
    gap = lambda v: float(v["neg"][v["sim"] == 1].mean() - v["neg"][v["sim"] == 0].mean())
    out["p_neg_annotator_simulated_minus_real"] = {"difference": round(gap(both), 3),
                                                    "ci95": boot_interval(both, gap)}
    path = Path(out_path) if out_path else EVAL_DIR / "label_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def types_sample(n: int = 200, run: str = DEFAULT_RUNS[0], sheet_path: Path = TYPES_SHEET,
                 key_path: Path = TYPES_KEY, conditions: list[str] = TYPE_CONDITIONS, seed: int = 44) -> pd.DataFrame:
    """Blind comment-type sheet: n real and n simulated comments (n / len(conditions) per condition)."""
    refuse_labelled(sheet_path, ["type"])
    used = set()
    if CHECK_KEY.exists():
        used = set(pd.read_csv(CHECK_KEY, dtype=str, encoding=CSV_ENCODING)["key"])
    chosen = set(pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"])
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "article_id", "text", "within_48h"])
    c = c[c["article_id"].astype(str).isin(chosen) & c["within_48h"]].assign(key=lambda d: d["comment_id"].astype(str))
    real = c[~c["key"].isin(used)].sample(n, random_state=seed).assign(source="real")
    sim = simulated(run, include_failed=False)
    sim = sim[sim["condition"].isin(conditions)].assign(
        key=lambda d: d["article_id"] + "|" + d["condition"] + "|" + d["id"])
    sim = sim[~sim["key"].isin(used)]
    per = n // len(conditions)
    sim = sim.groupby("condition").sample(per, random_state=seed).assign(source=lambda d: d["condition"])
    rows = pd.concat([real[["source", "key", "text"]], sim[["source", "key", "text"]]]).sample(frac=1,
                                                                                                random_state=seed + 1)
    rows["id"] = [f"T{i:04d}" for i in range(1, len(rows) + 1)]
    for path in (sheet_path, key_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows[["id", "source", "key"]].to_csv(key_path, index=False, encoding=CSV_ENCODING)
    sheet = rows[["id", "text"]].assign(type="")
    sheet.to_csv(sheet_path, index=False, encoding=CSV_ENCODING)
    return sheet


def types_score(sheet_path: Path = TYPES_SHEET, key_path: Path = TYPES_KEY) -> tuple[pd.DataFrame, dict]:
    """Share of each comment type by source, with bootstrap intervals; simulated minus real."""
    sheet = pd.read_csv(sheet_path, dtype=str, encoding=CSV_ENCODING, keep_default_na=False)
    d = sheet.merge(pd.read_csv(key_path, dtype=str, encoding=CSV_ENCODING), on="id")
    d["type"] = d["type"].str.strip()
    bad = d[~d["type"].isin(TYPES)]
    if len(bad):
        raise ValueError(f"{len(bad)} rows without a valid type, e.g. {list(bad['id'][:5])}")
    groups = [("real", d[d["source"] == "real"]), ("simulated", d[d["source"] != "real"]),
              *[(c, g) for c, g in d[d["source"] != "real"].groupby("source")]]
    rows = []
    for name, g in groups:
        for t in TYPES:
            v = {"x": (g["type"] == t).to_numpy(float)}
            share = lambda v: float(v["x"].mean())
            rows.append({"source": name, "type": t, "n": len(g), "count": int(v["x"].sum()),
                         "share": round(share(v), 3), "ci95": boot_interval(v, share)})
    real, sim = d[d["source"] == "real"], d[d["source"] != "real"]
    for t in TYPES:
        v = {"x": np.r_[(real["type"] == t).to_numpy(float), (sim["type"] == t).to_numpy(float)],
             "sim": np.r_[np.zeros(len(real)), np.ones(len(sim))]}
        gap = lambda v: float(v["x"][v["sim"] == 1].mean() - v["x"][v["sim"] == 0].mean())
        ci = boot_interval(v, gap)
        rows.append({"source": "simulated_minus_real", "type": t, "n": len(d), "count": np.nan,
                     "share": round(gap(v), 3), "ci95": ci})
    table = pd.DataFrame(rows)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(EVAL_DIR / "comment_types.csv", index=False, encoding=CSV_ENCODING)
    wide = table.pivot(index="type", columns="source", values="share").reindex(TYPES)
    summary = {**run_info(), "sheet": Path(sheet_path).name, "n": int(len(d)), "types": TYPES,
               "interval": "95% percentile bootstrap over comments", "share_by_source": wide.to_dict(),
               "differs_from_real": table[(table["source"] == "simulated_minus_real")
                                          & table["ci95"].map(lambda c: c[0] > 0 or c[1] < 0)][
                   ["type", "share", "ci95"]].to_dict("records")}
    (EVAL_DIR / "comment_types.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                                 encoding="utf-8")
    return table, summary


def write_report(task: str, report: dict) -> None:
    """Merge into data/simulation/generated/<task>_labels.json: a run labelled later keeps the earlier entries."""
    path = GENERATED / f"{task}_labels.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(report)
    path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Label simulated comments with the final classifiers")
    p.add_argument("task", choices=["incivility", "sentiment", "titles", "check-sample", "check-score",
                                    "types-sample", "types-score"])
    p.add_argument("--titles", default=str(SIM_DIR / "rewritten_neutral.csv"), help="for `titles`")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="run folders holding threads.jsonl")
    p.add_argument("--weights", help="folder with seed*/ models from src.classifiers.finetune (GPU server)")
    p.add_argument("--skip-real", action="store_true", help="label the runs only; keep the real-comment scores")
    p.add_argument("--n", type=int, default=200, help="for the samples: comments per side")
    p.add_argument("--sheet", help="sheet CSV (check: data/simulation/label_check.csv, types: "
                                   "data/simulation/comment_types.csv)")
    p.add_argument("--key", help="key CSV (check: data/simulation/label_check_key.csv, types: "
                                 "data/simulation/comment_types_key.csv)")
    a = p.parse_args(argv)
    if a.task == "titles":
        print(json.dumps(titles(Path(a.titles)), indent=2, ensure_ascii=False))
        return 0
    if a.task in ("check-sample", "types-sample"):
        try:
            if a.task == "check-sample":
                sheet_path, key_path = Path(a.sheet or CHECK), Path(a.key or CHECK_KEY)
                sheet = check_sample(a.n, a.runs[0], sheet_path, key_path)
            else:
                sheet_path, key_path = Path(a.sheet or TYPES_SHEET), Path(a.key or TYPES_KEY)
                sheet = types_sample(a.n, a.runs[0], sheet_path, key_path)
        except FileExistsError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"wrote {sheet_path} ({len(sheet)} rows; key {key_path}); label it blind")
        return 0
    if a.task == "check-score":
        sheet_path = Path(a.sheet or CHECK)
        out = None if sheet_path == CHECK else EVAL_DIR / f"label_check_{sheet_path.stem}.json"
        print(json.dumps(check_score(a.runs[0], sheet_path, Path(a.key or CHECK_KEY), out), indent=2,
                         ensure_ascii=False))
        return 0
    if a.task == "types-score":
        _, summary = types_score(Path(a.sheet or TYPES_SHEET), Path(a.key or TYPES_KEY))
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
        return 0
    report = {**run_info(), **(incivility(a.runs, a.weights, a.skip_real) if a.task == "incivility"
                                else sentiment(a.runs, a.weights, a.skip_real))}
    write_report(a.task, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
