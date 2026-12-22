from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..classifiers.common import CSV_ENCODING, N_BOOT, SEED
from ..processing.anonymize import MENTION
from ..processing.snapshot import PROCESSED_DIR
from .prompts import chosen_articles, retrieval_baseline, text_key
from .thread_table import load_threads

PLAIN = re.compile(r"[^\w\s]|\d|_")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
ABBREVIATIONS = {"ko", "k", "kg", "khg", "dc", "đc", "vs", "j", "r", "cx", "ng", "mn", "bt", "nc", "ns", "trc",
                 "ak", "z", "v", "ok", "oke", "mk", "mik", "e", "a", "ae", "ad"}


def style_features(texts: pd.Series) -> pd.DataFrame:
    rows = []
    for t in texts.astype(str):
        words = t.split()
        n = max(len(words), 1)
        letters = [ch for ch in t if ch.isalpha()]
        toks = text_key(t)
        rows.append({
            "log_words": math.log1p(len(words)), "mean_word_length": np.mean([len(w) for w in words]) if words else 0,
            "exclamations": t.count("!"), "questions": t.count("?"), "ellipsis": int("..." in t or "…" in t),
            "emoji": len(EMOJI.findall(t)), "mention": int(bool(MENTION.search(t))),
            "digits_share": sum(ch.isdigit() for ch in t) / max(len(t), 1),
            "upper_share": sum(ch.isupper() for ch in letters) / max(len(letters), 1),
            "no_diacritic_share": sum(w.isascii() for w in toks) / max(len(toks), 1),
            "abbreviation_share": sum(w in ABBREVIATIONS for w in toks) / max(len(toks), 1),
            "starts_upper": int(bool(t[:1].isupper())), "ends_punctuation": int(t.rstrip()[-1:] in ".!?…"),
            "sentences": len(re.findall(r"[.!?…]+", t)), "commas": t.count(",") / n,
        })
    return pd.DataFrame(rows)


def tfidf_model():
    return make_pipeline(
        FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                      ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True))]),
        LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=SEED))


def style_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))


def article_bootstrap_auc(y: np.ndarray, score: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    index = pd.Series(np.arange(len(y))).groupby(groups).apply(np.array).tolist()
    aucs = []
    for _ in range(N_BOOT):
        take = np.concatenate([index[k] for k in rng.integers(0, len(index), len(index))])
        if len(np.unique(y[take])) == 2:
            aucs.append(roc_auc_score(y[take], score[take]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def plain(text: str) -> str:
    return " ".join(PLAIN.sub(" ", MENTION.sub(" ", str(text)).lower()).split())


def discriminator_sets(run: Path) -> dict[str, pd.DataFrame]:
    chosen = set(chosen_articles()["article_id"])
    retrieval = retrieval_baseline()
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["article_id", "text", "within_48h"])
    c = c[c["within_48h"]].drop(columns="within_48h")
    c["article_id"] = c["article_id"].astype(str)
    real = c[c["article_id"].isin(chosen)].assign(y=0)
    sides = {}
    for r in load_threads(run):
        sides.setdefault(r["condition"], []).extend((r["article_id"], x["text"]) for x in r["comments"])
    sides = {k: pd.DataFrame(v, columns=["article_id", "text"]) for k, v in sorted(sides.items())}
    sides["retrieval"] = retrieval[["article_id", "baseline_article_id"]].merge(
        c.rename(columns={"article_id": "baseline_article_id"}), on="baseline_article_id")[["article_id", "text"]]
    out = {}
    for name, other in sides.items():
        d = pd.concat([real, other.assign(y=1)], ignore_index=True)
        out[name] = d[d["article_id"].isin(set(other["article_id"]))].reset_index(drop=True)
    return out


def discriminator(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, features = [], []
    for name, d in discriminator_sets(run).items():
        text = d["text"].astype(str).map(lambda t: MENTION.sub(" @user ", t))
        y, groups = d["y"].to_numpy(), d["article_id"].to_numpy()
        inputs = {"style_lr": (style_model, style_features(d["text"])), "tfidf_lr": (tfidf_model, text),
                  "tfidf_lr_plain": (tfidf_model, d["text"].map(plain))}
        for model_name, (make, x) in inputs.items():
            score = np.zeros(len(d))
            for fit, test in GroupKFold(5).split(x, y, groups):
                m = make().fit(x.iloc[fit], y[fit])
                score[test] = m.predict_proba(x.iloc[test])[:, 1]
            lo, hi = article_bootstrap_auc(y, score, groups)
            rows.append({"versus": name, "model": model_name, "comments_real": int((y == 0).sum()),
                         "comments_other": int((y == 1).sum()), "auc": roc_auc_score(y, score), "ci_low": lo,
                         "ci_high": hi})
            if name != "retrieval" and model_name != "tfidf_lr_plain":
                m = make().fit(x, y)
                lr = m[-1]
                if model_name == "style_lr":
                    names = list(x.columns)
                else:
                    names = list(m[0].transformer_list[0][1].get_feature_names_out())
                coef = lr.coef_[0][:len(names)]
                f = pd.DataFrame({"versus": name, "model": model_name, "feature": names, "coefficient": coef})
                if model_name == "tfidf_lr":
                    f = pd.concat([f.nlargest(15, "coefficient"), f.nsmallest(15, "coefficient")])
                features.append(f)
    return pd.DataFrame(rows), pd.concat(features, ignore_index=True)


def gpu_discriminator(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)
    rows = []
    for (name, model), d in s.groupby(["versus", "model"], sort=False):
        y, score = d["y"].to_numpy(), d["score"].to_numpy()
        lo, hi = article_bootstrap_auc(y, score, d["article_id"].to_numpy())
        rows.append({"versus": name, "model": model, "comments_real": int((y == 0).sum()),
                     "comments_other": int((y == 1).sum()), "auc": roc_auc_score(y, score), "ci_low": lo,
                     "ci_high": hi})
    return pd.DataFrame(rows)
