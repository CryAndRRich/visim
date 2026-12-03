"""Evaluation of the simulated threads against the real ones (reader simulation).

Sources per simulated article: the real thread (comments of the first 48 hours), the simulated threads of every
condition in the run (A to E, AR) and of extra runs (`--extra DIR:SUFFIX`, e.g. a larger model: its condition A
becomes source A_SUFFIX; `--extra DIR` keeps the condition names, e.g. the AR run), and four baselines without an LLM:
    retrieval      the real thread of an earlier article of the same category with the closest number of comments
                   (data/simulation/retrieval.csv; not chosen by content, and most of these articles are from the
                   second period)
    category_mean  per metric, the mean over earlier articles of the same category with at least 15 comments, outside
                   the simulated set (all such articles of the category when fewer than 5 are earlier)
    knn10          content: per metric, the mean over the KNN first-period articles (at least 15 comments, outside
                   the set) most similar to the article by the cosine of their E5 article vectors
                   (data/processed/article_embeddings.npz). The articles of examples_retrieved.csv are not used: they
                   were picked for one usable example comment, and most of them have fewer than 15 comments
    ridge          content: per metric, a ridge regression (standardized inputs, penalty by leave-one-out CV) on the
                   E5 article vector and the log number of comments (the simulated threads are given that number
                   too), trained on the same first-period articles, which were all published before the simulated ones
Threads flagged failed by the generator (unfinished after the retries) are left out unless --include-failed.

Thread metrics, computed the same way for every source:
    structure   reply_ratio, max_depth, structural_virality (real threads: recovered tree)
    content     mean_length (words), self_bleu_4 (mean BLEU-4 of each comment against the others of the thread,
                smoothed as in Texygen; high = repetitive wording), semantic_mean_cosine (mean pairwise cosine of
                multilingual E5 embeddings, from src.simulation.gpu_eval), cos_body and title_minus_body (mean
                cosine of the comments with the article body, and title minus body: comments about the headline
                rather than the article; real: data/processed/comment_relevance.parquet, simulated: <run>/relevance.csv)
    sentiment   p_neg (mean P(negative)), p_neg_hard (share labelled negative), p_uncivil (mean P(uncivil)),
                neg_reply_share (mean P(negative) of the replies), polarization (variance of P(pos) - P(neg)); labels
                of the final models, the same for real and simulated comments (data/simulation/generated/
                real_*_scores.csv and <run>/*_scores.csv)
Metrics whose inputs are missing are left out.

Tests (written to results/simulation_eval/):
    distribution.csv   real vs each source: Mann-Whitney U, Kolmogorov-Smirnov, Cliff's delta (source vs real) and,
                       on the same articles, the paired Wilcoxon signed-rank test with the median paired difference
                       (source - real); BH per test
    conditions.csv     per-article absolute error |source - real|; Wilcoxon signed-rank between sources (A vs B,
                       A vs C, A vs D, B vs D, A vs E, A vs each extra source, A vs C within clickbait and other
                       articles, A vs AR, AR vs D, each condition vs each baseline)
    spearman.csv       per metric and source, Spearman correlation with the real values over the articles
    spearman_diff.csv  paired bootstrap over articles of rho(condition) - rho(baseline), per metric: does a
                       condition rank the articles better than the baselines?
    discriminator.csv  real vs simulated comments, split by article (5-fold GroupKFold): style features + LR,
                       TF-IDF + LR, and TF-IDF + LR on plain text (lower case, no punctuation or digits: what is left
                       once the surface style is removed); AUC with a 95% interval from an article-level bootstrap.
                       Retrieval comments (real comments of other articles) are the control (AUC near 0.5). PhoBERT
                       rows are added from <run>/phobert_discriminator.csv (src.simulation.gpu_eval)
    discriminator_features.csv  standardized style coefficients and the strongest word n-grams of each side
    frechet.csv        Frechet distance between the E5 vectors of real and source comments (src.simulation.frechet,
    frechet_diff.csv   recomputed here from the saved vectors when they exist, else copied from the run folder):
                       Bayesian-bootstrap intervals over articles shared by all sources, paired differences between
                       sources, and the real split-half floor
    thread_metrics.csv one row per article and source
    metrics.json       means by source, AUCs, rankings better than a baseline, and the generation record of each run
                       (threads, failed threads, retried chunks and, for runs that keep them, rejections by problem,
                       per condition; run.json totals)
The headline rewrite scenario is evaluated by src.simulation.rewrite.

    python -m src.simulation.evaluate [--run data/simulation/generated/main] [--extra DIR[:SUFFIX] ...] [--include-failed]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, spearmanr, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..classifiers.common import CSV_ENCODING, N_BOOT, RESULTS_DIR, SEED, run_info
from ..features.structure import tree_metrics
from ..processing.snapshot import PROCESSED_DIR
from ..processing.trees import ROOT, reconstructed_parents
from .prompts import CONDITIONS as ALL_CONDITIONS, SIM_DIR, text_key

OUT = RESULTS_DIR / "simulation_eval"
GENERATED = SIM_DIR / "generated"
CONDITIONS = list(ALL_CONDITIONS)   # narrowed to the sources present by metric_table()
BASELINES = ["retrieval", "category_mean", "knn10", "ridge"]   # narrowed to the baselines built by metric_table()
KNN = 10
INCLUDE_FAILED = False   # keep threads the generator gave up on (set by --include-failed)
METRICS = ["reply_ratio", "max_depth", "structural_virality", "mean_length", "self_bleu_4", "semantic_mean_cosine",
           "cos_body", "title_minus_body", "p_neg", "p_neg_hard", "p_uncivil", "neg_reply_share", "polarization"]
RELEVANCE = PROCESSED_DIR / "comment_relevance.parquet"
PLAIN = re.compile(r"[^\w\s]|\d|_")
MIN_COMMENTS, MIN_EARLIER = 15, 5
Q = 0.05
MENTION = re.compile(r"@USER_[0-9a-f]+\s*:?", re.IGNORECASE)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
ABBREVIATIONS = {"ko", "k", "kg", "khg", "dc", "đc", "vs", "j", "r", "cx", "ng", "mn", "bt", "nc", "ns", "trc",
                 "ak", "z", "v", "ok", "oke", "mk", "mik", "e", "a", "ae", "ad"}


# ---------------------------------------------------------------- thread metrics

def self_bleu(texts: list[str], max_n: int = 4) -> float:
    """Mean BLEU-max_n of each comment against all other comments of the thread (Texygen's Self-BLEU, with
    smoothing method 1: a zero n-gram match counts 0.1). Comments without words are skipped."""
    toks = [list(text_key(t)) for t in texts]
    toks = [t for t in toks if t]
    if len(toks) < 2:
        return math.nan
    lens = np.array([len(t) for t in toks])
    counts = [[Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1)) for n in range(1, max_n + 1)] for t in toks]
    best = []                              # per n: n-gram -> (top count, its comment, second count)
    for n in range(max_n):
        top: dict = {}
        for j, doc in enumerate(counts):
            for g, c in doc[n].items():
                c1, o1, c2 = top.get(g, (0, -1, 0))
                top[g] = (c, j, c1) if c > c1 else (c1, o1, max(c2, c))
        best.append(top)
    scores = []
    for i, doc in enumerate(counts):
        log_p = 0.0
        for n in range(max_n):
            total = sum(doc[n].values())
            clipped = sum(min(c, best[n][g][0] if best[n][g][1] != i else best[n][g][2]) for g, c in doc[n].items())
            log_p += math.log((clipped if clipped else 0.1) / max(total, 1)) / max_n
        others = np.delete(lens, i)
        ref = others[np.lexsort((others, np.abs(others - lens[i])))[0]]   # closest length, shorter on ties
        bp = 1.0 if lens[i] > ref else math.exp(1 - ref / lens[i])
        scores.append(bp * math.exp(log_p))
    return float(np.mean(scores))


def thread_metrics(texts: list[str], parents: dict, p_pos: np.ndarray, p_neg: np.ndarray, sentiment: np.ndarray,
                   p_uncivil: np.ndarray) -> dict:
    """`parents` in the order of `texts` (comment id -> parent or ROOT)."""
    tree = tree_metrics(parents)
    reply = np.array([p != ROOT for p in parents.values()])
    p_neg = np.asarray(p_neg, float)
    return {"size": len(texts), "reply_ratio": float(reply.mean()),
            "max_depth": tree["max_depth"], "structural_virality": tree["structural_virality"],
            "mean_length": float(np.mean([len(str(t).split()) for t in texts])), "self_bleu_4": self_bleu(texts),
            "p_neg": float(p_neg.mean()), "p_neg_hard": float(np.mean(np.asarray(sentiment) == "neg")),
            "p_uncivil": float(np.mean(np.asarray(p_uncivil, float))),
            "neg_reply_share": float(p_neg[reply].mean()) if reply.any() else math.nan,
            "polarization": float(np.var(np.asarray(p_pos) - p_neg))}


def read_scores(path: Path, keys: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, dtype={k: str for k in keys}, encoding=CSV_ENCODING)


def real_comments() -> pd.DataFrame:
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet")
    c["key"] = c["comment_id"].astype(str)
    s = read_scores(GENERATED / "real_sentiment_scores.csv", ["id"]).rename(columns={"id": "key", "label": "sentiment"})
    u = read_scores(GENERATED / "real_incivility_scores.csv", ["id"]).rename(
        columns={"id": "key", "label": "uncivil", "score": "p_uncivil"})
    c = c[c["within_48h"]].merge(s, on="key", how="left").merge(u, on="key", how="left")
    if c["sentiment"].isna().any() or c["uncivil"].isna().any():
        raise ValueError("real comments without model scores; run src.simulation.label first")
    c["article_id"] = c["article_id"].astype(str)
    if RELEVANCE.exists():
        rel = pd.read_parquet(RELEVANCE).rename(columns={"comment_id": "key"})
        c = c.merge(rel.assign(key=rel["key"].astype(str)), on="key", how="left")
    return c


def relevance_means(g: pd.DataFrame) -> dict:
    if "cos_title" not in g or g["cos_title"].isna().all():
        return {}
    return {"cos_body": float(g["cos_body"].mean()), "title_minus_body": float((g["cos_title"] - g["cos_body"]).mean())}


def load_threads(run: Path, include_failed: bool | None = None) -> list[dict]:
    """Records of <run>/threads.jsonl, without the threads flagged failed unless include_failed (default:
    INCLUDE_FAILED)."""
    keep_failed = INCLUDE_FAILED if include_failed is None else include_failed
    with open(Path(run) / "threads.jsonl", encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if keep_failed or r.get("failed") is None]


def simulated_comments(run: Path) -> pd.DataFrame:
    rows = []
    for r in load_threads(run):
        rows += [{"article_id": r["article_id"], "condition": r["condition"], **c} for c in r["comments"]]
    keys = ["article_id", "condition", "id"]
    s = read_scores(run / "sentiment_scores.csv", keys).rename(columns={"label": "sentiment"})
    u = read_scores(run / "incivility_scores.csv", keys).rename(columns={"label": "uncivil", "score": "p_uncivil"})
    out = pd.DataFrame(rows).merge(s, on=keys, how="left").merge(u, on=keys, how="left")
    if out["sentiment"].isna().any() or out["uncivil"].isna().any():
        raise ValueError(f"simulated comments without labels; run src.simulation.label on {run}")
    return out


def real_table(comments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for aid, g in comments.groupby("article_id"):
        parents, _ = reconstructed_parents(g.to_dict("records"))
        parents = {cid: parents[cid] for cid in g["comment_id"]}
        rows.append({"article_id": aid, **thread_metrics(
            g["text"].tolist(), parents, g["p_pos"].to_numpy(), g["p_neg"].to_numpy(), g["sentiment"].to_numpy(),
            g["p_uncivil"].to_numpy()), **relevance_means(g)})
    out = pd.DataFrame(rows)
    path = GENERATED / "real_semantic.csv"
    if path.exists():
        out = out.merge(read_scores(path, ["article_id"]), on="article_id", how="left")
    return out


def simulated_table(sim: pd.DataFrame, run: Path, suffix: str = "") -> pd.DataFrame:
    rows = []
    for (aid, cond), g in sim.groupby(["article_id", "condition"]):
        parents = {c: (ROOT if p is None or (isinstance(p, float) and math.isnan(p)) else p)
                   for c, p in zip(g["id"], g["parent"])}
        rows.append({"article_id": aid, "source": cond, **thread_metrics(
            g["text"].tolist(), parents, g["p_pos"].to_numpy(), g["p_neg"].to_numpy(), g["sentiment"].to_numpy(),
            g["p_uncivil"].to_numpy())})
    out = pd.DataFrame(rows)
    for name in ("semantic.csv", "relevance.csv"):
        path = run / name
        if path.exists():
            extra = read_scores(path, ["article_id", "condition"]).rename(columns={"condition": "source"})
            if "cos_title" in extra:
                extra = extra.assign(title_minus_body=extra["cos_title"] - extra["cos_body"]).drop(columns="cos_title")
            out = out.merge(extra, on=["article_id", "source"], how="left")
    if suffix:
        out["source"] = out["source"] + "_" + suffix
    return out


def metric_names(table: pd.DataFrame) -> list[str]:
    return [m for m in METRICS if m in table and table[m].notna().any()]


def content_baselines(real_all: pd.DataFrame, chosen: pd.DataFrame, names: list[str]) -> list[pd.DataFrame]:
    """knn10 and ridge (see the module docstring); empty when the article vectors are missing."""
    from sklearn.linear_model import RidgeCV

    from ..features.embeddings import ARTICLE_VECTORS, load_article_vectors
    if not ARTICLE_VECTORS.exists():
        return []
    ids, body, _ = load_article_vectors()
    pos = {a: i for i, a in enumerate(ids)}
    pool = real_all[(real_all["period"] == "p1") & ~real_all["article_id"].isin(set(chosen["article_id"]))
                    & (real_all["size"] >= MIN_COMMENTS) & real_all["article_id"].isin(pos)].reset_index(drop=True)
    target = real_all.set_index("article_id").loc[[a for a in chosen["article_id"] if a in pos]].reset_index()
    if pool["published"].max() >= target["published"].min():
        raise ValueError("content baselines: a training article is not older than every simulated article")
    p_vec = body[[pos[a] for a in pool["article_id"]]].astype(np.float64)
    t_vec = body[[pos[a] for a in target["article_id"]]].astype(np.float64)
    cos = t_vec @ p_vec.T
    knn = []
    for i, a in enumerate(target["article_id"]):
        top = np.argsort(-cos[i])[:KNN]
        knn.append({"article_id": a, "source": "knn10", "n_used": KNN, **pool.loc[top, names].mean().to_dict()})
    x_tr = np.column_stack([p_vec, np.log1p(pool["size"].to_numpy(float))])
    x_te = np.column_stack([t_vec, np.log1p(target["size"].to_numpy(float))])
    ridge = pd.DataFrame({"article_id": target["article_id"], "source": "ridge", "n_used": len(pool)})
    for m in names:
        ok = pool[m].notna().to_numpy()
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 21))).fit(x_tr[ok], pool.loc[ok, m])
        ridge[m] = model.predict(x_te)
    return [pd.DataFrame(knn), ridge]


def metric_table(run: Path, extra: list[tuple[Path, str]] = ()) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                          pd.DataFrame, pd.DataFrame]:
    chosen = pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)
    retrieval = pd.read_csv(SIM_DIR / "retrieval.csv", dtype={"article_id": str, "baseline_article_id": str},
                            encoding=CSV_ENCODING)
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet",
                           columns=["article_id", "category", "published_at", "period"])
    arts["article_id"] = arts["article_id"].astype(str)
    arts["published"] = pd.to_datetime(arts["published_at"], utc=True)
    real_c = real_comments()
    sim_c = simulated_comments(run)
    real_all = real_table(real_c).merge(arts, on="article_id")
    ids = set(chosen["article_id"])
    sim_parts = [simulated_table(sim_c, run)]
    for path, suffix in extra:
        sim_parts.append(simulated_table(simulated_comments(path), path, suffix))
    CONDITIONS[:] = sorted({x for part in sim_parts for x in part["source"].unique()})
    by_id = real_all.set_index("article_id")
    parts = [real_all[real_all["article_id"].isin(ids)].assign(source="real"), *sim_parts]
    parts.append(retrieval[["article_id", "baseline_article_id"]].merge(
        real_all.rename(columns={"article_id": "baseline_article_id"}), on="baseline_article_id")
        .drop(columns="baseline_article_id").assign(source="retrieval"))
    outside = real_all[~real_all["article_id"].isin(ids) & (real_all["size"] >= MIN_COMMENTS)]
    means = []
    for a in chosen.itertuples():
        same = outside[outside["category"] == a.category]
        earlier = same[same["published"] < by_id.loc[a.article_id, "published"]]
        use = earlier if len(earlier) >= MIN_EARLIER else same
        means.append({"article_id": a.article_id, "source": "category_mean", "n_used": len(use),
                      **use[metric_names(real_all)].mean().to_dict()})
    parts.append(pd.DataFrame(means))
    names = [m for m in metric_names(real_all) if all(m in part for part in sim_parts)]
    parts += content_baselines(real_all, chosen, names)
    BASELINES[:] = [b for b in ["retrieval", "category_mean", "knn10", "ridge"]
                    if any((part["source"] == b).any() for part in parts[1 + len(sim_parts):])]
    table = pd.concat(parts, ignore_index=True)[["article_id", "source", "size", *names, "n_used"]]
    table = table.merge(chosen[["article_id", "category", "clickbait"]], on="article_id")
    return table, real_c[real_c["article_id"].isin(ids)], sim_c, retrieval


# ---------------------------------------------------------------- tests

def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def wide(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    return table.pivot(index="article_id", columns="source", values=metric)


def multipletests(p, alpha, method):
    from statsmodels.stats.multitest import multipletests as mt   # only needed for the tests, not on the server
    return mt(p, alpha=alpha, method=method)


def distribution_tests(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        for src in CONDITIONS + ["retrieval"]:
            d = w[["real", src]].dropna()
            x, y = d[src].to_numpy(), d["real"].to_numpy()
            diff = x - y
            try:
                p_w = wilcoxon(x, y).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p_w = math.nan
            rows.append({"metric": m, "source": src, "n": len(d), "median_real": np.median(y),
                         "median_source": np.median(x), "cliffs_delta": cliffs_delta(x, y),
                         "p_mannwhitney": mannwhitneyu(x, y, alternative="two-sided").pvalue,
                         "p_ks": ks_2samp(x, y).pvalue, "median_paired_difference": float(np.median(diff)),
                         "source_higher_share": float((diff > 0).mean()), "p_wilcoxon": p_w})
    out = pd.DataFrame(rows)
    for col in ("p_mannwhitney", "p_ks", "p_wilcoxon"):
        out[col + "_bh"] = multipletests(out[col], alpha=Q, method="fdr_bh")[1]
    return out


def condition_tests(table: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon signed-rank on the per-article absolute errors of two sources."""
    present = set(table["source"])
    pairs = [("A", "B", "all"), ("A", "C", "all"), ("A", "C", "clickbait"), ("A", "C", "other"), ("A", "D", "all"),
             ("B", "D", "all"), ("A", "E", "all"), ("A", "AR", "all"), ("AR", "D", "all")]
    pairs += [("A", c, "all") for c in CONDITIONS if "_" in c]
    pairs = [x for x in pairs if x[0] in present and x[1] in present]
    pairs += [(c, b, "all") for c in CONDITIONS for b in BASELINES]
    clickbait = table.drop_duplicates("article_id").set_index("article_id")["clickbait"]
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        err = w.drop(columns="real").sub(w["real"], axis=0).abs()
        for a, b, group in pairs:
            d = err[[a, b]].dropna()
            if group != "all":
                d = d[clickbait.reindex(d.index).eq(1 if group == "clickbait" else 0)]
            diff = d[a] - d[b]
            try:
                p = wilcoxon(d[a], d[b]).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p = math.nan
            rows.append({"metric": m, "source_a": a, "source_b": b, "articles": group, "n": len(d),
                         "mae_a": d[a].mean(), "mae_b": d[b].mean(), "median_error_a": d[a].median(),
                         "median_error_b": d[b].median(), "a_better_share": float((diff < 0).mean()), "p": p})
    out = pd.DataFrame(rows)
    ok = out["p"].notna()
    out["p_bh"] = np.nan
    out.loc[ok, "p_bh"] = multipletests(out.loc[ok, "p"], alpha=Q, method="fdr_bh")[1]
    return out


def spearman_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        for src in CONDITIONS + BASELINES:
            d = w[["real", src]].dropna()
            rho, p = spearmanr(d[src], d["real"]) if d[src].nunique() > 1 else (math.nan, math.nan)
            rows.append({"metric": m, "source": src, "n": len(d), "rho": rho, "p": p})
    out = pd.DataFrame(rows)
    ok = out["p"].notna()
    out["p_bh"] = np.nan
    out.loc[ok, "p_bh"] = multipletests(out.loc[ok, "p"], alpha=Q, method="fdr_bh")[1]
    return out


def spearman_diff(table: pd.DataFrame) -> pd.DataFrame:
    """Paired bootstrap over articles of rho(condition) - rho(baseline) for every metric."""
    rng = np.random.default_rng(SEED)
    rows = []
    for m in metric_names(table):
        w = wide(table, m)
        for c in CONDITIONS:
            for b in BASELINES:
                d = w[["real", c, b]].dropna()
                if len(d) < 10 or d[c].nunique() < 2 or d[b].nunique() < 2:
                    continue
                x = d.to_numpy()
                rho = lambda v: spearmanr(v[:, 1], v[:, 0])[0] - spearmanr(v[:, 2], v[:, 0])[0]
                boot = []
                for _ in range(N_BOOT):
                    v = x[rng.integers(0, len(x), len(x))]
                    if len(np.unique(v[:, 1])) > 1 and len(np.unique(v[:, 2])) > 1:
                        boot.append(rho(v))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({"metric": m, "source": c, "baseline": b, "n": len(d), "rho_source":
                             spearmanr(d[c], d["real"])[0], "rho_baseline": spearmanr(d[b], d["real"])[0],
                             "difference": rho(x), "ci_low": lo, "ci_high": hi,
                             "source_better": bool(lo > 0), "baseline_better": bool(hi < 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- real vs simulated discriminator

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
    """Lower case without punctuation, digits or mentions: only the words remain."""
    return " ".join(PLAIN.sub(" ", MENTION.sub(" ", str(text)).lower()).split())


def discriminator_sets(run: Path) -> dict[str, pd.DataFrame]:
    """Per opponent (A, B, C, retrieval): the real comments of the simulated articles (y = 0) and the
    opponent's comments (y = 1), keyed by the simulated article (for the split by article). The retrieval
    opponent is the real thread of the retrieval-baseline article."""
    chosen = set(pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"])
    retrieval = pd.read_csv(SIM_DIR / "retrieval.csv", dtype={"article_id": str, "baseline_article_id": str},
                            encoding=CSV_ENCODING)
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
                if model_name == "tfidf_lr":   # word n-grams only; the strongest of each side
                    f = pd.concat([f.nlargest(15, "coefficient"), f.nsmallest(15, "coefficient")])
                features.append(f)
    return pd.DataFrame(rows), pd.concat(features, ignore_index=True)


def gpu_discriminator(path: Path) -> pd.DataFrame:
    """AUC and article-bootstrap interval of the out-of-fold scores written by src.simulation.gpu_eval."""
    s = pd.read_csv(path, dtype={"article_id": str}, encoding=CSV_ENCODING)
    rows = []
    for (name, model), d in s.groupby(["versus", "model"], sort=False):
        y, score = d["y"].to_numpy(), d["score"].to_numpy()
        lo, hi = article_bootstrap_auc(y, score, d["article_id"].to_numpy())
        rows.append({"versus": name, "model": model, "comments_real": int((y == 0).sum()),
                     "comments_other": int((y == 1).sum()), "auc": roc_auc_score(y, score), "ci_low": lo,
                     "ci_high": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def generation_record(run_dir: Path) -> dict:
    """Per condition: threads, failed threads, retried chunks, ids stripped and rejections by problem (runs made
    before threads.jsonl kept them have only the run total of run.json)."""
    from .generate import rejected_by_condition
    with open(Path(run_dir) / "threads.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    out = {"by_condition": rejected_by_condition(records)}
    path = Path(run_dir) / "run.json"
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        problems = info.get("problems_this_run", {})
        out["run_total"] = {"model": info.get("model"), "temperature": info.get("temperature"),
                            "retries": info.get("retries"), "failed": info.get("failed"),
                            "repeats_rejected": problems.get("repeats an earlier comment"),
                            "non_vietnamese_rejected": problems.get("non-Vietnamese characters"),
                            "invalid_json": problems.get("invalid json")}
    return out


def frechet_outputs(run_dir: Path, extra: list[tuple[Path, str]]) -> dict[str, pd.DataFrame]:
    """Frechet tables of the run folder. They are recomputed from the saved E5 vectors only when the vectors exist
    and a table is missing or older than one of the vector files (the GPU server writes the tables right after the
    vectors, so a copied run folder is reused instead of repeating the bootstrap)."""
    from . import frechet as fr
    if fr.available(run_dir, extra):
        vectors = [fr.REAL_VECTORS, *[Path(p) / fr.VECTORS for p in [run_dir, *[e[0] for e in extra]]]]
        tables = [run_dir / "frechet.csv", run_dir / "frechet_diff.csv"]
        newest = max(v.stat().st_mtime for v in vectors)
        if not all(t.exists() and t.stat().st_mtime >= newest for t in tables):
            fr.run(run_dir, extra, INCLUDE_FAILED)
    return {name: pd.read_csv(run_dir / name, encoding=CSV_ENCODING)
            for name in ("frechet.csv", "frechet_diff.csv") if (run_dir / name).exists()}


def run(run_dir: Path, extra: list[tuple[Path, str]] = ()) -> dict:
    table = metric_table(run_dir, extra)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {"thread_metrics.csv": table, "distribution.csv": distribution_tests(table),
               "conditions.csv": condition_tests(table), "spearman.csv": spearman_table(table),
               "spearman_diff.csv": spearman_diff(table)}
    outputs["discriminator.csv"], outputs["discriminator_features.csv"] = discriminator(run_dir)
    phobert = run_dir / "phobert_discriminator.csv"
    if phobert.exists():
        outputs["discriminator.csv"] = pd.concat([outputs["discriminator.csv"], gpu_discriminator(phobert)],
                                                 ignore_index=True)
    outputs.update(frechet_outputs(run_dir, extra))
    for name, df in outputs.items():
        df.round(4).to_csv(OUT / name, index=False, encoding=CSV_ENCODING)
    means = table.groupby("source")[metric_names(table)].mean().round(4)
    summary = {**run_info(), "run": run_dir.name, "extra": [f"{p}:{s}" for p, s in extra],
               "include_failed": INCLUDE_FAILED, "baselines": list(BASELINES),
               "articles": int(table["article_id"].nunique()), "sources": sorted(table["source"].unique()),
               "mean_by_source": means.to_dict("index"),
               "discriminator_auc": outputs["discriminator.csv"].round(3).to_dict("records"),
               "spearman_better_than_baseline": outputs["spearman_diff.csv"].query("source_better")[
                   ["metric", "source", "baseline", "difference"]].round(3).to_dict("records")
               if len(outputs["spearman_diff.csv"]) else [],
               "generation": {p.name if not s else f"{p.name}:{s}": generation_record(p)
                              for p, s in [(run_dir, ""), *extra]}}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def parse_extra(values: list[str]) -> list[tuple[Path, str]]:
    """DIR:SUFFIX (sources named CONDITION_SUFFIX) or DIR (sources keep the condition names)."""
    out = []
    for v in values or []:
        path, sep, suffix = v.rpartition(":")
        if not sep:
            path, suffix = v, ""
        if not path or (sep and not suffix):
            raise SystemExit(f"--extra expects DIR or DIR:SUFFIX, got {v}")
        out.append((Path(path), suffix))
    return out


def main(argv=None) -> int:
    global INCLUDE_FAILED
    p = argparse.ArgumentParser(description="Evaluate simulated threads against the real ones")
    p.add_argument("--run", default=str(GENERATED / "main"))
    p.add_argument("--extra", nargs="*", default=[], help="DIR[:SUFFIX] of further runs, e.g. "
                                                          "data/simulation/generated/scale:14b")
    p.add_argument("--include-failed", action="store_true", help="keep the threads the generator gave up on")
    a = p.parse_args(argv)
    INCLUDE_FAILED = a.include_failed
    summary = run(Path(a.run), parse_extra(a.extra))
    print(pd.DataFrame(summary["mean_by_source"]).T.to_string())
    print(pd.DataFrame(summary["discriminator_auc"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
