# Real or simulated readers? Mining Vietnamese news comments and evaluating LLM-generated discussions

The project mines 68,945 reader comments on 4,155 VnExpress articles (clickbait headlines, reply structure, sentiment and incivility) and compares real threads with threads written by Qwen2.5.

## Data and layout

| Period | Articles published | Articles | Comments | Frozen |
|---|---|---|---|---|
| `p1` | from 24/09/2026 | 1,244 | 20,468 | 13/10/2026 |
| `p2` | mid-October to 29/11/2026 | 2,911 | 48,477 | 30/11/2026 |
| Total | | 4,155 | 68,945 | |

Five sections are covered: News, Business, World, Law and Entertainment. Thread metrics use the comments of the first 48 hours after publication.

```
visim/
├── assets/                 report and slides (PDF)
├── data/
│   ├── external/           public datasets: ViClickbait-2025, UIT-ViCTSD
│   ├── processed/          articles, comments, reply trees, users, thread metrics, article embeddings
│   ├── simulation/         simulated articles, style examples, baselines, rewritten headlines, blind checks
│   │   └── generated/      generated threads and their scores, one folder per run
│   └── tasks/              per task: dev, test and train sets, labels of the whole corpus
├── notebooks/              GPU notebooks of the classifier ladders (PhoBERT, ViSoBERT, Qwen)
├── scripts/
│   └── fetch_data.py       downloads the public datasets
├── src/
│   ├── crawler/            polite crawler for articles and comments
│   ├── processing/         anonymisation, data freeze, reply-tree reconstruction
│   ├── features/           tree metrics, user and reply graphs, E5 embeddings
│   ├── classifiers/        clickbait, sentiment and incivility models
│   ├── analysis/           thread sentiment, clickbait effect, early controversy
│   └── simulation/         prompts, generation, labelling and evaluation of simulated threads
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup and run

Python 3.9 or later, run from the repo root. The GPU steps also need `torch`, `transformers` and `vllm` (generation used vLLM 0.33.0 on a 48 GB card).

`data/` already holds the frozen data, the final labels and the generated threads, so the CPU analyses run directly on a fresh clone:

```bash
pip install -r requirements.txt
python -m src.features.structure                 # reply trees and structure metrics -> data/processed/
python -m src.features.user_graph                # user-article graph, Louvain communities
python -m src.features.reply_graph               # reply graph: PageRank, HITS, community detection (about 2 min)
python -m src.analysis.thread_sentiment          # negativity, incivility, polarisation per thread
python -m src.analysis.clickbait_effect          # clickbait vs. regular threads -> results/clickbait_effect/
python -m src.analysis.controversy --skip-ablations   # early controversy -> results/controversy/ (without the flag about 40 min)
python -m src.simulation.evaluate --extra data/simulation/generated/scale:scale data/simulation/generated/temp10:temp10 data/simulation/generated/ar   # real vs. simulated -> results/simulation_eval/ (slow, 15 min or more on a laptop)
python -m src.simulation.rewrite evaluate        # effect of rewritten headlines, compared with results/clickbait_effect/
python -m src.simulation.transfer                # controversy model applied to simulated threads
```

`<task>` below is `clickbait`, `sentiment` or `incivility`. Every module lists its options with `--help`.

## Collecting data

```bash
python -m src.crawler.run daily --exclude-processed --pages 60   # new articles, and comments of articles older than 48 hours
python -m src.crawler.run stats                                  # what has been collected
python -m src.processing.snapshot --merge --period p3 --min-published 2026-11-30   # add a new period to data/processed/
python -m src.processing.edge_check sample --period p2           # sample reconstructed reply edges to check
```

VnExpress returns two-level threads. Deeper levels are recovered from mention tags: a reply that mentions a user is attached to the latest earlier comment of that user in the thread. Of 100 sampled edges that were checked, 98 were correct and 2 could not be judged.

## Classifiers

```bash
python scripts/fetch_data.py                              # public datasets -> data/external/
python -m src.classifiers.data                            # train sets and corpora -> data/tasks/
python -m src.classifiers.<task> ladder                   # baselines and classical models, cross-validated on dev
python -m src.classifiers.annotate test-score <task>      # score the final labels on the held-out test set
python -m src.classifiers.report_extras test-classical <task>   # best classical model on the test set
python -m src.classifiers.report_extras test-extras <task>      # errors and calibration
```

`test-score` reads the threshold from `results/<task>/final.json`, so on a fresh clone the three final models have to be trained and applied first (GPU):

```bash
python -m src.classifiers.finetune clickbait --model vinai/phobert-base-v2 --with-train --name phobert_vc_dev --epochs 4 --batch 32 --max-len 64
python -m src.classifiers.finetune sentiment --model 5CD-AI/Vietnamese-Sentiment-visobert --name visobert_ft --epochs 4 --batch 16 --max-len 256
python -m src.classifiers.finetune incivility --model vinai/phobert-base-v2 --segment --name phobert_dev --epochs 4 --batch 16 --max-len 192
python -m src.classifiers.clickbait final --from-file results/clickbait/server/corpus_scores_phobert_vc_dev.csv   # -> data/tasks/clickbait/corpus_labels.csv
python -m src.classifiers.sentiment final --from-file results/sentiment/server/corpus_scores_visobert_ft.csv
python -m src.classifiers.incivility final --config phobert_dev --from-file results/incivility/server/corpus_scores_phobert_dev.csv --prevalence-threshold
```

Final models on the held-out test sets (labelled blind, scored on 30/11/2026):

| Task | Model | Metric | Test items | Test | Test AUC | Best classical model |
|---|---|---|---|---|---|---|
| Clickbait | PhoBERT | F1 | 400 | 0.432 | 0.880 | 0.400 |
| Sentiment | ViSoBERT | macro-F1 | 400 | 0.724 | - | 0.598 |
| Incivility | PhoBERT | F1 | 800 | 0.490 | 0.897 | 0.196 |

## Clickbait effect

`src.analysis.clickbait_effect` compares 416 clickbait articles with 3,608 regular ones (Cliff's delta, equivalence tests), then pairs each clickbait article with the most similar regular article of the same section published at most 7 days apart.

| Metric | Median, clickbait / regular | Cliff's delta | Paired delta |
|---|---|---|---|
| Thread size | 8 / 6 | 0.126 | 0.024 |
| Negativity | 0.414 / 0.391 | 0.079 | 0.062 |

After matching no metric differs significantly. Thread size is equivalent to zero; for negativity a small effect cannot be excluded.

## Early controversy

`src.analysis.controversy` predicts from the first ten comments whether the rest of a thread becomes controversial. It uses the 1,217 articles with at least 15 comments: the 913 earliest for training, the 304 latest for testing.

| Model | Test AUC |
|---|---|
| Negativity of the first ten comments | 0.675 |
| Logistic regression, all features | 0.727 |
| Graph network on the early reply tree (GCN) | 0.730 |
| Logistic regression + E5 of the early comments | 0.757 |
| Logistic regression + TF-IDF of the early comments | 0.762 |

```bash
python -m src.analysis.controversy --skip-ablations --label-full     # label from the whole thread (shows the leak)
python -m src.analysis.controversy --skip-ablations --label volume   # predict future volume instead
python -m src.analysis.controversy_gnn vectors                       # E5 vectors of the early comments (GPU)
python -m src.analysis.controversy_gnn run                           # GCN and GraphSAGE (GPU)
python -m src.analysis.report_extras                                 # paired tests and calibration, after controversy
```

## Reader simulation

The simulation covers 200 articles of the second period (111 clickbait, 89 regular). Each condition generates as many comments as the real thread has.

| Condition | Run folder | Prompt |
|---|---|---|
| `A` | `main` | title, sapo and body |
| `B` | `main` | article and 10 real comments of the same section |
| `C` | `main` | title only |
| `D` | `main` | article, 10 real comments of the most similar earlier articles, and a sentence on replies |
| `AR` | `ar` | article and the sentence on replies |
| `A`, Qwen2.5-14B | `scale` | as `A`, larger model |
| `A`, temperature 1.0 | `temp10` | as `A`, more random sampling |
| `A`, `C`, rewritten headlines | `rewrite/<version>_r<0-2>` | original, neutral and clickbait headline, three repetitions |

```bash
python -m src.features.embeddings                # E5 vectors of articles and comments (GPU)
python -m src.simulation.sample                  # articles, style examples, baselines -> data/simulation/
python -m src.simulation.rewrite sheets          # sheets for the rewritten headlines, to be filled in
python -m src.simulation.prompts preview <article_id> A   # show one prompt
python -m src.simulation.generate download       # model weights into the Hugging Face cache
python -m src.simulation.generate run --out data/simulation/generated/main --conditions A B C D   # resumes when interrupted (GPU)
python -m src.simulation.generate run --out data/simulation/generated/ar --conditions AR
python -m src.simulation.generate run --out data/simulation/generated/temp10 --conditions A --temperature 1.0
python -m src.simulation.generate run --out data/simulation/generated/scale --conditions A --model Qwen/Qwen2.5-14B-Instruct-AWQ --gpu-memory 0.5 --max-model-len 32768
python -m src.simulation.generate run --out data/simulation/generated/rewrite/neutral_r0 --conditions A C --titles data/simulation/rewritten_neutral.csv --max-comments 30 --seed-offset 0
python -m src.simulation.label sentiment --weights results/models/sentiment/visobert_ft --runs data/simulation/generated/main     # (GPU)
python -m src.simulation.label incivility --weights results/models/incivility/phobert_dev --runs data/simulation/generated/main   # after incivility final (GPU)
python -m src.simulation.gpu_eval                # semantic similarity, Frechet distance, PhoBERT discriminator (GPU)
```

`sample` overwrites the committed files in `data/simulation/`; it selects the same 200 articles and the same examples.

Mean metrics of the real threads and of the main conditions:

| Threads | Reply ratio | Max depth | Negativity | Incivility | Negative replies | Self-BLEU-4 |
|---|---|---|---|---|---|---|
| Real | 0.413 | 3.66 | 0.460 | 0.081 | 0.435 | 0.110 |
| `A` | 0.349 | 2.49 | 0.248 | 0.022 | 0.138 | 0.464 |
| `B` | 0.315 | 2.47 | 0.245 | 0.023 | 0.124 | 0.458 |
| `C` | 0.319 | 2.53 | 0.227 | 0.023 | 0.114 | 0.462 |
| `D` | 0.372 | 2.57 | 0.253 | 0.024 | 0.165 | 0.467 |
| `AR` | 0.464 | 3.03 | 0.235 | 0.023 | 0.158 | 0.444 |
| `A`, 14B | 0.305 | 2.49 | 0.290 | 0.022 | 0.154 | 0.490 |
| `A`, temperature 1.0 | 0.384 | 2.69 | 0.253 | 0.024 | 0.172 | 0.265 |

Articles are ranked by negativity with a Spearman correlation of 0.61 (`A`), no better than averaging the 10 most similar earlier articles (0.59). Rewriting the headlines changes no metric significantly.

## Data rules and limitations

- User ids are stored as HMAC-SHA256 hashes cut to 12 characters. Display names and avatars are never stored, and phone numbers and email addresses in comments are masked.
- The crawler follows robots.txt, waits at least 1.5 seconds between requests over one connection, and stops at HTTP 403 or 429. The comment interface is unofficial and may change.
- VnExpress moderates comments before publication, so the labels cover incivility rather than toxicity.
- The dev and test labels follow a written annotation guideline. A second blind pass over 100 dev items per task gives Cohen's kappa of 0.80 (clickbait), 0.73 (sentiment) and 0.75 (incivility).
- The clickbait model finds 16 of the 45 clickbait headlines in the test set, so the clickbait comparison may be diluted.
- One newspaper, one model family and Vietnamese only.

## License

MIT, see `LICENSE`. The comments were public on VnExpress and are anonymised.