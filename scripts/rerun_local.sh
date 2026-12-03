#!/usr/bin/env bash
# Second round of the pipeline, steps that run on the laptop (CPU). One stage per call:
#     bash scripts/rerun_local.sh <stage>
# Stages in order (the GPU stages of scripts/rerun_server.sh sit between them; see the runbook):
#     crawl-probe   short crawl into a temporary folder: how deep the category pages go
#     crawl         collect the second period into data/raw/ (long; prints the log path)
#     merge         append data/raw/ to data/processed/ as period p2
#     structure     trees, thread metrics, user and reply graphs, task corpora, edge-check sample of p2
#     labels-0      current final models on the new corpus (clickbait, incivility; sentiment runs on the server)
#     sheets        test sheets, second-annotation sheets, dev extension sheets      -> STOP: label them blind
#     extend        merge the labelled extensions into dev, rerun the CPU ladders
#     labels        final corpus labels (needs the server fine-tuning outputs), test scores, agreement
#     threads       thread metrics (needs the server embeddings), headline-complaint check sheet
#     effect        clickbait effect
#     controversy   early controversy: main setting, whole-thread label (all and >= 15 comments), volume label,
#                   first-setting check on period p1, period p2 only (the server stage c-controversy is the same)
#     extras        extra analyses of saved results: classifier test errors, calibration, classical models on
#                   the test set, fair dev scores, label drift between periods; structure and graphs by period;
#                   early controversy paired tests, calibration and category errors (after controversy and the
#                   server stage s-gnn)
#     sim-sample    articles, pilot, examples, personas, baselines, rewrite title sheets  -> STOP: write titles
#     sim-titles    check the rewritten titles with the clickbait model
#     sim-label     incivility labels of the simulated runs (only when the final incivility model is TF-IDF)
#     sim-eval      evaluation, controversy transfer, rewrite scenario, classifier-check sheet (drawn only when
#                   none is labelled yet) -> STOP: label it
#     sim-frechet   Frechet tables from the saved E5 vectors (no GPU; sim-eval also does it)
#     sim-types     blind comment-type sheet (TYPES_SHEET, default data/simulation/comment_types.csv) -> STOP: label it
#     sim-check     score the classifier check and, when labelled, the comment types
#     test          unit tests
# Nothing here deletes data; the runbook says when to remove data/raw/ by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/usr/bin/python3}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
GEN=data/simulation/generated
LOGS=${LOGS:-logs}
PAGES=${PAGES:-60}          # category pages to scan; set from the probe
MIN_PUBLISHED=${MIN_PUBLISHED:-2026-10-11}
TYPES_SHEET=${TYPES_SHEET:-data/simulation/comment_types.csv}
stage=${1:-}

run() { echo "+ $*"; "$@"; }

extra_runs() {   # extra runs over the simulated articles, as DIR[:SUFFIX] (AR keeps its condition name)
    local out=""
    for d in $GEN/scale* $GEN/temp*; do [ -f "$d/threads.jsonl" ] && out="$out $d:$(basename "$d")"; done
    [ -f "$GEN/ar/threads.jsonl" ] && out="$out $GEN/ar"
    echo "$out"
}

case "$stage" in
crawl-probe)
    tmp=$(mktemp -d)
    echo "probe folder: $tmp"
    CRAWLER_DATA_DIR=$tmp/raw CRAWLER_LOG_DIR=$tmp/logs CRAWLER_HASH_KEY_FILE=$tmp/key \
        run $PY -m src.crawler.run discover --exclude-processed --pages "${PROBE_PAGES:-40}" --max-per-category 1
    echo "log: $tmp/logs; check the publication date of the last article found per category:"
    run $PY - "$tmp/raw/articles.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
last = {}
for r in rows:
    last[r["category"]] = min(last.get(r["category"], "9999"), r["published_at"])
print(json.dumps(last, indent=2))
EOF
    ;;
crawl)
    mkdir -p "$LOGS"
    log=$LOGS/crawl_$(date +%m%d_%H%M).log
    # MAX_MINUTES=<m> stops starting new work after m minutes (the thread in progress is finished)
    nohup $PY -u -m src.crawler.run daily --exclude-processed --pages "$PAGES" \
        ${MAX_MINUTES:+--max-minutes $MAX_MINUTES} > "$log" 2>&1 &
    echo "crawler started (pid $!); log: $log"
    echo "when it ends: $PY -m src.crawler.run stats ; rerun this stage until no article is left pending"
    ;;
merge)
    run $PY -m src.processing.snapshot --merge --period p2 --min-published "$MIN_PUBLISHED"
    echo "check data/processed/stats.json (by_period), then remove data/raw/ by hand"
    ;;
structure)
    run $PY -m src.features.structure
    run $PY -m src.features.user_graph
    run $PY -m src.features.reply_graph
    run $PY -m src.classifiers.data
    run $PY -m src.processing.edge_check sample --period p2
    echo "edge check: read each edge with '$PY -m src.processing.edge_check show N --period p2' and fill"
    echo "data/processed/edge_check_p2.csv (sample_no, child_id, parent_id, verdict, note)"
    ;;
labels-0)
    run $PY -m src.classifiers.clickbait final --config hand_tfidf_lr --in-domain dev
    run $PY -m src.classifiers.incivility final --config tfidf_lr_dev_comment_tf1
    echo "sentiment (dev unchanged): server stage s-sentiment, copy results/sentiment/server/ back, then:"
    echo "  $PY -m src.classifiers.sentiment final --from-file results/sentiment/server/corpus_scores_visobert_ft.csv"
    ;;
sheets)
    for t in clickbait sentiment incivility; do run $PY -m src.classifiers.annotate test-sample $t; done
    for t in clickbait sentiment incivility; do run $PY -m src.classifiers.agreement sample $t; done
    run $PY -m src.classifiers.annotate extend-sample incivility --n-random 300 --n-focus 300
    run $PY -m src.classifiers.annotate extend-sample clickbait --n-random 150 --n-focus 150
    echo "STOP: label blind data/tasks/*/test.csv, data/tasks/*/agreement.csv, data/tasks/{incivility,clickbait}/extend.csv"
    ;;
extend)
    run $PY -m src.classifiers.annotate extend-merge incivility
    run $PY -m src.classifiers.annotate extend-merge clickbait
    run $PY -m src.classifiers.clickbait in-domain
    run $PY -m src.classifiers.incivility ladder --jobs 4
    run $PY -m src.classifiers.sentiment ladder --skip-visobert
    echo "next: commit + push, then server stage s-finetune"
    ;;
labels)
    # choose the configurations from the ladders and the server out-of-fold scores (see the runbook)
    run $PY -m src.classifiers.clickbait final ${CLICKBAIT_FINAL:---config hand_tfidf_lr --in-domain dev}
    run $PY -m src.classifiers.incivility final ${INCIVILITY_FINAL:---config tfidf_lr_dev_comment_tf1 --prevalence-threshold}
    run $PY -m src.classifiers.sentiment final --from-file results/sentiment/server/corpus_scores_visobert_ft.csv
    run $PY -m src.classifiers.annotate test-score clickbait --scores results/clickbait/server/corpus_scores_phobert_vc_dev.csv
    run $PY -m src.classifiers.annotate test-score incivility --scores results/incivility/server/corpus_scores_phobert_dev.csv
    run $PY -m src.classifiers.annotate test-score sentiment
    for t in clickbait sentiment incivility; do run $PY -m src.classifiers.agreement score $t --annotator llm-blind; done
    ;;
threads)
    run $PY -m src.analysis.thread_sentiment
    run $PY -m src.analysis.thread_sentiment --complaint-sample 100
    echo "STOP (short): fill the verdict column of results/title_complaint_check.csv, then"
    echo "  $PY -m src.analysis.thread_sentiment --complaint-summary"
    ;;
effect)
    run $PY -m src.analysis.clickbait_effect
    ;;
controversy)
    mkdir -p "$LOGS"
    log=$LOGS/controversy_$(date +%m%d_%H%M).log
    nohup bash -c "$PY -u -m src.analysis.controversy && \
        $PY -u -m src.analysis.controversy --skip-ablations --label-full && \
        $PY -u -m src.analysis.controversy --skip-ablations --label-full --min-comments 15 && \
        $PY -u -m src.analysis.controversy --skip-ablations --label volume && \
        $PY -u -m src.analysis.controversy --skip-ablations --legacy --period p1 && \
        $PY -u -m src.analysis.controversy --skip-ablations --period p2" > "$log" 2>&1 &
    echo "early controversy started (pid $!, about 1.5 to 3 hours); log: $log"
    ;;
extras)
    for t in clickbait sentiment incivility; do
        run $PY -m src.classifiers.report_extras test-classical $t
        run $PY -m src.classifiers.report_extras test-extras $t
        run $PY -m src.classifiers.report_extras dev-fair $t
    done
    run $PY -m src.classifiers.report_extras drift
    echo "label drift check (optional): report_extras drift-sheet <task> --out DIR --key FILE, label the sheet"
    echo "blind, then report_extras drift-score <task> --sheet FILE --key FILE"
    run $PY -m src.features.period_extras
    run $PY -m src.analysis.report_extras
    ;;
sim-sample)
    run $PY -m src.simulation.sample
    run $PY -m src.simulation.rewrite sheets
    echo "STOP: write the titles of data/simulation/rewritten_neutral.csv and rewritten_clickbait.csv"
    ;;
sim-titles)
    run $PY -m src.simulation.label titles --titles data/simulation/rewritten_neutral.csv
    run $PY -m src.simulation.label titles --titles data/simulation/rewritten_clickbait.csv
    ;;
sim-label)
    runs=$(ls -d $GEN/main $GEN/scale* $GEN/temp* $GEN/ar $GEN/rewrite/*_r* 2>/dev/null | tr '\n' ' ')
    run $PY -m src.simulation.label incivility --runs $runs
    ;;
sim-eval)
    extra=$(extra_runs)
    run $PY -m src.simulation.evaluate --run $GEN/main ${extra:+--extra $extra}
    run $PY -m src.simulation.transfer --run $GEN/main
    run $PY -m src.simulation.rewrite evaluate
    if [ -f data/simulation/label_check.csv ]; then
        echo "data/simulation/label_check.csv exists: not drawn again (stage sim-check scores it)"
    else
        run $PY -m src.simulation.label check-sample
        echo "STOP: label data/simulation/label_check.csv blind (sentiment, uncivil), then stage sim-check"
    fi
    ;;
sim-frechet)
    extra=$(extra_runs)
    run $PY -m src.simulation.frechet --run $GEN/main ${extra:+--extra $extra}
    ;;
sim-types)
    run $PY -m src.simulation.label types-sample --sheet "$TYPES_SHEET"
    echo "STOP: give each comment of $TYPES_SHEET one type blind, then stage sim-check"
    ;;
sim-check)
    run $PY -m src.simulation.label check-score
    if [ -f "$TYPES_SHEET" ]; then
        run $PY -m src.simulation.label types-score --sheet "$TYPES_SHEET" || echo "comment types not labelled yet"
    fi
    ;;
test)
    run $PY -m pytest -q -p no:cacheprovider
    ;;
*)
    sed -n '2,25p' "$0"
    exit 2
    ;;
esac
