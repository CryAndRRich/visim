#!/usr/bin/env bash
# Second round of the pipeline, steps that run on the GPU server. One stage per call, from the repository clone
# on the server (after `git pull`):
#     bash scripts/rerun_server.sh <stage>
# Each long stage starts in the background with nohup and prints its log path; check the GPU first
# (stage gpu). Stop our jobs only with:  pkill -f "envs/visim/bin/[p]ython"
# Stages (order and the laptop stages between them: see the runbook):
#     gpu          free GPU memory and our running jobs
#     s-sentiment  fine-tune ViSoBERT on the sentiment dev (3 seeds), score the corpus, keep the weights
#     s-finetune   PhoBERT for incivility (dev) and clickbait (ViClickbait + dev), after the dev extensions
#     s-embed      E5 vectors: comment relevance, article and early-comment vectors
#     s-pilot      conditions A, D, E on the pilot articles (prompt check; not evaluated)
#     s-main       conditions A, B, C, D on the simulated articles (E only with MAIN_CONDITIONS)
#     s-scale      condition A with a larger model (SCALE_MODEL, default Qwen/Qwen2.5-14B-Instruct-AWQ: about 30 GB
#                  free; the unquantized Qwen/Qwen2.5-14B-Instruct needs about 42 GB)
#     s-temp       condition A at temperature 1.0
#     s-ar         condition AR (A plus the reply sentence of D, no examples) on the simulated articles
#     s-rewrite    rewrite scenario: original, neutral and clickbait headlines, conditions A and C, 3 replicates
#     s-label      sentiment labels with the saved model, and incivility labels with INCIVILITY_WEIGHTS (default
#                  results/models/incivility/phobert_dev when it exists); RUNS="dir ..." labels only these runs and
#                  keeps the real-comment scores
#     s-semantic   semantic similarity, relevance (rewrite runs: against their rewritten headlines), E5 vectors and
#                  Frechet tables of the main run and the extra runs (temp10, ar, scale when present)
#     s-gpu-eval   s-semantic plus the PhoBERT discriminators (raw and plain)
#     c-controversy  early controversy prediction on the server CPU (about 2 hours): main setting with ablations,
#                  whole-thread label (all and >= 15 comments), volume label, legacy period p1, period p2
#     s-gnn        graph network on the early reply trees: E5 vectors of the first comments, then training
#     copy-back    print the scp commands to run on the laptop
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE:-/mnt/disk1/aiotlab/haitn}
PY=${PY:-$BASE/envs/visim/bin/python}
LOGS=${LOGS:-$BASE/log/visim}
export HF_HOME=${HF_HOME:-$BASE/hf_cache}
mkdir -p "$LOGS"
GEN=data/simulation/generated
SCALE_MODEL=${SCALE_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}
stage=${1:-}

extra_runs() {   # extra runs over the simulated articles, as DIR[:SUFFIX] (AR keeps its condition name)
    local out=""
    for d in temp10 scale; do [ -f "$GEN/$d/threads.jsonl" ] && out="$out $GEN/$d:$d"; done
    [ -f "$GEN/ar/threads.jsonl" ] && out="$out $GEN/ar"
    echo "$out"
}

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }

need_gb() {
    local have
    have=$(free_gb)
    if [ "$have" -lt "$1" ]; then
        echo "only ${have} GB free on the GPU, this stage needs about $1 GB: wait until the server is freer"
        exit 1
    fi
    echo "GPU: ${have} GB free (need about $1 GB)"
}

launch() {   # launch NAME "commands"
    local log=$LOGS/$1_$(date +%m%d_%H%M).log
    nohup bash -c "set -e; $2" > "$log" 2>&1 &
    echo "started $1 (pid $!); log: $log"
}

case "$stage" in
gpu)
    nvidia-smi --query-gpu=memory.used,memory.total,memory.free --format=csv
    pgrep -af "envs/visim/bin/[p]ython" || echo "no visim job running"
    ;;
s-sentiment)
    need_gb 8
    launch sentiment "$PY -u -m src.classifiers.finetune sentiment --model 5CD-AI/Vietnamese-Sentiment-visobert \
        --name visobert_ft --epochs 4 --batch 16 --max-len 256"
    ;;
s-finetune)
    need_gb 10
    launch finetune "$PY -u -m src.classifiers.finetune incivility --model vinai/phobert-base-v2 --segment \
        --name phobert_dev --epochs 4 --batch 16 --max-len 192 && \
        $PY -u -m src.classifiers.finetune clickbait --model vinai/phobert-base-v2 --with-train \
        --name phobert_vc_dev --epochs 4 --batch 32 --max-len 64"
    ;;
s-embed)
    need_gb 6
    launch embed "$PY -u -m src.features.embeddings"
    ;;
s-pilot)
    need_gb 30
    launch pilot "$PY -u -m src.simulation.generate run --out $GEN/pilot_de --articles pilot --conditions A D E && \
        $PY -u -m src.simulation.generate summary --out $GEN/pilot_de"
    ;;
s-main)
    need_gb 30
    # condition E (reader histories) is left out: on the pilot articles it kept copying the earlier comments
    # after three prompt revisions. MAIN_CONDITIONS="A B C D E" brings it back.
    launch main "$PY -u -m src.simulation.generate run --out $GEN/main --conditions ${MAIN_CONDITIONS:-A B C D} && \
        $PY -u -m src.simulation.generate summary --out $GEN/main"
    ;;
s-scale)
    # 14B AWQ: about 10 GB of weights; 0.5 of the 48 GB card leaves about 10 GB of KV cache, enough for one
    # 32k-token sequence (the longest threads send about 200 earlier comments in their last chunk)
    case "$SCALE_MODEL" in
        *14B*AWQ*|*14B*awq*) need=30; mem=0.5; len=32768 ;;
        *AWQ*|*awq*) need=36; mem=0.75; len=16384 ;;
        *) need=42; mem=0.88; len=16384 ;;
    esac
    need_gb $need
    launch scale "$PY -u -m src.simulation.generate download --model $SCALE_MODEL && \
        $PY -u -m src.simulation.generate run --out $GEN/scale --conditions A --model $SCALE_MODEL \
        --gpu-memory $mem --max-model-len $len && $PY -u -m src.simulation.generate summary --out $GEN/scale"
    ;;
s-ar)
    need_gb 30
    launch ar "$PY -u -m src.simulation.generate run --out $GEN/ar --conditions AR && \
        $PY -u -m src.simulation.generate summary --out $GEN/ar"
    ;;
s-temp)
    need_gb 30
    launch temp "$PY -u -m src.simulation.generate run --out $GEN/temp10 --conditions A --temperature 1.0 && \
        $PY -u -m src.simulation.generate summary --out $GEN/temp10"
    ;;
s-rewrite)
    need_gb 30
    cmds=""
    for r in 0 1 2; do
        cmds="$cmds $PY -u -m src.simulation.generate run --out $GEN/rewrite/original_r$r --conditions A C \
            --ids-from data/simulation/rewritten_neutral.csv data/simulation/rewritten_clickbait.csv \
            --max-comments 30 --seed-offset $r &&"
        for d in neutral clickbait; do
            cmds="$cmds $PY -u -m src.simulation.generate run --out $GEN/rewrite/${d}_r$r --conditions A C \
                --titles data/simulation/rewritten_$d.csv --max-comments 30 --seed-offset $r &&"
        done
    done
    launch rewrite "$cmds true"
    ;;
s-label)
    need_gb 6
    if [ -n "${RUNS:-}" ]; then
        runs=$RUNS; keep="--skip-real"
    else
        runs=$(ls -d $GEN/main $GEN/scale $GEN/temp10 $GEN/ar $GEN/rewrite/*_r* 2>/dev/null | tr '\n' ' ' || true)
        keep=""
    fi
    inc=${INCIVILITY_WEIGHTS:-}
    [ -z "$inc" ] && [ -d results/models/incivility/phobert_dev ] && inc=results/models/incivility/phobert_dev
    cmd="$PY -u -m src.simulation.label sentiment --weights results/models/sentiment/visobert_ft --runs $runs $keep"
    if [ -n "$inc" ]; then
        cmd="$cmd && $PY -u -m src.simulation.label incivility --weights $inc --runs $runs $keep"
    fi
    launch label "$cmd"
    ;;
s-semantic)
    need_gb 6
    extra=$(extra_runs)
    rewrite=$(ls -d $GEN/rewrite/*_r* 2>/dev/null | tr '\n' ' ' || true)
    launch semantic "$PY -u -m src.simulation.gpu_eval --only semantic --run $GEN/main \
        ${extra:+--extra-runs $extra} ${rewrite:+--rewrite-runs $rewrite}"
    ;;
s-gpu-eval)
    need_gb 10
    extra=$(extra_runs)
    rewrite=$(ls -d $GEN/rewrite/*_r* 2>/dev/null | tr '\n' ' ' || true)
    launch gpu_eval "$PY -u -m src.simulation.gpu_eval --run $GEN/main ${extra:+--extra-runs $extra} \
        ${rewrite:+--rewrite-runs $rewrite} --variants raw plain"
    ;;
c-controversy)
    C="$PY -u -m src.analysis.controversy"
    launch controversy "$C && $C --skip-ablations --label-full && \
        $C --skip-ablations --label-full --min-comments 15 && $C --skip-ablations --label volume && \
        $C --skip-ablations --legacy --period p1 && $C --skip-ablations --period p2"
    ;;
s-gnn)
    need_gb 4
    launch gnn "$PY -u -m src.analysis.controversy_gnn vectors && $PY -u -m src.analysis.controversy_gnn run"
    ;;
copy-back)
    here=$(pwd)
    cat <<EOF
# run on the laptop, from the visim folder:
scp -r dc_2_user01:$here/results/sentiment/server results/sentiment/
scp -r dc_2_user01:$here/results/incivility/server results/incivility/
scp -r dc_2_user01:$here/results/clickbait/server results/clickbait/
scp dc_2_user01:$here/data/processed/{comment_relevance.parquet,article_embeddings.npz,embeddings_summary.json} data/processed/
scp -r dc_2_user01:$here/$GEN ./server_generated     # then move the run folders into $GEN/ (see the runbook)
rsync -a dc_2_user01:$here/results/controversy/ results/controversy/      # after c-controversy and s-gnn
rsync -a dc_2_user01:$here/data/processed/early_comment_vectors.npz data/processed/
rsync -a dc_2_user01:$here/$GEN/ar dc_2_user01:$here/$GEN/scale $GEN/   # after s-ar, s-scale, s-label, s-semantic
EOF
    ;;
*)
    sed -n '2,25p' "$0"
    exit 2
    ;;
esac
