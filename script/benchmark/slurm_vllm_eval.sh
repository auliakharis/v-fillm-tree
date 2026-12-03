#!/usr/bin/env bash
# Serve a local model with vLLM and run run_llm_eval_api_call.py against it.
# The server starts once; the eval then runs on each dataset in DATASETS, results in output_llm/full/<dataset>/.
# Weights are downloaded into $HF_HOME on scratch at job start (GPU nodes have internet) if not there yet.
#   sbatch script/benchmark/slurm_vllm_eval.sh                     (from the repo root; Qwen3.5-4B, 1 GPU, all datasets)
#   MODEL=Qwen/Qwen3.5-9B DATASETS=synthetic EVAL_ARGS="--datasets mt --limit 5" sbatch script/benchmark/slurm_vllm_eval.sh
# ~8-10B models: load in FP8 and delete the weights afterwards so scratch holds one model at a time:
#   MODEL=Qwen/Qwen3.5-9B QUANT=fp8 DELETE_AFTER=1 sbatch script/benchmark/slurm_vllm_eval.sh
# Random operator-tree questions (output/<ds>/<ds>_random_questions*.json), results in output_llm/full_random/:
#   QSET=random MODEL=Qwen/Qwen3.5-4B sbatch script/benchmark/slurm_vllm_eval.sh
# (dslab_jobs allows 1 GPU per job; TP>1 needs an account that allows more)
#SBATCH --job-name=vllm-eval
#SBATCH --account=dslab_jobs
#SBATCH --partition=jobs
#SBATCH --gpus=5060ti:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=output_llm/slurm_%j_vllm.log
set -euo pipefail

SCRATCH=/scratch/users/$USER
VENV=${VENV:-$SCRATCH/venvs/vllm}
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
DATASETS=${DATASETS:-real counterfactual synthetic}
QSET=${QSET:-}                   # question set: empty = metrics questions (<ds>_questions*.json); random = <ds>_random_questions*.json
QFILE="${QSET:+${QSET}_}questions"
RESULTS="output_llm/full${QSET:+_$QSET}"  # results of each question set kept apart
EVAL_ARGS=${EVAL_ARGS:---datasets single mt}
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-32768}
TP=${TP:-1}                      # tensor parallel: number of GPUs the model is split over (match --gpus)
DELETE_AFTER=${DELETE_AFTER:-0}  # 1: remove the downloaded weights when the job ends
QUANT=${QUANT:-}                 # e.g. fp8: quantize bf16 weights at load time so ~8-10B models fit one 16 GB card
EXCLUDE=${EXCLUDE:-}             # extra files to skip downloading, e.g. "consolidated.safetensors" (duplicate weights)
# Concurrent sequences. vLLM's default (256) does not fit a 16 GB card for hybrid Mamba models like Qwen3.5,
# which need one Mamba cache block per running sequence.
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
export HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}  # keep model weights on scratch, not /home

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
echo "node $(hostname)  model $MODEL  tp $TP  quant ${QUANT:-none}  datasets $DATASETS  eval args: $EVAL_ARGS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

MODEL_DIR="$HF_HOME/hub/models--${MODEL//\//--}"
# Newer huggingface_hub keeps weights in a shared $HF_HOME/hub/blobs and MODEL_DIR holds only symlinks,
# so removing MODEL_DIR alone frees nothing. Also remove the blobs this model links to, unless another
# model in the cache links the same blob.
delete_model() {
    local own others b
    own=$(find "$MODEL_DIR/snapshots" -type l -exec readlink -f {} \; 2>/dev/null | sort -u)
    rm -rf "$MODEL_DIR"
    others=$(find "$HF_HOME"/hub/models--*/snapshots -type l -exec readlink -f {} \; 2>/dev/null | sort -u)
    while IFS= read -r b; do
        [ -n "$b" ] && [ -f "$b" ] && ! grep -qxF "$b" <<<"$others" && rm -f "$b"
    done <<<"$own"
}
cleanup() {
    kill "${SERVER:-}" 2>/dev/null || true
    wait "${SERVER:-}" 2>/dev/null || true
    if [ "$DELETE_AFTER" = 1 ]; then echo "deleting $MODEL_DIR and its blobs"; delete_model; fi
}
trap cleanup EXIT

echo "downloading $MODEL (skipped if already complete)  $(date '+%T')"
EXCLUDE_ARGS=(--exclude "*.pth" --exclude "original/*")
for pat in $EXCLUDE; do EXCLUDE_ARGS+=(--exclude "$pat"); done
"$VENV/bin/hf" download "$MODEL" "${EXCLUDE_ARGS[@]}" >/dev/null
echo "download done  $(date '+%T')  $(du -shL "$MODEL_DIR/snapshots" | cut -f1)"
export HF_HUB_OFFLINE=1

# Text-only benchmark: --language-model-only skips the vision/audio encoders of multimodal models.
"$VENV/bin/vllm" serve "$MODEL" --port "$PORT" --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
    --tensor-parallel-size "$TP" --language-model-only ${QUANT:+--quantization "$QUANT"} \
    --gpu-memory-utilization 0.90 --enable-prefix-caching >"output_llm/vllm_server_${SLURM_JOB_ID:-local}.log" 2>&1 &
SERVER=$!

for _ in $(seq 1 180); do  # model load + CUDA graph capture: allow up to 15 min
    curl -sf "http://localhost:$PORT/health" >/dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "vLLM server exited during startup, see vllm_server log"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM server not ready after 15 min"; exit 1; }
echo "server ready  $(date '+%T')"

TAG=$(basename "$MODEL")
for ds in $DATASETS; do
    echo "######## dataset $ds  $(date '+%F %T')"
    mkdir -p "$RESULTS/$ds"
    # shellcheck disable=SC2086
    "$VENV/bin/python" -u script/benchmark/run_llm_eval_api_call.py --provider Local \
        --base-url "http://localhost:$PORT/v1" --models "$MODEL" $EVAL_ARGS \
        --questions-mt "output/$ds/${ds}_${QFILE}_multiturn.json" --sheet-mt "output/$ds/${ds}_company_data.json" \
        --questions-single "output/$ds/${ds}_${QFILE}.json" --sheet-single "output/$ds/${ds}_company_data.json" \
        --output "$RESULTS/$ds/eval_results_local_$TAG.json" --csv "$RESULTS/$ds/eval_results_local_$TAG.csv" \
        || echo "!! dataset $ds exited with an error, continuing"
done
echo "######## done $(date '+%F %T')"
