#!/usr/bin/env bash
# Full benchmark through the CSCS API: single-pass (single: named + expanded) and multi-turn (mt),
# on every dataset, for every model. One results JSON/CSV per dataset under output_llm/full/<dataset>/,
# rewritten after each model. Run from anywhere; needs API-KEY (or CSCS_SERVING_API) in <repo>/.env.
#   setsid nohup script/benchmark/run_full_grid.sh > output_llm/full/grid.log 2>&1 &
#   QSET=random setsid nohup script/benchmark/run_full_grid.sh > output_llm/full_random_grid.log 2>&1 &   (random-tree questions)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
PY=${PY:-/scratch/users/$USER/venvs/v-fillm-tree/bin/python}
DATASETS=${DATASETS:-real counterfactual synthetic}
QSET=${QSET:-}                   # question set: empty = metrics questions (<ds>_questions*.json); random = <ds>_random_questions*.json
QFILE="${QSET:+${QSET}_}questions"
RESULTS="output_llm/full${QSET:+_$QSET}"  # results of each question set kept apart
MODELS=${MODELS:-CSCS-Inference/google/gemma-4-31B-it CSCS-Inference/Qwen/Qwen3.8-27B-FP8 RCP-AIaaS/openai/gpt-oss-120b CSCS-Inference/swiss-ai/Apertus-v1.5-70B}

if [ -z "${CSCS_SERVING_API:-}" ]; then
    CSCS_SERVING_API="$(sed -n -E 's/^API-KEY *= *//p' .env | tr -d '"'"'"' \r')"
    export CSCS_SERVING_API
fi

for ds in $DATASETS; do
    echo "######## dataset $ds  $(date '+%F %T')"
    mkdir -p "$RESULTS/$ds"
    # shellcheck disable=SC2086
    "$PY" -u script/benchmark/run_llm_eval_api_call.py --provider Apertus --models $MODELS \
        --datasets single mt \
        --questions-mt "output/$ds/${ds}_${QFILE}_multiturn.json" --sheet-mt "output/$ds/${ds}_company_data.json" \
        --questions-single "output/$ds/${ds}_${QFILE}.json" --sheet-single "output/$ds/${ds}_company_data.json" \
        --output "$RESULTS/$ds/eval_results_api.json" --csv "$RESULTS/$ds/eval_results_api.csv" \
        || echo "!! dataset $ds exited with an error, continuing"
done
echo "######## done $(date '+%F %T')"
