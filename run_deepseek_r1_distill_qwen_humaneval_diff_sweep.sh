#!/usr/bin/env bash
set -euo pipefail

# DeepSeek-R1-Distill-Qwen series: HumanEval / Ternary-EAGLE3-margin,
# diff-threshold 0.1-0.8.
#
# Usage:
#   EA_MODEL_PATH=/path/to/deepseek_r1_distill_qwen_trispec_eagle3_ckpt \
#   BASE_MODEL_PATH=/path/to/DeepSeek-R1-Distill-Qwen-32B \
#   ASS_MODEL_PATH=/path/to/DeepSeek-R1-Distill-Qwen-1.5B \
#   bash run_deepseek_r1_distill_qwen_humaneval_diff_sweep.sh
#
# For accuracy, do not set QUESTION_BEGIN/QUESTION_END; HumanEval evaluation
# expects the full problem set.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
EA_MODEL_PATH="${EA_MODEL_PATH:-}"
ASS_MODEL_PATH="${ASS_MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-32B}"
OUTPUT_DIR="${OUTPUT_DIR:-data/humaneval}"
LOG_DIR="${LOG_DIR:-logs/deepseek_r1_distill_qwen_humaneval_eagle3_diff_sweep}"
MODEL_PREFIX="${MODEL_PREFIX:-deepseek-r1-distill-qwen-trispec-eagle3-humaneval}"
MAX_NEW_TOKEN="${MAX_NEW_TOKEN:-8192}"

THRESHOLDS=(0.1 0.2 0.3 0.4 0.6 0.7 0.8 0.9)
GPUS=(0 1 2 3 4 5 6 7)

if [[ -z "$EA_MODEL_PATH" ]]; then
  echo "ERROR: EA_MODEL_PATH is required." >&2
  echo "Example: EA_MODEL_PATH=/path/to/deepseek_r1_distill_qwen_trispec_eagle3_ckpt bash $0" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

pids=()
cleanup() {
  if ((${#pids[@]} > 0)); then
    echo "Stopping ${#pids[@]} running jobs..." >&2
    kill "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

for i in "${!THRESHOLDS[@]}"; do
  threshold="${THRESHOLDS[$i]}"
  gpu="${GPUS[$i]}"
  threshold_tag="${threshold/./p}"
  model_id="${MODEL_PREFIX}-diff-${threshold_tag}"
  answer_file="${OUTPUT_DIR}/${model_id}-temperature-0.0.jsonl"
  log_file="${LOG_DIR}/${model_id}.log"

  echo "Launching DeepSeek-R1-Distill-Qwen HumanEval diff-threshold=${threshold} on GPU ${gpu}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    "$PYTHON_BIN" -m evaluation.gen_ea_answer_qwen3_ternary_code \
      --ea-model-path "$EA_MODEL_PATH" \
      --ass-model-path "$ASS_MODEL_PATH" \
      --base-model-path "$BASE_MODEL_PATH" \
      --model-id "$model_id" \
      --bench-name humaneval \
      --temperature 0 \
      --diff-threshold "$threshold" \
      --seed 42 \
      --max-new-token "$MAX_NEW_TOKEN" \
      --num-gpus-per-model 1 \
      --num-gpus-total 1 \
      --answer-file "$answer_file" \
      --eagle3
  ) >"$log_file" 2>&1 &
  pids+=("$!")

  echo "  pid=${pids[-1]} answer=${answer_file} log=${log_file}"
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

trap - INT TERM

if [[ "$status" -eq 0 ]]; then
  echo "All DeepSeek-R1-Distill-Qwen HumanEval jobs finished successfully."
else
  echo "One or more DeepSeek-R1-Distill-Qwen HumanEval jobs failed. Check logs in ${LOG_DIR}." >&2
fi

exit "$status"
