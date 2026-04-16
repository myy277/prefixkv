#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

CONDA_ENV="${CONDA_ENV:-prefixkv}"
MODEL_PATH="${MODEL_PATH:-./models/Qwen3-VL-32B-Thinking}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL_PATH")}"
MODEL_TAG_SAFE="${MODEL_TAG//\//-}"
MODEL_TAG_SAFE="${MODEL_TAG_SAFE// /-}"
METHOD="${METHOD:-prefixkv}"
RATIOS="${RATIOS:-0.1,0.4,0.7,0.9}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32768}"
MAX_IMAGE_SIZE="${MAX_IMAGE_SIZE:-768}"
PROMPT_STYLE="${PROMPT_STYLE:-strict}"
EVAL_SAMPLES="${EVAL_SAMPLES:--1}"
PROGRESS_EVERY="${PROGRESS_EVERY:-1}"
ONLINE_PROFILE_IN_EVAL="${ONLINE_PROFILE_IN_EVAL:-1}"
PRINT_SAMPLES="${PRINT_SAMPLES:-0}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "[ERROR] Missing model path: $MODEL_PATH"
  exit 1
fi

mapfile -t DATA_FILES < <(find ./data/mmmu -mindepth 2 -maxdepth 2 -type f -name 'validation-00000-of-00001.parquet' | sort)
TOTAL=${#DATA_FILES[@]}
if [[ $TOTAL -eq 0 ]]; then
  echo "[ERROR] No MMMU validation parquet found under ./data/mmmu"
  exit 1
fi

echo "[INFO] model=$MODEL_PATH"
echo "[INFO] model_tag=$MODEL_TAG_SAFE"
echo "[INFO] subjects=$TOTAL"
idx=0
for data_path in "${DATA_FILES[@]}"; do
  idx=$((idx+1))
  subject="$(basename "$(dirname "$data_path")")"
  exp_name="${MODEL_TAG_SAFE}-mmmu-${subject}"
  echo "[TASK $idx/$TOTAL] subject=$subject"

  args=(
    eval_mmmu_finance_qwen.py
    --model-path "$MODEL_PATH"
    --data-path "$data_path"
    --eval-samples "$EVAL_SAMPLES"
    --ratios "$RATIOS"
    --method "$METHOD"
    --exp-name "$exp_name"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --max-image-size "$MAX_IMAGE_SIZE"
    --prompt-style "$PROMPT_STYLE"
    --progress-every "$PROGRESS_EVERY"
  )

  if [[ "$PRINT_SAMPLES" == "1" ]]; then
    args+=(--print-samples)
  fi
  if [[ "$LOCAL_FILES_ONLY" == "1" ]]; then
    args+=(--local-files-only)
  fi
  if [[ "$METHOD" == "prefixkv" && "$ONLINE_PROFILE_IN_EVAL" == "1" ]]; then
    args+=(--online-profile)
  fi

  conda run --no-capture-output -n "$CONDA_ENV" python "${args[@]}" || {
    echo "[WARN] failed subject=$subject"
    continue
  }

  echo "[DONE] subject=$subject"
done

echo "[INFO] All subjects finished."
