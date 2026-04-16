#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

CONDA_ENV="${CONDA_ENV:-prefixkv}"
MODEL_PATH="${MODEL_PATH:-./models/Qwen3-VL-8B-Thinking}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL_PATH")}"
MODEL_TAG_SAFE="${MODEL_TAG//\//-}"
MODEL_TAG_SAFE="${MODEL_TAG_SAFE// /-}"
DATA_PATH="${DATA_PATH:-./data/mmmu/Physics/validation-00000-of-00001.parquet}"
METHOD="${METHOD:-prefixkv}"
RATIOS="${RATIOS:-0.5}"
EVAL_SAMPLES="${EVAL_SAMPLES:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
PROMPT_STYLE="${PROMPT_STYLE:-strict}"
ONLINE_PROFILE_IN_EVAL="${ONLINE_PROFILE_IN_EVAL:-1}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
EXP_NAME="${EXP_NAME:-smoke-${MODEL_TAG_SAFE}-mmmu-physics}"

cmd=(
  conda run --no-capture-output -n "$CONDA_ENV" python eval_mmmu_finance_qwen.py
  --model-path "$MODEL_PATH"
  --data-path "$DATA_PATH"
  --eval-samples "$EVAL_SAMPLES"
  --ratios "$RATIOS"
  --method "$METHOD"
  --exp-name "$EXP_NAME"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --prompt-style "$PROMPT_STYLE"
  --progress-every 1
  --print-samples
)

if [[ "$LOCAL_FILES_ONLY" == "1" ]]; then
  cmd+=(--local-files-only)
fi
if [[ "$METHOD" == "prefixkv" && "$ONLINE_PROFILE_IN_EVAL" == "1" ]]; then
  cmd+=(--online-profile)
fi

"${cmd[@]}"

echo "[INFO] Smoke finished. Check logs/$EXP_NAME"
