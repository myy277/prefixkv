#!/usr/bin/env bash
set -euo pipefail

# Live runner with line-buffered output + timestamps.
# It keeps PrefixKV original-style internal profiling and prints progress aggressively.

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

CONDA_ENV="${CONDA_ENV:-prefixkv}"
export MODEL_PATH="${MODEL_PATH:-./models/Qwen3-VL-32B-Thinking}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL_PATH")}"
MODEL_TAG_SAFE="${MODEL_TAG//\//-}"
MODEL_TAG_SAFE="${MODEL_TAG_SAFE// /-}"

# Favor visible progress by default.
export PROGRESS_EVERY="${PROGRESS_EVERY:-1}"
export PROFILE_PROGRESS_EVERY="${PROFILE_PROGRESS_EVERY:-1}"
export PROFILE_CALIBRATE="${PROFILE_CALIBRATE:-1}"
export PROFILE_EVAL_SAMPLES="${PROFILE_EVAL_SAMPLES:-8}"
export ONLINE_PROFILE_IN_EVAL="${ONLINE_PROFILE_IN_EVAL:-1}"
export RATIOS="${RATIOS:-0.1,0.4,0.7,0.9}"
export STAGE_EVERY="${STAGE_EVERY:-1}"

RUN_CMD=(bash ./run_mmmu_qwen_all.sh)

if command -v stdbuf >/dev/null 2>&1; then
  RUN_CMD=(stdbuf -oL -eL "${RUN_CMD[@]}")
fi

echo "[LIVE] cwd=$ROOT_DIR"
echo "[LIVE] env=$CONDA_ENV"
echo "[LIVE] model=$MODEL_PATH"
echo "[LIVE] model_tag=$MODEL_TAG_SAFE"
echo "[LIVE] RATIO(S)=$RATIOS"
echo "[LIVE] PROFILE_CALIBRATE=$PROFILE_CALIBRATE PROFILE_EVAL_SAMPLES=$PROFILE_EVAL_SAMPLES"
echo "[LIVE] ONLINE_PROFILE_IN_EVAL=$ONLINE_PROFILE_IN_EVAL"
echo "[LIVE] PROGRESS_EVERY=$PROGRESS_EVERY PROFILE_PROGRESS_EVERY=$PROFILE_PROGRESS_EVERY"
echo "[LIVE] STAGE_EVERY=$STAGE_EVERY"
echo "[LIVE] entering main runner..."

"${RUN_CMD[@]}" 2>&1 | while IFS= read -r line; do
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$line"
done
