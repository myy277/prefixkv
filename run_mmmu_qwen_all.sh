#!/usr/bin/env bash
set -euo pipefail

# Rewritten runner:
# - Fixed model: Qwen3-VL-32B-Thinking
# - Fixed subjects: 6 requested MMMU subfields
# - Original PrefixKV style: internal binary-search profiling (profile) under a fixed global ratio

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"
export PYTHONUNBUFFERED=1

CONDA_ENV="${CONDA_ENV:-prefixkv}"
MODEL_PATH="${MODEL_PATH:-./models/Qwen3-VL-32B-Thinking}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL_PATH")}"
MODEL_TAG_SAFE="${MODEL_TAG//\//-}"
MODEL_TAG_SAFE="${MODEL_TAG_SAFE// /-}"
METHOD="${METHOD:-prefixkv}"
RATIOS="${RATIOS:-0.1,0.4,0.7,0.9}"
EVAL_SAMPLES="${EVAL_SAMPLES:--1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32768}"
MAX_IMAGE_SIZE="${MAX_IMAGE_SIZE:-768}"
PROMPT_STYLE="${PROMPT_STYLE:-strict}"
PROGRESS_EVERY="${PROGRESS_EVERY:-1}"
PROFILE_CALIBRATE="${PROFILE_CALIBRATE:-1}"
PROFILE_EVAL_SAMPLES="${PROFILE_EVAL_SAMPLES:-8}"
PROFILE_PROGRESS_EVERY="${PROFILE_PROGRESS_EVERY:-1}"
ONLINE_PROFILE_IN_EVAL="${ONLINE_PROFILE_IN_EVAL:-1}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"

SUBFIELDS=(
	"Finance"
	"Energy_and_Power"
	"Physics"
	"Diagnostics_and_Laboratory_Medicine"
	"Sociology"
	"Design"
)

if [[ ! -d "$MODEL_PATH" ]]; then
	echo "[ERROR] Missing model path: $MODEL_PATH"
	exit 1
fi

mkdir -p logs
RUN_TS="$(date '+%Y%m%d-%H%M%S')"
RUN_LOG_DIR="logs/run-${MODEL_TAG_SAFE}-${RUN_TS}"
mkdir -p "$RUN_LOG_DIR"
RUN_START_EPOCH="$(date +%s)"

echo "[INFO] Root=$ROOT_DIR"
echo "[INFO] Model=$MODEL_PATH"
echo "[INFO] Model tag=$MODEL_TAG_SAFE"
echo "[INFO] Ratio(s)=$RATIOS"
echo "[INFO] Eval samples=$EVAL_SAMPLES"
echo "[INFO] Max new tokens=$MAX_NEW_TOKENS"
echo "[INFO] Profile calibrate=$PROFILE_CALIBRATE"
echo "[INFO] Profile samples=$PROFILE_EVAL_SAMPLES"
echo "[INFO] Online profile in eval=$ONLINE_PROFILE_IN_EVAL"
echo "[INFO] Run log dir=$RUN_LOG_DIR"
echo

TOTAL=${#SUBFIELDS[@]}
idx=0

for subfield in "${SUBFIELDS[@]}"; do
	idx=$((idx+1))
	data_path="./data/mmmu/${subfield}/validation-00000-of-00001.parquet"
	if [[ ! -f "$data_path" ]]; then
		echo "[WARN] [$idx/$TOTAL] skip missing data: $data_path"
		continue
	fi

	echo "[TASK $idx/$TOTAL] subject=$subfield"
	sub_start_epoch="$(date +%s)"
	echo "[TIME] subject=$subfield start=$(date '+%Y-%m-%d %H:%M:%S')"

	# 1) Original PrefixKV-style offline profile estimation.
	if [[ "$METHOD" == "prefixkv" && "$PROFILE_CALIBRATE" == "1" && "$ONLINE_PROFILE_IN_EVAL" != "1" ]]; then
		echo "[TASK $idx/$TOTAL] subject=$subfield -> profile calibration"
		echo "[STAGE] subject=$subfield profile command launch"
		profile_log="$RUN_LOG_DIR/profile-${subfield}-${RUN_TS}.log"
		profile_cmd=(
			conda run --no-capture-output -n "$CONDA_ENV" python -u eval_mmmu_finance_qwen.py
			--model-path "$MODEL_PATH"
			--data-path "$data_path"
			--eval-samples "$PROFILE_EVAL_SAMPLES"
			--ratios "$RATIOS"
			--method "$METHOD"
			--exp-name "${MODEL_TAG_SAFE}-profile-${subfield}"
			--max-new-tokens "$MAX_NEW_TOKENS"
			--max-image-size "$MAX_IMAGE_SIZE"
			--prompt-style "$PROMPT_STYLE"
			--progress-every "$PROFILE_PROGRESS_EVERY"
			--profile
		)
		if [[ "$LOCAL_FILES_ONLY" == "1" ]]; then
			profile_cmd+=(--local-files-only)
		fi
		"${profile_cmd[@]}" 2>&1 | tee "$profile_log"
		echo "[STAGE] subject=$subfield profile command done"
	fi

	# 2) Fixed global ratio evaluation (same style as original usage)
	exp_name="${MODEL_TAG_SAFE}-mmmu-${subfield}"
	echo "[TASK $idx/$TOTAL] subject=$subfield -> fixed ratio eval ($RATIOS)"
	echo "[STAGE] subject=$subfield eval command launch"

	cmd=(
		conda run --no-capture-output -n "$CONDA_ENV" python -u eval_mmmu_finance_qwen.py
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

	if [[ "$LOCAL_FILES_ONLY" == "1" ]]; then
		cmd+=(--local-files-only)
	fi
	if [[ "$METHOD" == "prefixkv" && "$ONLINE_PROFILE_IN_EVAL" == "1" ]]; then
		cmd+=(--online-profile)
	fi

	eval_log="$RUN_LOG_DIR/eval-${subfield}-${RUN_TS}.log"
	"${cmd[@]}" 2>&1 | tee "$eval_log" || {
		echo "[WARN] subject=$subfield failed in fixed sweep"
		sub_end_epoch="$(date +%s)"
		echo "[TIME] subject=$subfield end=$(date '+%Y-%m-%d %H:%M:%S') elapsed_sec=$((sub_end_epoch - sub_start_epoch)) status=failed"
		continue
	}
	echo "[STAGE] subject=$subfield eval command done"

	sub_end_epoch="$(date +%s)"
	echo "[TIME] subject=$subfield end=$(date '+%Y-%m-%d %H:%M:%S') elapsed_sec=$((sub_end_epoch - sub_start_epoch)) status=ok"
	echo "[DONE] subject=$subfield"
	echo
done

RUN_END_EPOCH="$(date +%s)"
echo "[TIME] run start=$(date -d "@${RUN_START_EPOCH}" '+%Y-%m-%d %H:%M:%S') end=$(date '+%Y-%m-%d %H:%M:%S') elapsed_sec=$((RUN_END_EPOCH - RUN_START_EPOCH))"
echo "[INFO] Finished all requested subjects."
