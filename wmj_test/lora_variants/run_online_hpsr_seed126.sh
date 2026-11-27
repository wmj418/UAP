#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/anaconda3/envs/wmj/bin/python}"
REFRESH_INTERVAL="${LORA_REFRESH_INTERVAL:-10}"
MAX_ITERATIONS="${MAX_ITER:-10000}"
CHECKPOINT_INTERVAL_VALUE="${CHECKPOINT_INTERVAL:-1}"

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
SYNTHETIC_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/wmj/artifitial_imgs1/focus_logit(max)/resnet152"
OUTPUT_PATH="${SCRIPT_DIR}/results/online_hpsr"
LOG_PATH="${SCRIPT_DIR}/logs"
mkdir -p "${OUTPUT_PATH}" "${LOG_PATH}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-online-hpsr}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg-online-hpsr}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="${LOG_PATH}/online_hpsr_seed126_R${REFRESH_INTERVAL}_${TIMESTAMP}.log"

cd "${WMJ_TEST_DIR}"

"${PYTHON_BIN}" -m lora_variants.main_online_hpsr \
  --surrogate_model resnet152 \
  --data_path "${DATA_PATH}" \
  --synthetic_data_root "${SYNTHETIC_PATH}" \
  --output_dir "${OUTPUT_PATH}" \
  --prior hybrid \
  --neighbor_step 0.005 \
  --alpha 1 \
  --sharpness 4 \
  --p_active \
  --p_rate 0.65 \
  --temper 3 \
  --seed 126 \
  --re_weight \
  --input_transform \
  --max_iter "${MAX_ITERATIONS}" \
  --checkpoint_interval "${CHECKPOINT_INTERVAL_VALUE}" \
  --lora_variant layer3_early \
  --lora_rank 4 \
  --lora_alpha 8 \
  --lora_refresh_interval "${REFRESH_INTERVAL}" \
  --lora_inner_steps 3 \
  --lora_batch_size 32 \
  --lora_lr 5e-4 \
  --lora_weight_decay 0 \
  --lora_clean_weight 0.5 \
  --lora_adversarial_weight 0.5 \
  "$@" 2>&1 | tee "${RUN_LOG}"

echo "Run finished. Log: ${RUN_LOG}"
