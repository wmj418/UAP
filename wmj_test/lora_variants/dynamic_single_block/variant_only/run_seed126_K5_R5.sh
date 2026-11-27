#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/../../../" && pwd)"

PYTHON_BIN="/home/ubuntu/anaconda3/envs/wmj/bin/python"
LORA_INNER_STEPS_VALUE="${LORA_INNER_STEPS:-5}"
REFRESH_INTERVAL_VALUE="${LORA_REFRESH_INTERVAL:-5}"
MAX_ITERATIONS="${MAX_ITER:-10000}"
CHECKPOINT_INTERVAL_VALUE="${CHECKPOINT_INTERVAL:-1}"
PROBE_BATCH_SIZE_VALUE="${PROBE_BATCH_SIZE:-64}"
PROBE_INTERVAL_VALUE="${PROBE_INTERVAL:-10}"

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
SYNTHETIC_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/wmj/artifitial_imgs1/focus_logit(max)/resnet152"
OUTPUT_PATH="${SCRIPT_DIR}/results"
LOG_PATH="${SCRIPT_DIR}/logs"
mkdir -p "${OUTPUT_PATH}" "${LOG_PATH}"

export MPLCONFIGDIR="/tmp/matplotlib-single-block-variant-only-hpsr"
export XDG_CACHE_HOME="/tmp/xdg-single-block-variant-only-hpsr"
export TORCH_HOME=/home/ubuntu/.cache/torch
export CUDA_VISIBLE_DEVICES=0
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="${LOG_PATH}/variant_only_seed126_K${LORA_INNER_STEPS_VALUE}_R${REFRESH_INTERVAL_VALUE}_${TIMESTAMP}.log"

cd "${WMJ_TEST_DIR}"

echo "Python: ${PYTHON_BIN}"
echo "Torch model cache: ${TORCH_HOME}"
echo "CUDA device: ${CUDA_VISIBLE_DEVICES}"
echo "Active LoRA blocks per refresh: 1"
echo "UAP objective: base_weight=0, variant_weight=1"
echo "Early stopping: dynamic variant only, cumulative patience=5"

"${PYTHON_BIN}" -m lora_variants.dynamic_single_block.variant_only.main_variant_only \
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
  --lora_variant dynamic_single_block_variant_only \
  --lora_rank 4 \
  --lora_alpha 8 \
  --lora_refresh_interval "${REFRESH_INTERVAL_VALUE}" \
  --lora_inner_steps "${LORA_INNER_STEPS_VALUE}" \
  --lora_batch_size 32 \
  --lora_lr 5e-4 \
  --lora_weight_decay 0 \
  --lora_clean_weight 0.5 \
  --lora_adversarial_weight 0.5 \
  --probe_batch_size "${PROBE_BATCH_SIZE_VALUE}" \
  --probe_interval "${PROBE_INTERVAL_VALUE}" \
  "$@" 2>&1 | tee "${RUN_LOG}"

echo "Run finished. Log: ${RUN_LOG}"
