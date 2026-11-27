#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/../../../../../" && pwd)"

PYTHON_BIN="/home/ubuntu/anaconda3/envs/wmj/bin/python"
SEEDS=(0 123 126 234 555)

LORA_INNER_STEPS_VALUE="${LORA_INNER_STEPS:-5}"
REFRESH_INTERVAL_VALUE="${LORA_REFRESH_INTERVAL:-5}"
MAX_ITERATIONS="${MAX_ITER:-10000}"
CHECKPOINT_INTERVAL_VALUE="${CHECKPOINT_INTERVAL:-1}"

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
SYNTHETIC_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/wmj/artifitial_imgs1/focus_logit(max)/resnet152"
OUTPUT_PATH="${SCRIPT_DIR}/results"
LOG_PATH="${SCRIPT_DIR}/logs"
mkdir -p "${OUTPUT_PATH}" "${LOG_PATH}"

export MPLCONFIGDIR="/tmp/matplotlib-hpsr-aligned-lora"
export XDG_CACHE_HOME="/tmp/xdg-hpsr-aligned-lora"
export TORCH_HOME=/home/ubuntu/.cache/torch
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

cd "${WMJ_TEST_DIR}"

echo "========== HPSR-aligned ResNet152 multi-seed training =========="
echo "Seeds: ${SEEDS[*]}"
echo "K=${LORA_INNER_STEPS_VALUE}, R=${REFRESH_INTERVAL_VALUE}, max_iter=${MAX_ITERATIONS}"

for SEED in "${SEEDS[@]}"; do
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  RUN_LOG="${LOG_PATH}/hpsr_aligned_seed${SEED}_K${LORA_INNER_STEPS_VALUE}_R${REFRESH_INTERVAL_VALUE}_${TIMESTAMP}.log"

  echo "------------------------------------------------------------"
  echo "Running surrogate=resnet152 seed=${SEED}"
  echo "Log: ${RUN_LOG}"
  echo "------------------------------------------------------------"

  "${PYTHON_BIN}" -m lora_variants.dynamic_single_block.multi_bottleneck.variant_only.hpsr_aligned.main_HPSR \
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
    --re_weight \
    --input_transform \
    --max_iter "${MAX_ITERATIONS}" \
    --checkpoint_interval "${CHECKPOINT_INTERVAL_VALUE}" \
    --lora_rank 4 \
    --lora_alpha 8 \
    --lora_refresh_interval "${REFRESH_INTERVAL_VALUE}" \
    --lora_inner_steps "${LORA_INNER_STEPS_VALUE}" \
    --lora_batch_size 32 \
    --lora_lr 5e-4 \
    --lora_weight_decay 0 \
    --lora_clean_weight 0.5 \
    --lora_adversarial_weight 0.5 \
    --probe_batch_size 64 \
    --probe_interval 10 \
    "$@" \
    --seed "${SEED}" \
    2>&1 | tee "${RUN_LOG}"

  echo "Finished seed=${SEED}. Log: ${RUN_LOG}"
done

echo "========== All five seed runs finished =========="
