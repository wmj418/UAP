#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"

PYTHON_BIN="/home/ubuntu/anaconda3/envs/wmj/bin/python"
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
STATIC_CHECKPOINT="/mnt/experiment_data/tanzhi/PSP_UAP/wmj/result/static_aux_models/resnet152_jigsaw_retrain/2026-11-20 02.01.50/resnet152_feature_skip_classifier_layer39_aux0_static.pth"
OUTPUT_DIR="${SCRIPT_DIR}/results"
LOG_DIR="${SCRIPT_DIR}/logs"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
export CUDA_VISIBLE_DEVICES=0
export TORCH_HOME=/home/ubuntu/.cache/torch
export MPLCONFIGDIR=/tmp/matplotlib-static-ae-hpsr
export XDG_CACHE_HOME=/tmp/xdg-static-ae-hpsr
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="${LOG_DIR}/static_ae_hpsr_seed126_${TIMESTAMP}.log"

cd "${WMJ_TEST_DIR}"

echo "========== Static AE-UAP auxiliary + original HPSR =========="
echo "Python            : ${PYTHON_BIN}"
echo "CUDA device       : ${CUDA_VISIBLE_DEVICES}"
echo "Seed              : 126"
echo "Static checkpoint : ${STATIC_CHECKPOINT}"
echo "Reference p_rate  : 0.65 (100/155 convolution layers)"
echo "Normalization     : enabled inside static AE surrogate"
echo "Early stopping    : no external normalization for static surrogate"
echo "Run log           : ${RUN_LOG}"

"${PYTHON_BIN}" -u -m lora_variants.dynamic_single_block.multi_bottleneck.static_ae_hpsr.main_static_ae_hpsr \
  --static_checkpoint "${STATIC_CHECKPOINT}" \
  --output_dir "${OUTPUT_DIR}" \
  --surrogate_model resnet152 \
  --data_path "${DATA_PATH}" \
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
  "$@" 2>&1 | tee "${RUN_LOG}"

echo "Run finished. Log: ${RUN_LOG}"
