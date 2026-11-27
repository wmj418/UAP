#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
PYTHON_BIN="/home/ubuntu/anaconda3/envs/wmj/bin/python"
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
STATIC_CHECKPOINT="${STATIC_CHECKPOINT:-${SCRIPT_DIR}/checkpoints/resnet152_static_lora_latest.pth}"
OUTPUT_DIR="${SCRIPT_DIR}/results"
LOG_DIR="${SCRIPT_DIR}/logs"
TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_LOG="${LOG_DIR}/static_lora_hpsr_seed126_${TIMESTAMP}.log"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME="${TORCH_HOME:-/home/ubuntu/.cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-static-lora-hpsr}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg-static-lora-hpsr}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

if [[ ! -f "${STATIC_CHECKPOINT}" ]]; then
  echo "ERROR: static LoRA checkpoint does not exist: ${STATIC_CHECKPOINT}" >&2
  echo "Run train_static_lora.sh first, or set STATIC_CHECKPOINT=/path/to/model.pth" >&2
  exit 1
fi

cd "${WMJ_TEST_DIR}"
echo "========== Static LoRA ResNet152 + original HPSR =========="
echo "Python            : ${PYTHON_BIN}"
echo "Static checkpoint : ${STATIC_CHECKPOINT}"
echo "CUDA device       : ${CUDA_VISIBLE_DEVICES}"
echo "Seed              : 126"
echo "p_rate            : 0.65 on the original 155 convolution layers"
echo "Internal normalize: disabled"
echo "Run log           : ${RUN_LOG}"

"${PYTHON_BIN}" -u -m lora_variants.dynamic_single_block.multi_bottleneck.static_lora_hpsr.main_static_lora_hpsr \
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
