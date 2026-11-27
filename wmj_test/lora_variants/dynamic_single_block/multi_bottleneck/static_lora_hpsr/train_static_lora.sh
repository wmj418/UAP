#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
PYTHON_BIN="/home/ubuntu/anaconda3/envs/wmj/bin/python"
SYNTHETIC_DATA="/mnt/experiment_data/tanzhi/PSP_UAP/wmj/artifitial_imgs1/focus_logit(max)/resnet152"
CHECKPOINT_DIR="${SCRIPT_DIR}/checkpoints"
LOG_DIR="${SCRIPT_DIR}/logs"
TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"

ADAPTER_OUTPUT="${ADAPTER_OUTPUT:-${CHECKPOINT_DIR}/resnet152_static_lora_adapter_r4_a8_seed126_${TIMESTAMP}.pt}"
STATIC_OUTPUT="${STATIC_OUTPUT:-${CHECKPOINT_DIR}/resnet152_static_lora_r4_a8_seed126_${TIMESTAMP}.pth}"
LATEST_OUTPUT="${CHECKPOINT_DIR}/resnet152_static_lora_latest.pth"
TRAIN_LOG="${LOG_DIR}/train_static_lora_seed126_${TIMESTAMP}.log"

mkdir -p "${CHECKPOINT_DIR}" "${LOG_DIR}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME="${TORCH_HOME:-/home/ubuntu/.cache/torch}"
export PYTHONHASHSEED=126
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-static-lora-hpsr}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg-static-lora-hpsr}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

cd "${WMJ_TEST_DIR}"
echo "========== Train fixed static LoRA ResNet152 =========="
echo "Python            : ${PYTHON_BIN}"
echo "Synthetic data    : ${SYNTHETIC_DATA}"
echo "Targets           : layer1[0:2], layer2[0:7], layer3[0:20] (96 convs)"
echo "Labels            : clean ResNet152 argmax pseudo-labels"
echo "Loss              : clean cross entropy only"
echo "Optimizer         : AdamW(lr=5e-4, weight_decay=0)"
echo "Static checkpoint : ${STATIC_OUTPUT}"
echo "Training log      : ${TRAIN_LOG}"

"${PYTHON_BIN}" -u -m lora_variants.dynamic_single_block.multi_bottleneck.static_lora_hpsr.train_static_lora \
  --data_root "${SYNTHETIC_DATA}" \
  --adapter_output "${ADAPTER_OUTPUT}" \
  --static_output "${STATIC_OUTPUT}" \
  --rank 4 \
  --lora_alpha 8 \
  --epochs "${LORA_EPOCHS:-5}" \
  --batch_size 32 \
  --lr 5e-4 \
  --weight_decay 0 \
  --val_fraction 0.2 \
  --split_seed 126 \
  --train_seed 126 \
  --num_workers 0 \
  "$@" 2>&1 | tee "${TRAIN_LOG}"

cp -- "${STATIC_OUTPUT}" "${LATEST_OUTPUT}"
echo "Timestamped static model: ${STATIC_OUTPUT}"
echo "Latest static model     : ${LATEST_OUTPUT}"
