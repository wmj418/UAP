#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
STATIC_OUTPUT="${SCRIPT_DIR}/checkpoints/resnet152_static_lora_r4_a8_seed126_${RUN_TIMESTAMP}.pth"
ADAPTER_OUTPUT="${SCRIPT_DIR}/checkpoints/resnet152_static_lora_adapter_r4_a8_seed126_${RUN_TIMESTAMP}.pt"

export RUN_TIMESTAMP STATIC_OUTPUT ADAPTER_OUTPUT
bash "${SCRIPT_DIR}/train_static_lora.sh"

export STATIC_CHECKPOINT="${STATIC_OUTPUT}"
bash "${SCRIPT_DIR}/run_static_lora_hpsr.sh"

