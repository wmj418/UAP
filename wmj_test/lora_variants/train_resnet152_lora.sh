#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/wmj/artifitial_imgs1/focus_logit(max)/resnet152}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/checkpoints}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

COMMON_ARGS=(
  --data-root "$DATA_ROOT"
  --output-dir "$OUTPUT_DIR"
  --rank 4
  --lora-alpha 4
  --epochs 5
  --batch-size 32
  --lr 1e-4
  --weight-decay 1e-4
  --split-seed 126
  --bootstrap
  --amp
)

"$PYTHON_BIN" "$SCRIPT_DIR/train_resnet152_lora.py" \
  "${COMMON_ARGS[@]}" \
  --variant layer12 \
  --train-seed 0 \
  2>&1 | tee "$LOG_DIR/resnet152_layer12_r4_a8_seed0.log"

"$PYTHON_BIN" "$SCRIPT_DIR/train_resnet152_lora.py" \
  "${COMMON_ARGS[@]}" \
  --variant layer3_early \
  --train-seed 1 \
  2>&1 | tee "$LOG_DIR/resnet152_layer3_early_r4_a8_seed1.log"

echo "Adapters saved under: $OUTPUT_DIR"
echo "Training logs saved under: $LOG_DIR"
