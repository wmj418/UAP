#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_PATH="${DATA_PATH:-$PROJECT_ROOT/data/Imagenet/val}"
LORA_DIR="${LORA_DIR:-$SCRIPT_DIR/lora_variants/checkpoints}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/results/lora_hpsr}"
LOG_DIR="${LOG_DIR:-$OUTPUT_DIR/logs}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

LORA_LAYER12_PATH="${LORA_LAYER12_PATH:-$LORA_DIR/resnet152_layer12_r4_a8_seed0.pt}"
LORA_LAYER3_PATH="${LORA_LAYER3_PATH:-$LORA_DIR/resnet152_layer3_early_r4_a8_seed1.pt}"

SEEDS=(126)

for SEED in "${SEEDS[@]}"; do
  echo "Running ResNet152 LoRA-HPSR, seed=$SEED"
  "$PYTHON_BIN" "$SCRIPT_DIR/main_HPSR_LoRA.py" \
    --surrogate_model resnet152 \
    --data_path "$DATA_PATH" \
    --lora_layer12_path "$LORA_LAYER12_PATH" \
    --lora_layer3_path "$LORA_LAYER3_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --prior hybrid \
    --neighbor_step 0.005 \
    --alpha 1 \
    --sharpness 4 \
    --p_active \
    --p_rate 0.65 \
    --temper 3 \
    --diagnostic_interval 20 \
    --diagnostic_samples 64 \
    --diagnostic_batch_size 8 \
    --seed "$SEED" \
    --re_weight \
    --input_transform \
    2>&1 | tee "$LOG_DIR/resnet152_lora_hpsr_seed=${SEED}.log"
done

echo "All LoRA-HPSR runs finished."
echo "HPSR logs saved under: $LOG_DIR"
