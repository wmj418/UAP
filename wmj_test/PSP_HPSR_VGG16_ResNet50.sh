#!/bin/bash
set -e

PYTHON=python
SCRIPT=main_HPSR.py

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

# =========================
# 实验参数（全部显式）
# =========================
ALPHA=0.5

# vgg16 setting
VGG_MODEL=vgg16
VGG_SHARPNESS=4
VGG_P_RATE=1.0
VGG_TEMPER=5

# resnet50 setting
RES_MODEL=resnet50
RES_SHARPNESS=1
RES_P_RATE=0.7
RES_TEMPER=3

SEEDS=(100 42 555)

echo "========== HPSR Full Parameter Experiments =========="

for SEED in "${SEEDS[@]}"; do

    echo "======================================"
    echo "Seed: $SEED"
    echo "======================================"

    # =========================
    # VGG16
    # =========================
    echo "[VGG16] sharpness=$VGG_SHARPNESS eps=$EPS alpha=$ALPHA p_rate=$VGG_P_RATE seed=$SEED"

    $PYTHON $SCRIPT \
      --surrogate_model "$VGG_MODEL" \
      --data_path "$DATA_PATH" \
      --prior hybrid \
      --sharpness "$VGG_SHARPNESS" \
      --alpha "$ALPHA" \
      --p_rate "$VGG_P_RATE" \
      --p_active \
      --re_weight \
      --temper "$VGG_TEMPER" \
      --input_transform \
      --seed "$SEED"

    # =========================
    # RESNET50
    # =========================
    echo "[RESNET50] sharpness=$RES_SHARPNESS eps=$EPS alpha=$ALPHA p_rate=$RES_P_RATE seed=$SEED"

    $PYTHON $SCRIPT \
      --surrogate_model "$RES_MODEL" \
      --data_path "$DATA_PATH" \
      --prior hybrid \
      --sharpness "$RES_SHARPNESS" \
      --alpha "$ALPHA" \
      --p_rate "$RES_P_RATE" \
      --p_active \
      --re_weight \
      --temper "$RES_TEMPER" \
      --input_transform \
      --seed "$SEED"

done

echo "========== All experiments finished =========="