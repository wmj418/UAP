#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
MAIN=main.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

# =========================
# 模型-先验-参数 显式绑定
# =========================
MODEL=(vgg16 resnet50)
PRIOR=(gauss jigsaw)
P_RATE=(1.0 0.7)

SEEDS=(100 42 555)

echo "========== Paired Configuration Experiment =========="

for SEED in "${SEEDS[@]}"; do

  # -------------------------
  # vgg16 -> gauss + 1.0
  # -------------------------
  echo "--------------------------------------"
  echo "Model: vgg16 | Prior: gauss | p_rate: 1.0 | Seed: $SEED"
  echo "--------------------------------------"

  $PYTHON $MAIN \
    --surrogate_model vgg16 \
    --data_path "$DATA_PATH" \
    --prior gauss \
    --p_rate 1.0 \
    --p_active \
    --re_weight \
    --temper 5 \
    --input_transform \
    --seed "$SEED"

  # -------------------------
  # resnet50 -> jigsaw + 0.7
  # -------------------------
  echo "--------------------------------------"
  echo "Model: resnet50 | Prior: jigsaw | p_rate: 0.7 | Seed: $SEED"
  echo "--------------------------------------"

  $PYTHON $MAIN \
    --surrogate_model resnet50 \
    --data_path "$DATA_PATH" \
    --prior jigsaw \
    --p_rate 0.7 \
    --p_active \
    --re_weight \
    --temper 5 \
    --input_transform \
    --seed "$SEED"

done

echo "========== All paired experiments finished =========="