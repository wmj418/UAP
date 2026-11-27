#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
MAIN=main.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

MODEL="vgg19"
PRIOR="gauss"

# =========================
# 5个随机种子
# =========================
SEEDS=(100 42 555)

echo "========== VGG19 5 Seeds Training =========="

for SEED in "${SEEDS[@]}"; do

    echo "--------------------------------------"
    echo "Model : ${MODEL}"
    echo "Seed  : ${SEED}"
    echo "--------------------------------------"

    $PYTHON $MAIN \
      --surrogate_model $MODEL \
      --data_path $DATA_PATH \
      --p_rate 1.0 \
      --p_active \
      --prior $PRIOR \
      --re_weight \
      --temper 5 \
      --input_transform \
      --seed $SEED

done

echo "========== All VGG19 5 seeds runs finished =========="