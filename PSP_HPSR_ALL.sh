#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_HPSR.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

#MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
MODELS=(resnet152)
PRIOR="hybrid"

# =========================
# 10个随机种子
# =========================
SEEDS=(0 1 100 123 126 234 555 666 999 1000 1234 2026 5000 6666 9999)

# =========================
# 每个模型对应参数（按顺序一一对应）
# =========================
#P_RATE=(1.0 1.0 0.9 0.65 0.55)
P_RATE=(0.65)
#TEMPER=(1 5 5 3 5)
TEMPER=(3)
#NEIGHBOR_STEP=(0.01 0.01 0.01 0.005 0.01)
NEIGHBOR_STEP=(0.005)
#ALPHA=(1 0.5 1 1 0.5)
ALPHA=(1)
#SHARPNESS=(0.5 4 4 4 0.5)
SHARPNESS=(4)
echo "========== Multi-model 10 Seeds Training =========="

# =========================
# 主循环：模型 × 种子
# =========================
for i in "${!MODELS[@]}"; do

    MODEL=${MODELS[$i]}
    P=${P_RATE[$i]}
    T=${TEMPER[$i]}
    STEP=${NEIGHBOR_STEP[$i]}
    A=${ALPHA[$i]}
    S=${SHARPNESS[$i]}

    echo "======================================"
    echo "Running Model: $MODEL"
    echo "======================================"

    for SEED in "${SEEDS[@]}"; do

        echo "--------------------------------------"
        echo "Model      : $MODEL"
        echo "Seed       : $SEED"
        echo "P_rate     : $P"
        echo "Temper     : $T"
        echo "Neighbor   : $STEP"
        echo "Alpha      : $A"
        echo "Sharpness  : $S"
        echo "--------------------------------------"

        START_TIME=$(date +%s)

        $PYTHON $SCRIPT \
          --surrogate_model $MODEL \
          --data_path $DATA_PATH \
          --prior $PRIOR \
          --neighbor_step $STEP \
          --alpha $A \
          --sharpness $S \
          --p_active \
          --p_rate $P \
          --temper $T \
          --seed $SEED \
          --re_weight \
          --input_transform

    done
done

echo "========== All runs finished =========="