#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_HPSR_Neighbor_rebuttal.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

MODELS=(vgg16 vgg19 resnet152 googlenet)
#MODELS=(resnet152)
#MODELS=(alexnet)
PRIOR="hybrid"

# =========================
# 10个随机种子
# =========================
SEEDS=(126)

# =========================
# 每个模型对应参数（按顺序一一对应）
# =========================
P_RATE=(1.0 0.9 0.65 0.55)
#P_RATE=(1)
TEMPER=(5 5 3 5)
#TEMPER=(1)
ALPHA=(0.5 1 1 0.5)
#ALPHA=(1)
SHARPNESS=(4 4 4 0.5)
#SHARPNESS=(0.5)
# 所有 NEIGHBOR_STEP 候选值（每个模型都跑全部）
#NEIGHBOR_STEPS_ALL=(0.0001 0.0005 0.001 0.005 0.01 0.05 0.1 0.5 1)
NEIGHBOR_STEPS_ALL=(0.00000001 100)
echo "========== Multi-model × Multi-step × Multi-seed Training =========="

# =========================
# 主循环：模型 × NEIGHBOR_STEP × 种子
# =========================
for i in "${!MODELS[@]}"; do

    MODEL=${MODELS[$i]}
    P=${P_RATE[$i]}
    T=${TEMPER[$i]}
    A=${ALPHA[$i]}
    S=${SHARPNESS[$i]}

    echo "======================================"
    echo "Running Model: $MODEL"
    echo "======================================"

    for STEP in "${NEIGHBOR_STEPS_ALL[@]}"; do

        echo "**************************************"
        echo "Model: $MODEL  |  NEIGHBOR_STEP: $STEP"
        echo "**************************************"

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
done

echo "========== All runs finished =========="