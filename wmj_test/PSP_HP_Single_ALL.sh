#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_HPSR_Select_Single.py
DATA_PATH="/home/ubuntu/tanzhi/data/Imagenet/val"

MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
#MODELS=(resnet152)
PRIOR="hybrid"

# =========================
# 10个随机种子
# =========================

# =========================
# 每个模型对应参数（按顺序一一对应）
# =========================
P_RATE=(1.0 1.0 0.9 0.65 0.55)
TEMPER=(1 5 5 3 5)
#echo "========== Multi-model 10 Seeds Training =========="

# =========================
# 主循环：模型 × 种子
# =========================
for i in "${!MODELS[@]}"; do

    MODEL=${MODELS[$i]}
    P=${P_RATE[$i]}
    T=${TEMPER[$i]}


        echo "--------------------------------------"
        echo "Model      : $MODEL"
        echo "P_rate     : $P"
        echo "Temper     : $T"
        echo "--------------------------------------"
        START_TIME=$(date +%s)
        $PYTHON $SCRIPT \
          --surrogate_model $MODEL \
          --data_path $DATA_PATH \
          --prior $PRIOR \
          --p_active \
          --p_rate $P \
          --temper $T \
          --re_weight \
          --input_transform

    done
done

echo "========== All runs finished =========="