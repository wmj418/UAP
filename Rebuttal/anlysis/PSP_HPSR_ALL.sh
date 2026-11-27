#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_HPSR.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
#MODELS=(resnet152)
PRIOR="hybrid"

# =========================
# 10个随机种子
# =========================
SEEDS=(126)

# =========================
# 每个模型对应参数（按顺序一一对应）
# =========================
P_RATE=(1.0 1.0 0.9 0.65 0.55)
TEMPER=(1 5 5 3 5)
#TEMPER=(3)
NEIGHBOR_STEP=(0.01 0.01 0.01 0.005 0.01)
#NEIGHBOR_STEP=(0.005)
#ALPHA=(1 0.5 1 1 0.5)
#ALPHA=(1)
ALPHA=(0 0 0 0 0)
SHARPNESS=(0.5 4 4 4 0.5)
#SHARPNESS=(4)
echo "========== HP (α=0) Training =========="

for i in "${!MODELS[@]}"; do
    MODEL=${MODELS[$i]}
    P=${P_RATE[$i]}
    T=${TEMPER[$i]}
    STEP=${NEIGHBOR_STEP[$i]}
    S=${SHARPNESS[$i]}

    for SEED in "${SEEDS[@]}"; do
        echo "HP | $MODEL | seed=$SEED"
        $PYTHON $SCRIPT \
          --surrogate_model $MODEL --data_path $DATA_PATH --prior $PRIOR \
          --neighbor_step $STEP --alpha 0 --sharpness $S \
          --p_active --p_rate $P --temper $T --seed $SEED \
          --re_weight --input_transform
    done
done

#echo "========== HPSR (α>0) Training =========="
#
#HPSR_ALPHAS=(1 0.5 0.5 1 0.5)
#HPSR_SHARPNESSES=(0.5 4 1 4 1)
#
#for i in "${!MODELS[@]}"; do
#    MODEL=${MODELS[$i]}
#    P=${P_RATE[$i]}
#    T=${TEMPER[$i]}
#    STEP=${NEIGHBOR_STEP[$i]}
#    A=${HPSR_ALPHAS[$i]}
#    S=${HPSR_SHARPNESSES[$i]}
#
#    for SEED in "${SEEDS[@]}"; do
#        echo "HPSR | $MODEL | α=$A | seed=$SEED"
#        $PYTHON $SCRIPT \
#          --surrogate_model $MODEL --data_path $DATA_PATH --prior $PRIOR \
#          --neighbor_step $STEP --alpha $A --sharpness $S \
#          --p_active --p_rate $P --temper $T --seed $SEED \
#          --re_weight --input_transform
#    done
#done
#
#echo "========== All runs finished =========="