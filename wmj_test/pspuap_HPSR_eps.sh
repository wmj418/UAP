#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_HP_DelInner.py             # PSP-UAP训练+HPSR评估脚本

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
PROJECT_ROOT="/mnt/experiment_data/tanzhi/PSP_UAP"
UAP_ROOT="${PROJECT_ROOT}/../UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/DEL_INNER"

SEED=126
PRIOR="hybrid"                  # PSP-UAP混合先验

# =========================
# 模型列表
# =========================
MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)

# =========================
# 模型对应超参数（一一对应）
# =========================
P_RATES=(1.0 1.0 0.9 0.65 0.55)
TEMPER=(1 5 5 3 5)
#NEIGHBOR_STEPS=(0.01 0.01 0.01 0.005 0.01)
#ALPHAS=(1 0.5 0.5 1 0.5)
SHARPNESSES=(0.5 4 1 4 1)
# EPS 只有两种，每个模型都跑
#EPSILONS=($(awk "BEGIN {print 8/255}") $(awk "BEGIN {print 16/255}"))

# =========================
# 循环训练 PSP-UAP + HPSR
# =========================
echo "========== Training PSP-UAPs with HPSR =========="

for i in "${!MODELS[@]}"; do
    MODEL=${MODELS[$i]}
#    NEIGHBOR_STEP=${NEIGHBOR_STEPS[$i]}
#    ALPHA=${ALPHAS[$i]}
    SHARPNESS=${SHARPNESSES[$i]}
    P_RATE=${P_RATES[$i]}
    TEMPERATURE=${TEMPER[$i]}

#    for EPS in "${EPSILONS[@]}"; do
        echo "--------------------------------------"
        echo "Training PSP-UAP with HPSR"
        echo "Model         : ${MODEL}"
        echo "Epsilon       : ${EPS}"
        echo "Neighbor step : ${NEIGHBOR_STEP}"
        echo "Alpha         : ${ALPHA}"
        echo "Sharpness     : ${SHARPNESS}"
        echo "p_rate        : ${P_RATE}"
        echo "Temperature   : ${TEMPERATURE}"
        echo "--------------------------------------"

#        $PYTHON $SCRIPT \
#          --surrogate_model ${MODEL} \
#          --data_path ${DATA_PATH} \
#          --prior ${PRIOR} \
#          --epsilon ${EPS} \
#          --neighbor_step ${NEIGHBOR_STEP} \
#          --alpha ${ALPHA} \
#          --sharpness ${SHARPNESS} \
#          --p_active \
#          --p_rate ${P_RATE} \
#          --temper ${TEMPERATURE} \
#          --seed ${SEED} \
#          --re_weight \
#          --input_transform
          $PYTHON $SCRIPT \
          --surrogate_model ${MODEL} \
          --data_path ${DATA_PATH} \
          --prior ${PRIOR} \
          --sharpness ${SHARPNESS} \
          --p_active \
          --p_rate ${P_RATE} \
          --temper ${TEMPERATURE} \
          --seed ${SEED} \
          --input_transform
    done
#done
echo "========== All PSP-UAP training and HPSR evaluation finished =========="
