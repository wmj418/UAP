#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_Analysis.py          # PSP-UAP 仅训练 + 分析脚本（无评测）

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
PROJECT_ROOT="/mnt/experiment_data/tanzhi/PSP_UAP"

SEED=126
PRIOR="hybrid"

# =========================
# 模型列表
# =========================
MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)

# =========================
# 模型对应超参数（严格一一对应）
# =========================
P_RATES=(1.0 1.0 0.9 0.65 0.55)
TEMPERS=(1 5 5 3 5)
NEIGHBOR_STEPS=(0.001 0.001 0.001 0.001 0.001)
ALPHAS=(1 0.5 0.5 1 0.5)
#ALPHAS=(0 0 0 0 0)
SHARPNESSES=(0.5 4 1 4 1)

# =========================
# 循环训练 PSP-UAP（Analysis Only）
# =========================
echo "========== PSP-UAP Analysis Training =========="

for i in "${!MODELS[@]}"; do
    MODEL=${MODELS[$i]}
    NEIGHBOR_STEP=${NEIGHBOR_STEPS[$i]}
    ALPHA=${ALPHAS[$i]}
    SHARPNESS=${SHARPNESSES[$i]}
    P_RATE=${P_RATES[$i]}
    TEMPER=${TEMPERS[$i]}

    echo "--------------------------------------"
    echo "Model         : ${MODEL}"
    echo "Prior         : ${PRIOR}"
    echo "Epsilon       : ${EPS}"
    echo "Neighbor step : ${NEIGHBOR_STEP}"
    echo "Alpha         : ${ALPHA}"
    echo "Sharpness     : ${SHARPNESS}"
    echo "p_rate        : ${P_RATE}"
    echo "Temperature   : ${TEMPER}"
    echo "--------------------------------------"

    $PYTHON $SCRIPT \
      --surrogate_model ${MODEL} \
      --data_path ${DATA_PATH} \
      --prior ${PRIOR} \
      --neighbor_step ${NEIGHBOR_STEP} \
      --alpha ${ALPHA} \
      --sharpness ${SHARPNESS} \
      --p_active \
      --p_rate ${P_RATE} \
      --temper ${TEMPER} \
      --seed ${SEED} \
      --re_weight \
      --input_transform
done

echo "========== All PSP-UAP analysis runs finished =========="
