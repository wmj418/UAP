#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_HPSR.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
PROJECT_ROOT="/mnt/experiment_data/tanzhi/PSP_UAP"
SEED=126
PRIOR="hybrid"

# =========================
# 参数网格
# =========================
SHARPNESSES=(0.5 1 2 4)
#SHARPNESSES=(0.1)
#ALPHAS = (0.5 1 2 4)
ALPHAS=(0.1)

# =========================
# 模型列表
# =========================
MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)

# =========================
# 模型对应固定超参数
# =========================
P_RATES=(1.0 1.0 0.9 0.65 0.55)
TEMPERS=(1 5 5 3 5)
NEIGHBOR_STEPS=(0.01 0.01 0.01 0.005 0.01)

# =========================
# 输出时间记录文件
# =========================
TIME_LOG="psp_uap_runtime_log.csv"
echo "Model,Sharpness,Alpha,ElapsedTime(s)" > $TIME_LOG

# =========================
# 循环训练 PSP-UAP（Analysis Only）
# =========================
echo "========== PSP-UAP Analysis Training =========="

for i in "${!MODELS[@]}"; do
    MODEL=${MODELS[$i]}
    NEIGHBOR_STEP=${NEIGHBOR_STEPS[$i]}
    P_RATE=${P_RATES[$i]}
    TEMPER=${TEMPERS[$i]}

    for SHARPNESS in "${SHARPNESSES[@]}"; do
        for ALPHA in "${ALPHAS[@]}"; do

            echo "--------------------------------------"
            echo "Model         : ${MODEL}"
            echo "Prior         : ${PRIOR}"
            echo "Neighbor step : ${NEIGHBOR_STEP}"
            echo "Alpha         : ${ALPHA}"
            echo "Sharpness     : ${SHARPNESS}"
            echo "p_rate        : ${P_RATE}"
            echo "Temperature   : ${TEMPER}"
            echo "--------------------------------------"

            # 记录起始时间
            START_TIME=$(date +%s)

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

            # 记录结束时间
            END_TIME=$(date +%s)
            ELAPSED=$((END_TIME - START_TIME))

            echo "[INFO] Run time for ${MODEL} with sharpness=${SHARPNESS} and alpha=${ALPHA}: ${ELAPSED} seconds"

            # 保存到 CSV
            echo "${MODEL},${SHARPNESS},${ALPHA},${ELAPSED}" >> $TIME_LOG

        done
    done
done

echo "========== All PSP-UAP analysis runs finished =========="
echo "Runtime log saved to ${TIME_LOG}"
