#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=main_runtime.py

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

SEED=126

# =========================
# 模型列表
# =========================
MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)

# =========================
# 超参数（对应）
# =========================
P_RATES=(1.0 1.0 1.0 0.65 0.55)
TEMPERS=(1 5 5 3 5)
PRIORS=(gauss gauss gauss jigsaw jigsaw)   # ✅ 改名避免冲突

# =========================
# 总日志文件
# =========================
LOG_FILE="/mnt/experiment_data/tanzhi/UAP_DATA/Runtime/runtime_batch/psp_uap_batch_time.log"

echo "========== PSP-UAP Analysis Training ==========" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE

# =========================
# 总计时开始
# =========================
TOTAL_START=$(date +%s)

# =========================
# 循环训练
# =========================
for i in "${!MODELS[@]}"; do

    MODEL=${MODELS[$i]}
    P_RATE=${P_RATES[$i]}
    TEMPER=${TEMPERS[$i]}
    PRIOR=${PRIORS[$i]}

    echo "--------------------------------------" | tee -a $LOG_FILE
    echo "Model       : ${MODEL}" | tee -a $LOG_FILE
    echo "Prior       : ${PRIOR}" | tee -a $LOG_FILE
    echo "p_rate      : ${P_RATE}" | tee -a $LOG_FILE
    echo "Temperature : ${TEMPER}" | tee -a $LOG_FILE
    echo "--------------------------------------" | tee -a $LOG_FILE

    # ===== 单次运行计时 =====
    RUN_START=$(date +%s)

    $PYTHON $SCRIPT \
      --surrogate_model ${MODEL} \
      --data_path ${DATA_PATH} \
      --prior ${PRIOR} \
      --p_active \
      --p_rate ${P_RATE} \
      --temper ${TEMPER} \
      --seed ${SEED} \
      --re_weight \
      --input_transform

    RUN_END=$(date +%s)
    RUN_TIME=$((RUN_END - RUN_START))

    echo "Run time: ${RUN_TIME} seconds" | tee -a $LOG_FILE
    echo "" | tee -a $LOG_FILE

done

# =========================
# 总时间
# =========================
TOTAL_END=$(date +%s)
TOTAL_TIME=$((TOTAL_END - TOTAL_START))

echo "======================================" | tee -a $LOG_FILE
echo "All runs finished" | tee -a $LOG_FILE
echo "Total time: ${TOTAL_TIME} seconds" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE