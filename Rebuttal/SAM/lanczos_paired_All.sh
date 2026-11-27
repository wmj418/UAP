#!/bin/bash
set -e

# =========================
# Paired Lanczos λ_max: HP vs HPSR (same priors, same checkpoint)
# =========================
PYTHON=python
SCRIPT=lanczos_paired_experiment.py

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
OUTPUT_DIR="./lanczos_results"

# =========================
# 模型列表 & 对应超参数（与 PSP_UAP / PSP_HPSR 训练一致）
# =========================
MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)

# HPSR parameters (non-zero alpha for HPSR vs HP comparison)
P_RATES=(1.0 1.0 0.9 0.65 0.55)
TEMPERS=(1 5 5 3 5)
NEIGHBOR_STEPS=(0.01 0.01 0.01 0.005 0.01)
ALPHAS=(1 0.5 0.5 1 0.5)
SHARPNESSES=(0.5 4 1 4 1)
SEED=126
MAX_ITER=3000
LANCZOS_STEPS=15

echo "=============================================="
echo " Paired Lanczos λ_max Experiment"
echo " HP vs HPSR — same priors, same checkpoints"
echo " Checkpoint interval: 100 iters"
echo " Max iterations: $MAX_ITER"
echo "=============================================="

for i in "${!MODELS[@]}"; do
    MODEL=${MODELS[$i]}
    P_RATE=${P_RATES[$i]}
    TEMPER=${TEMPERS[$i]}
    NEIGHBOR_STEP=${NEIGHBOR_STEPS[$i]}
    ALPHA=${ALPHAS[$i]}
    SHARPNESS=${SHARPNESSES[$i]}

    echo ""
    echo "--------------------------------------"
    echo "Model         : ${MODEL}"
    echo "p_rate        : ${P_RATE}"
    echo "temper        : ${TEMPER}"
    echo "neighbor_step : ${NEIGHBOR_STEP}"
    echo "alpha         : ${ALPHA}"
    echo "sharpness     : ${SHARPNESS}"
    echo "seed          : ${SEED}"
    echo "lanczos_steps : ${LANCZOS_STEPS}"
    echo "--------------------------------------"

    $PYTHON $SCRIPT \
        --model ${MODEL} \
        --data_path ${DATA_PATH} \
        --max_iter ${MAX_ITER} \
        --neighbor_step ${NEIGHBOR_STEP} \
        --alpha ${ALPHA} \
        --sharpness ${SHARPNESS} \
        --p_rate ${P_RATE} \
        --temper ${TEMPER} \
        --lanczos_steps ${LANCZOS_STEPS} \
        --seed ${SEED} \
        --output_dir ${OUTPUT_DIR}
done

echo ""
echo "========== All Lanczos experiments finished =========="
echo "Results saved to: ${OUTPUT_DIR}/lanczos_paired_<model>.csv"
