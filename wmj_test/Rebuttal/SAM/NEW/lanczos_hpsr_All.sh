#!/bin/bash
set -e

PYTHON=python
SCRIPT=/mnt/experiment_data/tanzhi/PSP_UAP/Rebuttal/SAM/NEW/curvature_2nd_order.py

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
OUTPUT_DIR="./lanczos_results"

# All 5 models (negative eigenvalues are valid in non-convex opt — do not exclude)
MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)

# Per-model HPSR parameters matching paper Appendix / training configs
# VGG19: alpha=1, sharpness=4 (paper Appendix C.2)
P_RATES=(1.0 1.0 0.9 0.65 0.55)
TEMPERS=(1 5 5 3 5)
NEIGHBOR_STEPS=(0.01 0.01 0.01 0.005 0.01)
ALPHAS=(1 0.5 1 1 0.5)
SHARPNESSES=(0.5 4 4 4 1)

SEED=126
MAX_ITER=5000
PATIENCE=5
LANCZOS_STEPS=15
EVAL_PRIOR_SETS=10
CKPT_INTERVAL=200
WARMUP=200

echo "=============================================="
echo " HPSR Lanczos Curvature Estimation"
echo " Models: ${MODELS[@]}"
echo " Max iters: $MAX_ITER  |  Warmup: $WARMUP"
echo " Checkpoint interval: $CKPT_INTERVAL"
echo " Fixed prior sets: $EVAL_PRIOR_SETS"
echo " Measuring: lambda_min, lambda_max, spectral_norm"
echo " Diagnostic loss: J_base = (1/3)(J_gauss+J_jigsaw+J_perlin)"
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
    echo "max_iter      : ${MAX_ITER}"
    echo "warmup        : ${WARMUP}"
    echo "ckpt_interval : ${CKPT_INTERVAL}"
    echo "--------------------------------------"

    $PYTHON $SCRIPT \
        --surrogate_model ${MODEL} \
        --data_path ${DATA_PATH} \
        --max_iter ${MAX_ITER} \
        --warmup ${WARMUP} \
        --ckpt_interval ${CKPT_INTERVAL} \
        --neighbor_step ${NEIGHBOR_STEP} \
        --alpha ${ALPHA} \
        --sharpness ${SHARPNESS} \
        --p_rate ${P_RATE} \
        --temper ${TEMPER} \
        --patience_interval ${PATIENCE} \
        --lanczos_steps ${LANCZOS_STEPS} \
        --eval_prior_sets ${EVAL_PRIOR_SETS} \
        --seed ${SEED} \
        --re_weight \
        --p_active \
        --output_dir ${OUTPUT_DIR}
done

echo ""
echo "========== Done =========="
echo "Results: ${OUTPUT_DIR}/lanczos_hpsr_<model>.csv"
