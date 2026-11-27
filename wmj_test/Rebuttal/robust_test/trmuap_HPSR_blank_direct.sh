#!/bin/bash
set -e

PYTHON=python
TRAIN_SCRIPT=train_trmuap_HPSR.py
EVAL_SCRIPT=main_HPSR.py

PROJECT_ROOT="/mnt/experiment_data/tanzhi/PSP_UAP"
DATASET=imagenet
DATA_PATH='/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val'
UAP_ROOT="/mnt/experiment_data/tanzhi/PSP_UAP/Rebuttal/robust_test/results"

PRIOR="hybrid_blank_direct"

MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
NEIGHBOR_STEPS=(0.0001 0.001 0.001 0.001 0.0001)
ALPHAS=(0.5 0.5 0.5 1.0 0.5)
SHARPNESSES=(0.1 4.0 1.0 3.0 1.0)
P_RATES=(1.0 0.8 0.8 0.3 0.55)
N_RATES=(0.2 0.7 0.8 0.2 0.2)
LAMBDAS=(1.0 1.0 0.5 1.5 1.0)
GAUSS_T0S=(400 400 400 0 0)
GAUSS_GAMMAS=(10 2 10 0 0)
STDS=(10 10 10 0 0)
SEEDS=(123)

# =========================
# Step 1: Train hybrid_blank_direct
# =========================
echo "========== Training (hybrid_blank_direct) =========="

for i in "${!MODELS[@]}"; do
for SEED in "${SEEDS[@]}"; do
    MODEL=${MODELS[$i]}
    NEIGHBOR_STEP=${NEIGHBOR_STEPS[$i]}
    ALPHA=${ALPHAS[$i]}
    SHARPNESS=${SHARPNESSES[$i]}
    P_RATE=${P_RATES[$i]}
    N_RATE=${N_RATES[$i]}
    LAM=${LAMBDAS[$i]}
    GAUSS_T0=${GAUSS_T0S[$i]}
    GAUSS_GAMMA=${GAUSS_GAMMAS[$i]}
    STD=${STDS[$i]}

    if [ "$GAUSS_T0" -ne 0 ]; then
        EXTRA_ARGS="--std ${STD} --gauss_t0 ${GAUSS_T0} --gauss_gamma ${GAUSS_GAMMA}"
    else
        EXTRA_ARGS=""
    fi

    echo "Train (blank_direct) | ${MODEL} | seed=${SEED}"

    $PYTHON $TRAIN_SCRIPT \
        --surrogate_model ${MODEL} \
        --target_model ${MODEL} \
        --val_dataset_name ${DATASET} \
        --prior ${PRIOR} \
        --neighbor_step ${NEIGHBOR_STEP} \
        --alpha ${ALPHA} \
        --sharpness ${SHARPNESS} \
        --p_active --n_active \
        --p_rate ${P_RATE} \
        --n_rate ${N_RATE} \
        --lam ${LAM} \
        --seed ${SEED} \
        $EXTRA_ARGS
done
done

echo "Training done"

# =========================
# Step 2: Evaluation
# =========================
echo ""
echo "========== Evaluation =========="

for i in "${!MODELS[@]}"; do
for SEED in "${SEEDS[@]}"; do
    MODEL=${MODELS[$i]}
    P_RATE=${P_RATES[$i]}
    N_RATE=${N_RATES[$i]}
    LAM=${LAMBDAS[$i]}
    SHARPNESS=${SHARPNESSES[$i]}
    ALPHA=${ALPHAS[$i]}

    UAP_PATH="${UAP_ROOT}/TRM_UAP_HPSR_${MODEL}_dataset=${DATASET}_p_rate=${P_RATE}_n_rate=${N_RATE}_sharpness=${SHARPNESS}_alpha=${ALPHA}_seed=${SEED}_lambda=${LAM}_prior=${PRIOR}.npy"

    echo "Eval | ${MODEL} | seed=${SEED}"
    cd /mnt/experiment_data/tanzhi/PSP_UAP
    $PYTHON $EVAL_SCRIPT \
        --surrogate_model ${MODEL} \
        --data_path ${DATA_PATH} \
        --uap_path ${UAP_PATH}
done
done

# =========================
# Step 3: Outlier Robustness Test
# =========================
echo ""
echo "========== Outlier Robustness Test =========="
ROBUST_TEST_DIR="/mnt/experiment_data/tanzhi/PSP_UAP/Rebuttal/robust_test"

for i in "${!MODELS[@]}"; do
for SEED in "${SEEDS[@]}"; do
    MODEL=${MODELS[$i]}
    P_RATE=${P_RATES[$i]}
    N_RATE=${N_RATES[$i]}
    LAM=${LAMBDAS[$i]}
    SHARPNESS=${SHARPNESSES[$i]}
    ALPHA=${ALPHAS[$i]}

    UAP_PATH="${UAP_ROOT}/TRM_UAP_HPSR_${MODEL}_dataset=${DATASET}_p_rate=${P_RATE}_n_rate=${N_RATE}_sharpness=${SHARPNESS}_alpha=${ALPHA}_seed=${SEED}_lambda=${LAM}_prior=${PRIOR}.npy"

    echo "Outlier test | ${MODEL} | seed=${SEED}"
    cd "$ROBUST_TEST_DIR"
    $PYTHON test_outlier_robustness.py \
        --uap_path "${UAP_PATH}" \
        --model "${MODEL}" \
        --iterations 500
done
done

echo ""
echo "========== All done =========="
