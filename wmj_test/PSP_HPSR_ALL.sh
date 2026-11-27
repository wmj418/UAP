#!/bin/bash
set -e

# =========================
# 基本配置
# =========================
PYTHON_BIN="/home/ubuntu/anaconda3/envs/wmj/bin/python"
SCRIPT=main_HPSR.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
BASE_UAP_DIR="/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/NewResult"
ARCHIVE_UAP_DIR="${BASE_UAP_DIR}/run_archives"
mkdir -p "$ARCHIVE_UAP_DIR"

export CUDA_VISIBLE_DEVICES=0
export TORCH_HOME=/home/ubuntu/.cache/torch

#MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
MODELS=(resnet152)
PRIOR="hybrid"

# =========================
# 10个随机种子
# =========================
SEEDS=(126)

# =========================
# 每个模型对应参数（按顺序一一对应）
# =========================
#P_RATE=(1.0 1.0 0.9 0.65 0.55)
P_RATE=(0.65)
#TEMPER=(1 5 5 3 5)
TEMPER=(3)
#NEIGHBOR_STEP=(0.01 0.01 0.01 0.005 0.01)
NEIGHBOR_STEP=(0.005)
#ALPHA=(1 0.5 1 1 0.5)
ALPHA=(1)
#SHARPNESS=(0.5 4 4 4 0.5)
SHARPNESS=(4)
echo "========== Multi-model 10 Seeds Training =========="
echo "Python     : $PYTHON_BIN"
echo "CUDA device: $CUDA_VISIBLE_DEVICES"
echo "Torch cache: $TORCH_HOME"

# =========================
# 主循环：模型 × 种子
# =========================
for i in "${!MODELS[@]}"; do

    MODEL=${MODELS[$i]}
    P=${P_RATE[$i]}
    T=${TEMPER[$i]}
    STEP=${NEIGHBOR_STEP[$i]}
    A=${ALPHA[$i]}
    S=${SHARPNESS[$i]}

    echo "======================================"
    echo "Running Model: $MODEL"
    echo "======================================"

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
        RUN_TIMESTAMP=$(date +%Y%m%d_%H%M%S)

        "$PYTHON_BIN" "$SCRIPT" \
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

        # main_HPSR.py uses a fixed filename and would overwrite the preceding
        # run. Preserve this run immediately under a timestamped archive name.
        SOURCE_NPY=$(find "$BASE_UAP_DIR" -maxdepth 1 -type f \
          -name "*${MODEL}*seed=${SEED}*prior=${PRIOR}*.npy" \
          -newermt "@${START_TIME}" \
          -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)
        if [[ -z "$SOURCE_NPY" ]]; then
            echo "ERROR: no final UAP was found for model=${MODEL}, seed=${SEED}" >&2
            exit 1
        fi

        ARCHIVE_NPY="${ARCHIVE_UAP_DIR}/HPSR_model=${MODEL}_seed=${SEED}_time=${RUN_TIMESTAMP}_prior=${PRIOR}_p_rate=${P}_sharpness=${S}_alpha=${A}.npy"
        cp -- "$SOURCE_NPY" "$ARCHIVE_NPY"
        echo "Original UAP: $SOURCE_NPY"
        echo "Archived UAP: $ARCHIVE_NPY"

    done
done

echo "========== All runs finished =========="
