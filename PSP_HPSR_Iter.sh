#!/bin/bash

# ===============================
# 基本路径配置
# ===============================
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
UAP_ROOT="/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP"

# ===============================
# 轮次 & 模型列表
# ===============================
ITERS=(400 800 1600)

MODELS=(
  "alexnet"
  "vgg16"
  "vgg19"
  "resnet152"
  "googlenet"
)

# 模型名 -> 目录名 映射
declare -A MODEL_DIR_MAP=(
  ["alexnet"]="AlexNet"
  ["vgg16"]="VGG16"
  ["vgg19"]="VGG19"
  ["resnet152"]="ResNet152"
  ["googlenet"]="GoogleNet"
)

# ===============================
# 主循环
# ===============================
for model in "${MODELS[@]}"; do
  for iter in "${ITERS[@]}"; do

    # ===============================
    # 根据模型设置 prior
    # ===============================
    if [[ "$model" == "alexnet" || "$model" == "vgg16" || "$model" == "vgg19" ]]; then
      prior="gauss"
    else
      prior="jigsaw"
    fi

    MODEL_DIR_NAME="${MODEL_DIR_MAP[$model]}"
    UAP_PATH="${UAP_ROOT}/${MODEL_DIR_NAME}/PSP_UAP_ORI_${model}_${prior}_checkpoint_delta_iter_${iter}.npy"

    # 路径检查
    if [ ! -f "${UAP_PATH}" ]; then
      echo "Skip (UAP not found): ${UAP_PATH}"
      continue
    fi

    echo "=========================================="
    echo "Model : ${model}"
    echo "Iter  : ${iter}"
    echo "Prior : ${prior}"
    echo "UAP   : ${UAP_PATH}"
    echo "=========================================="

    python main_HPSR.py \
      --surrogate_model "${model}" \
      --data_path "${DATA_PATH}" \
      --uap_path "${UAP_PATH}"

  done
done
