#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"

PYTHON_BIN="/home/ubuntu/anaconda3/envs/wmj/bin/python"
LORA_INNER_STEPS_VALUE="${LORA_INNER_STEPS:-5}"
REFRESH_INTERVAL_VALUE="${LORA_REFRESH_INTERVAL:-5}"
MAX_ITERATIONS="${MAX_ITER:-10000}"
CHECKPOINT_INTERVAL_VALUE="${CHECKPOINT_INTERVAL:-1}"
PROBE_BATCH_SIZE_VALUE="${PROBE_BATCH_SIZE:-64}"
PROBE_INTERVAL_VALUE="${PROBE_INTERVAL:-10}"

DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
SYNTHETIC_ROOT="/mnt/experiment_data/tanzhi/PSP_UAP/wmj/artifitial_imgs1/focus_logit(max)"
OUTPUT_PATH="${SCRIPT_DIR}/results"
LOG_PATH="${SCRIPT_DIR}/logs"
mkdir -p "${OUTPUT_PATH}" "${LOG_PATH}"

export MPLCONFIGDIR="/tmp/matplotlib-multi-model-variant-only-hpsr"
export XDG_CACHE_HOME="/tmp/xdg-multi-model-variant-only-hpsr"
export TORCH_HOME=/home/ubuntu/.cache/torch
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

# By default each surrogate uses its own seed list. Seeds may be overridden
# for both models with positional arguments:
#   bash run_multi_model_multi_seed.sh 123 126 255
# or through an environment variable:
#   SEEDS="123,126,255" bash run_multi_model_multi_seed.sh
RESNET152_DEFAULT_SEEDS=(0 123 126 234 555)
VGG16_DEFAULT_SEEDS=(0 1 100 123 126 1000 6666 9999)
SHARED_SEED_VALUES=()
if (( $# > 0 )); then
  SHARED_SEED_VALUES=("$@")
elif [[ -n "${SEEDS:-}" ]]; then
  SEEDS_NORMALIZED="${SEEDS}"
  SEEDS_NORMALIZED="${SEEDS_NORMALIZED//,/ }"
  read -r -a SHARED_SEED_VALUES <<< "${SEEDS_NORMALIZED}"
fi

for SEED in "${SHARED_SEED_VALUES[@]}"; do
  if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid integer seed: ${SEED}" >&2
    exit 2
  fi
done

MODELS=(resnet152 vgg16)

cd "${WMJ_TEST_DIR}"

echo "========== Variant-only LoRA-HPSR: models x seeds =========="
echo "Python      : ${PYTHON_BIN}"
echo "CUDA device : ${CUDA_VISIBLE_DEVICES}"
echo "Models      : ${MODELS[*]}"
echo "ResNet152 default seeds: ${RESNET152_DEFAULT_SEEDS[*]}"
echo "VGG16 default seeds    : ${VGG16_DEFAULT_SEEDS[*]}"
if (( ${#SHARED_SEED_VALUES[@]} > 0 )); then
  echo "Shared seed override   : ${SHARED_SEED_VALUES[*]}"
fi
echo "RNG policy  : LoRA uses each experiment seed; HPSR loader resets legacy RNG streams to 126"
echo "K / R       : ${LORA_INNER_STEPS_VALUE} / ${REFRESH_INTERVAL_VALUE}"

for MODEL in "${MODELS[@]}"; do
  case "${MODEL}" in
    resnet152)
      MODULE="lora_variants.dynamic_single_block.multi_bottleneck.variant_only.main_variant_only"
      P_RATE=0.65
      TEMPER=3
      NEIGHBOR_STEP=0.005
      ALPHA=1
      SHARPNESS=4
      MODEL_DEFAULT_SEEDS=("${RESNET152_DEFAULT_SEEDS[@]}")
      ;;
    vgg16)
      MODULE="lora_variants.dynamic_single_block.multi_bottleneck.variant_only.vgg16.main_variant_only"
      P_RATE=1.0
      TEMPER=5
      NEIGHBOR_STEP=0.01
      ALPHA=0.5
      SHARPNESS=4
      MODEL_DEFAULT_SEEDS=("${VGG16_DEFAULT_SEEDS[@]}")
      ;;
    *)
      echo "ERROR: unsupported surrogate model: ${MODEL}" >&2
      exit 2
      ;;
  esac

  if (( ${#SHARED_SEED_VALUES[@]} > 0 )); then
    SEED_VALUES=("${SHARED_SEED_VALUES[@]}")
  else
    SEED_VALUES=("${MODEL_DEFAULT_SEEDS[@]}")
  fi
  echo "Seeds for ${MODEL}: ${SEED_VALUES[*]}"

  SYNTHETIC_PATH="${SYNTHETIC_ROOT}/${MODEL}"
  if [[ ! -d "${SYNTHETIC_PATH}" ]]; then
    echo "ERROR: synthetic data directory not found: ${SYNTHETIC_PATH}" >&2
    exit 2
  fi

  for SEED in "${SEED_VALUES[@]}"; do
    TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
    RUN_LOG="${LOG_PATH}/variant_only_${MODEL}_seed${SEED}_K${LORA_INNER_STEPS_VALUE}_R${REFRESH_INTERVAL_VALUE}_${TIMESTAMP}.log"

    echo "------------------------------------------------------------"
    echo "Model       : ${MODEL}"
    echo "Seed        : ${SEED}"
    echo "Synthetic   : ${SYNTHETIC_PATH}"
    echo "p_rate      : ${P_RATE}"
    echo "temper      : ${TEMPER}"
    echo "neighbor    : ${NEIGHBOR_STEP}"
    echo "alpha       : ${ALPHA}"
    echo "sharpness   : ${SHARPNESS}"
    echo "Log         : ${RUN_LOG}"

    "${PYTHON_BIN}" -m "${MODULE}" \
      --surrogate_model "${MODEL}" \
      --data_path "${DATA_PATH}" \
      --synthetic_data_root "${SYNTHETIC_PATH}" \
      --output_dir "${OUTPUT_PATH}" \
      --prior hybrid \
      --neighbor_step "${NEIGHBOR_STEP}" \
      --alpha "${ALPHA}" \
      --sharpness "${SHARPNESS}" \
      --p_active \
      --p_rate "${P_RATE}" \
      --temper "${TEMPER}" \
      --seed "${SEED}" \
      --re_weight \
      --input_transform \
      --max_iter "${MAX_ITERATIONS}" \
      --checkpoint_interval "${CHECKPOINT_INTERVAL_VALUE}" \
      --lora_rank 4 \
      --lora_alpha 8 \
      --lora_refresh_interval "${REFRESH_INTERVAL_VALUE}" \
      --lora_inner_steps "${LORA_INNER_STEPS_VALUE}" \
      --lora_batch_size 32 \
      --lora_lr 5e-4 \
      --lora_weight_decay 0 \
      --lora_clean_weight 0.5 \
      --lora_adversarial_weight 0.5 \
      --probe_batch_size "${PROBE_BATCH_SIZE_VALUE}" \
      --probe_interval "${PROBE_INTERVAL_VALUE}" \
      2>&1 | tee "${RUN_LOG}"

    echo "Finished model=${MODEL}, seed=${SEED}. Log: ${RUN_LOG}"
  done
done

echo "========== All model/seed runs finished =========="
