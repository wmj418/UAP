#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WMJ_TEST_DIR="$(cd "${SCRIPT_DIR}/../../../../../" && pwd)"

PYTHON_BIN="${HPSR_PYTHON_BIN:-/home/ubuntu/anaconda3/envs/wmj/bin/python}"
DATA_PATH="${HPSR_DATA_PATH:-/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val}"
SYNTHETIC_ROOT="${HPSR_SYNTHETIC_ROOT:-/mnt/experiment_data/tanzhi/PSP_UAP/wmj/artifitial_imgs1/focus_logit(max)}"
OUTPUT_ROOT="${HPSR_OUTPUT_ROOT:-${SCRIPT_DIR}/results}"

LORA_INNER_STEPS_VALUE="${LORA_INNER_STEPS:-5}"
REFRESH_INTERVAL_VALUE="${LORA_REFRESH_INTERVAL:-5}"
MAX_ITERATIONS="${MAX_ITER:-10000}"
CHECKPOINT_INTERVAL_VALUE="${CHECKPOINT_INTERVAL:-1}"

DEFAULT_MODELS=(resnet152 alexnet vgg16 vgg19 googlenet)

# Model-specific HPSR seeds requested for this experiment.
declare -A MODEL_SEEDS=(
  [alexnet]="1 123 126 999 6666"
  [googlenet]="0 100 123 126 234 555 2026 5000 6666 9999"
  [resnet152]="0 123 126 234 555"
  [vgg16]="0 1 100 123 126 1000 6666 9999"
  [vgg19]="0 1 100 123 126 1000 6666 9999"
)

# Selection priority:
#   1. Positional model names, for example: ./run_all_models_K5_R5.sh vgg16 googlenet
#   2. HPSR_MODELS, for example: HPSR_MODELS="alexnet vgg19" ./run_all_models_K5_R5.sh
#   3. The five-model default order above.
if (( $# > 0 )); then
  SELECTED_MODELS=("$@")
elif [[ -n "${HPSR_MODELS:-}" ]]; then
  read -r -a SELECTED_MODELS <<< "${HPSR_MODELS}"
else
  SELECTED_MODELS=("${DEFAULT_MODELS[@]}")
fi

if (( ${#SELECTED_MODELS[@]} == 0 )); then
  echo "No surrogate models were selected." >&2
  exit 2
fi

# Normalize names and reject unsupported models before starting any long run.
for index in "${!SELECTED_MODELS[@]}"; do
  model_name="${SELECTED_MODELS[index],,}"
  case "${model_name}" in
    resnet152|alexnet|vgg16|vgg19|googlenet)
      SELECTED_MODELS[index]="${model_name}"
      ;;
    *)
      echo "Unsupported surrogate model: ${SELECTED_MODELS[index]}" >&2
      echo "Supported models: ${DEFAULT_MODELS[*]}" >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found or not executable: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -d "${DATA_PATH}" ]]; then
  echo "ImageNet validation directory not found: ${DATA_PATH}" >&2
  exit 2
fi

for model_name in "${SELECTED_MODELS[@]}"; do
  synthetic_path="${SYNTHETIC_ROOT}/${model_name}"
  if [[ ! -d "${synthetic_path}" ]]; then
    echo "Synthetic data directory not found: ${synthetic_path}" >&2
    exit 2
  fi
done

mkdir -p "${OUTPUT_ROOT}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-hpsr-aligned-lora}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg-hpsr-aligned-lora}"
export TORCH_HOME="${TORCH_HOME:-/home/ubuntu/.cache/torch}"
export CUDA_VISIBLE_DEVICES="${HPSR_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

cd "${WMJ_TEST_DIR}"

echo "========== HPSR-aligned multi-model, multi-seed training =========="
echo "Models: ${SELECTED_MODELS[*]}"
echo "K=${LORA_INNER_STEPS_VALUE}, R=${REFRESH_INTERVAL_VALUE}, max_iter=${MAX_ITERATIONS}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

for model_name in "${SELECTED_MODELS[@]}"; do
  # HPSR hyperparameters follow PSP_HPSR_ALL.sh's five-model arrays.
  case "${model_name}" in
    resnet152)
      p_rate="0.65"
      temper="3"
      neighbor_step="0.005"
      alpha="1"
      sharpness="4"
      ;;
    alexnet)
      p_rate="1.0"
      temper="1"
      neighbor_step="0.01"
      alpha="1"
      sharpness="0.5"
      ;;
    vgg16)
      p_rate="1.0"
      temper="5"
      neighbor_step="0.01"
      alpha="0.5"
      sharpness="4"
      ;;
    vgg19)
      p_rate="0.9"
      temper="5"
      neighbor_step="0.01"
      alpha="1"
      sharpness="4"
      ;;
    googlenet)
      p_rate="0.55"
      temper="5"
      neighbor_step="0.01"
      alpha="0.5"
      sharpness="0.5"
      ;;
  esac

  synthetic_path="${SYNTHETIC_ROOT}/${model_name}"
  read -r -a seeds_for_model <<< "${MODEL_SEEDS[${model_name}]}"

  # Optional debugging/ablation override: use the same explicit seed list for
  # every selected model without changing the declared experiment defaults.
  if [[ -n "${HPSR_SEEDS_OVERRIDE:-}" ]]; then
    read -r -a seeds_for_model <<< "${HPSR_SEEDS_OVERRIDE}"
  fi

  echo "------------------------------------------------------------"
  echo "Surrogate=${model_name}"
  echo "Seeds: ${seeds_for_model[*]}"
  echo "p_rate=${p_rate}, temper=${temper}, neighbor_step=${neighbor_step}, alpha=${alpha}, sharpness=${sharpness}"

  for seed in "${seeds_for_model[@]}"; do
    if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
      echo "Invalid non-negative integer seed for ${model_name}: ${seed}" >&2
      exit 2
    fi

    run_timestamp="$(date +%Y%m%d_%H%M%S)"
    run_dir="${OUTPUT_ROOT}/model=${model_name}_time=${run_timestamp}"
    run_log="${run_dir}/training.log"

    if [[ -e "${run_dir}" ]]; then
      echo "Refusing to reuse existing run directory: ${run_dir}" >&2
      exit 2
    fi
    mkdir -p "${run_dir}"

    echo "------------------------------------------------------------"
    echo "Running surrogate=${model_name}, seed=${seed}"
    echo "Run directory: ${run_dir}"
    echo "Log: ${run_log}"

    "${PYTHON_BIN}" -m lora_variants.dynamic_single_block.multi_bottleneck.variant_only.hpsr_aligned.main_HPSR \
      --surrogate_model "${model_name}" \
      --data_path "${DATA_PATH}" \
      --synthetic_data_root "${synthetic_path}" \
      --output_dir "${run_dir}" \
      --run_timestamp "${run_timestamp}" \
      --prior hybrid \
      --neighbor_step "${neighbor_step}" \
      --alpha "${alpha}" \
      --sharpness "${sharpness}" \
      --p_active \
      --p_rate "${p_rate}" \
      --temper "${temper}" \
      --seed "${seed}" \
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
      --probe_batch_size 64 \
      --probe_interval 10 \
      2>&1 | tee "${run_log}"

    echo "Finished surrogate=${model_name}, seed=${seed}"
    echo "Run directory: ${run_dir}"
  done
done

echo "========== All selected HPSR-aligned runs finished =========="
