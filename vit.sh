#!/bin/bash

set -euo pipefail

# =========================
# 参数配置
# =========================
temper_list=(3)
sharpness_list=(1)
neighbor_list=(0.001 0.01 0.1)
#alpha_list=(0.1)
 alpha_list=(1)
p_rate_list=(1.0 0.8 0.6)

#surrogate_model="convit_base"
 surrogate_model="vit_base_patch16_224"
data_path="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
prior="hybrid"

# =========================
# 开始
# =========================
echo "===== GRID SEARCH START ====="
echo "Start time: $(date)"

# =========================
# Grid Search
# =========================
for temper in "${temper_list[@]}"; do
  for sharpness in "${sharpness_list[@]}"; do
    for neighbor_step in "${neighbor_list[@]}"; do
      for alpha in "${alpha_list[@]}"; do
        for p_rate in "${p_rate_list[@]}"; do

          echo "----------------------------------------"
          echo "Running: temper=${temper}, sharpness=${sharpness}, neighbor_step=${neighbor_step}, alpha=${alpha}, p_rate=${p_rate}"

          start_time=$(date +%s)

          # =========================
          # 执行任务
          # =========================
          if ! python main_HPSR_vit.py \
            --surrogate_model "$surrogate_model" \
            --data_path "$data_path" \
            --p_rate "$p_rate" \
            --p_active \
            --prior "$prior" \
            --re_weight \
            --temper "$temper" \
            --sharpness "$sharpness" \
            --input_transform \
            --neighbor_step "$neighbor_step" \
            --alpha "$alpha"; then

            echo "[FAILED] temper=${temper}, sharpness=${sharpness}, neighbor=${neighbor_step}, alpha=${alpha}, p_rate=${p_rate}"
            continue
          fi

          end_time=$(date +%s)
          elapsed=$((end_time - start_time))

          echo "[DONE] temper=${temper}, sharpness=${sharpness}, neighbor=${neighbor_step}, alpha=${alpha}, p_rate=${p_rate}, time=${elapsed}s"

        done
      done
    done
  done
done

# =========================
# 结束
# =========================
echo "===== GRID SEARCH DONE ====="
echo "End time: $(date)"