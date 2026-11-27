#!/bin/bash
set -e

DATA_PATH=/home/ubuntu/tanzhi/data/Imagenet/val
PYTHON=python
MAIN=main_SR_Loss.py

models=("alexnet" "vgg16" "vgg19" "resnet152" "googlenet")
priors=("gauss" "gauss" "gauss" "jigsaw" "jigsaw")
p_rates=(1.0 1.0 1.0 0.65 0.55)
tempers=(1 5 5 3 5)
neighbor_step=(0.01 0.01 0.01 0.005 0.01)

# ======== Baseline: α=0 (no SR loss) ========
echo "========== Baseline (α=0) =========="
for i in "${!models[@]}"; do
  echo "--- ${models[$i]} α=0 ---"
  $PYTHON $MAIN \
    --surrogate_model ${models[$i]} \
    --data_path $DATA_PATH \
    --p_rate ${p_rates[$i]} --p_active \
    --prior ${priors[$i]} --re_weight \
    --temper ${tempers[$i]} \
    --neighbor_step ${neighbor_step[$i]} \
    --alpha 0.0 --input_transform
done

# ======== HPSR: α>0 ========
ALPHAS_HPSR=(1.0 0.5 0.5 1.0 0.5)

echo ""
echo "========== HPSR (α>0) =========="
for i in "${!models[@]}"; do
  echo "--- ${models[$i]} α=${ALPHAS_HPSR[$i]} ---"
  $PYTHON $MAIN \
    --surrogate_model ${models[$i]} \
    --data_path $DATA_PATH \
    --p_rate ${p_rates[$i]} --p_active \
    --prior ${priors[$i]} --re_weight \
    --temper ${tempers[$i]} \
    --neighbor_step ${neighbor_step[$i]} \
    --alpha ${ALPHAS_HPSR[$i]} --input_transform
done

echo "===== Done ====="
