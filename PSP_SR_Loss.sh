#!/bin/bash
set -e

DATA_PATH=/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val
PYTHON=python
MAIN=main_SR_Loss.py

neighbor_step=(0.01 0.01 0.01 0.005 0.01)
ALPHAS=(1 0.5 0.5 1.0 0.5)

models=("alexnet" "vgg16" "vgg19" "resnet152" "googlenet")
priors=("gauss" "gauss" "gauss" "jigsaw" "jigsaw")
p_rates=(1.0 1.0 1.0 0.65 0.55)
tempers=(1 5 5 3 5)

echo "=============================="
echo " Running experiments"
echo "=============================="

for i in "${!models[@]}"; do
  echo "===== ${models[$i]} | $(date) ====="

  $PYTHON $MAIN \
    --surrogate_model ${models[$i]} \
    --data_path $DATA_PATH \
    --p_rate ${p_rates[$i]} \
    --p_active \
    --prior ${priors[$i]} \
    --re_weight \
    --temper ${tempers[$i]} \
    --neighbor_step ${neighbor_step[$i]} \
    --alpha ${ALPHAS[$i]} \
    --input_transform

done

echo "===== All experiments finished | $(date) ====="