#!/bin/bash
set -e

DATA_PATH=/home/ubuntu/tanzhi/data/Imagenet/val
PYTHON=python
MAIN=main_HPSR.py

models=("alexnet" "vgg16" "vgg19" "resnet152" "googlenet")
p_rates=(1.0 1.0 1.0 0.65 0.55)
tempers=(1 5 5 3 5)
neighbor_step=(0.01 0.01 0.01 0.005 0.01)
alphas_hpsr=(1.0 0.5 0.5 1.0 0.5)
sharpness=(0.5 4 4 4 0.5)
seeds=(126 123 6666 )

for SEED in "${seeds[@]}"; do
  echo ""
  echo "============================== SEED=$SEED =============================="

  # ======== HP Baseline: alpha=0 (no SR) ========
  echo "========== HP Baseline (alpha=0) — seed=$SEED =========="
  for i in "${!models[@]}"; do
    echo "--- ${models[$i]}  alpha=0  seed=$SEED ---"
    $PYTHON $MAIN \
      --surrogate_model ${models[$i]} \
      --data_path $DATA_PATH \
      --p_rate ${p_rates[$i]} --p_active \
      --prior hybrid --re_weight \
      --temper ${tempers[$i]} \
      --neighbor_step ${neighbor_step[$i]} \
      --alpha 0.0 \
      --sharpness ${sharpness[$i]} \
      --seed $SEED \
      --input_transform --train_only
  done

  # ======== HPSR: alpha>0 (with SR) ========
  echo ""
  echo "========== HPSR (alpha>0) — seed=$SEED =========="
  for i in "${!models[@]}"; do
    echo "--- ${models[$i]}  alpha=${alphas_hpsr[$i]}  seed=$SEED ---"
    $PYTHON $MAIN \
      --surrogate_model ${models[$i]} \
      --data_path $DATA_PATH \
      --p_rate ${p_rates[$i]} --p_active \
      --prior hybrid --re_weight \
      --temper ${tempers[$i]} \
      --neighbor_step ${neighbor_step[$i]} \
      --alpha ${alphas_hpsr[$i]} \
      --sharpness ${sharpness[$i]} \
      --seed $SEED \
      --input_transform --train_only
  done
done

echo ""
echo "===== All seeds done ====="
