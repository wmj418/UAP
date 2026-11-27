#!/bin/bash
set -e

# ==========================================
# Additional CNN experiments for PSP-UAP
# ==========================================

DATA_PATH=/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val
PYTHON=python
MAIN=main_SR_Easy.py
ALPHAS=(1 0.5 0.5 1.0 0.5)

  echo "=============================="
  echo " Running experiments"
  echo "=============================="
  $PYTHON $MAIN \
    --surrogate_model alexnet \
    --data_path $DATA_PATH \
    --p_rate 1.0 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 1 \
    --alpha ${ALPHAS[0]} \
    --input_transform \

  echo "===== VGG16 (Gauss)| $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model vgg16 \
    --data_path $DATA_PATH \
    --p_rate 1.0 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 5 \
    --alpha ${ALPHAS[1]} \
    --input_transform \

  echo "===== VGG19 (Gauss)| $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model vgg19 \
    --data_path $DATA_PATH \
    --p_rate 1.0 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 5 \
    --alpha ${ALPHAS[2]} \
    --input_transform \

  echo "===== ResNet152 (Gauss)| $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model resnet152 \
    --data_path $DATA_PATH \
    --p_rate 0.65 \
    --p_active \
    --prior jigsaw \
    --re_weight \
    --temper 3 \
    --alpha ${ALPHAS[3]} \
    --input_transform \

  echo "===== GoogleNet (Gauss)| $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model googlenet \
    --data_path $DATA_PATH \
    --p_rate 0.55 \
    --p_active \
    --prior jigsaw \
    --re_weight \
    --temper 5 \
    --alpha ${ALPHAS[4]} \
    --input_transform
done

echo "===== All experiments finished | $(date) ====="
