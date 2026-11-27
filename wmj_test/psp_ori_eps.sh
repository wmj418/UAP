#!/bin/bash
set -e

# ==========================================
# Additional CNN experiments for PSP-UAP
# ==========================================

DATA_PATH=/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val
PYTHON=python
MAIN=main.py

EPS_LIST=( $(awk 'BEGIN {print 8/255}') $(awk 'BEGIN {print 16/255}') )

for EPS in "${EPS_LIST[@]}"; do
  echo "=============================="
  echo " Running experiments with epsilon = $EPS"
  echo "=============================="

  echo "===== AlexNet (Gauss) | eps=$EPS | $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model alexnet \
    --data_path $DATA_PATH \
    --p_rate 1.0 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 1 \
    --input_transform \
    --epsilon $EPS

  echo "===== VGG16 (Gauss) | eps=$EPS | $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model vgg16 \
    --data_path $DATA_PATH \
    --p_rate 1.0 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 5 \
    --input_transform \
    --epsilon $EPS

  echo "===== VGG19 (Gauss) | eps=$EPS | $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model vgg19 \
    --data_path $DATA_PATH \
    --p_rate 1.0 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 5 \
    --input_transform \
    --epsilon $EPS

  echo "===== ResNet152 (Gauss) | eps=$EPS | $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model resnet152 \
    --data_path $DATA_PATH \
    --p_rate 0.65 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 3 \
    --input_transform \
    --epsilon $EPS

  echo "===== GoogleNet (Gauss) | eps=$EPS | $(date) ====="
  $PYTHON $MAIN \
    --surrogate_model googlenet \
    --data_path $DATA_PATH \
    --p_rate 0.55 \
    --p_active \
    --prior gauss \
    --re_weight \
    --temper 5 \
    --input_transform \
    --epsilon $EPS
done

echo "===== All experiments finished | $(date) ====="
