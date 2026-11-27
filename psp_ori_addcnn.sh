#!/bin/bash
# ==========================================
# Additional CNN experiments for PSP-UAP
# ==========================================

DATA_PATH=/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val
PYTHON=python
MAIN=main.py

echo "===== ResNet50 (Jigsaw) ====="
$PYTHON $MAIN \
  --surrogate_model resnet50 \
  --data_path $DATA_PATH \
  --p_rate 0.7 \
  --p_active \
  --prior jigsaw \
  --re_weight \
  --temper 3 \
  --input_transform \
  --additional_cnn

echo "===== DenseNet121 (Jigsaw) ====="
$PYTHON $MAIN \
  --surrogate_model densenet121 \
  --data_path $DATA_PATH \
  --p_rate 0.35 \
  --p_active \
  --prior jigsaw \
  --re_weight \
  --temper 10 \
  --input_transform \
  --additional_cnn

echo "===== MobileNetV3-Large (Gauss) ====="
$PYTHON $MAIN \
  --surrogate_model mobilenet_v3_large \
  --data_path $DATA_PATH \
  --p_rate 0.9 \
  --p_active \
  --prior gauss \
  --re_weight \
  --temper 2 \
  --input_transform \
  --additional_cnn

echo "===== Inception-V3 (Jigsaw) ====="
$PYTHON $MAIN \
  --surrogate_model inception_v3 \
  --data_path $DATA_PATH \
  --p_rate 0.2 \
  --p_active \
  --prior jigsaw \
  --re_weight \
  --temper 3 \
  --input_transform \
  --additional_cnn \
  --delta_size 299

echo "===== EfficientNet-B2 (Jigsaw) ====="
$PYTHON $MAIN \
  --surrogate_model efficientnet_b2 \
  --data_path $DATA_PATH \
  --p_rate 0.9 \
  --p_active \
  --prior jigsaw \
  --re_weight \
  --temper 3 \
  --input_transform \
  --additional_cnn \
  --delta_size 260

echo "===== RegNetY-8GF (Jigsaw) ====="
$PYTHON $MAIN \
  --surrogate_model regnet_y_8gf \
  --data_path $DATA_PATH \
  --p_rate 1.0 \
  --p_active \
  --prior jigsaw \
  --re_weight \
  --temper 3 \
  --input_transform \
  --additional_cnn

echo "===== All experiments finished ====="
