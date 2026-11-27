#!/bin/bash
set -e

PYTHON=python
SCRIPT=main_HPSR_L2.py
DATA_PATH="/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"

#MODELS=(alexnet vgg16 vgg19 resnet152 googlenet)
PRIOR="hybrid"
MODELS=( vgg16 vgg19 resnet152)
#P_RATE=(1.0 1.0 0.9 0.65 0.55)
#TEMPER=(1 5 5 3 5)
#NEIGHBOR_STEP=(0.01 0.01 0.01 0.005 0.01)
#ALPHA=(1 0.5 1 1 0.5)
#SHARPNESS=(0.1 0.5 0.5 0.5 0.1)
P_RATE=(1.0 0.9 0.65)
TEMPER=( 5 5 3 )
NEIGHBOR_STEP=( 0.01 0.01 0.005 )
ALPHA=( 0.5 1 1 )
SHARPNESS=(1 1 1)

echo "========== Multi-model Training =========="

for i in "${!MODELS[@]}"; do
    MODEL=${MODELS[$i]}
    P=${P_RATE[$i]}
    T=${TEMPER[$i]}
    STEP=${NEIGHBOR_STEP[$i]}
    A=${ALPHA[$i]}
    S=${SHARPNESS[$i]}

    echo "======================================"
    echo "Model     : $MODEL"
    echo "P_rate    : $P"
    echo "Temper    : $T"
    echo "Neighbor  : $STEP"
    echo "Alpha     : $A"
    echo "Sharpness : $S"
    echo "======================================"

    $PYTHON $SCRIPT \
      --surrogate_model $MODEL \
      --data_path $DATA_PATH \
      --prior $PRIOR \
      --neighbor_step $STEP \
      --alpha $A \
      --sharpness $S \
      --p_active \
      --p_rate $P \
      --temper $T \
      --re_weight \
      --input_transform

done

echo "========== All runs finished =========="