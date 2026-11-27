#!/bin/bash

STAGES=("Fifth" "Fourth" "Third" "Second")
#STAGES=("Second" "Fourth")
#STAGES=("Fifth")
for STAGE in "${STAGES[@]}"
do
    echo "=============================="
    echo "Running stage: $STAGE"
    echo "=============================="

    python main_HPSR.py \
        --surrogate_model googlenet \
        --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val \
        --p_rate 0.55 \
        --p_active \
        --prior hybrid \
        --re_weight \
        --temper 5 \
        --input_transform \
        --stage $STAGE
done
