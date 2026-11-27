## **#GD-UAP**
### **#GD-UAP-ORI**
#### AlexNet
##### Gauss
train:
python train_gd_pre.py --surrogate_model alexnet --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/AlexNet/Result/Second/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/AlexNet/Result/Third/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/AlexNet/Result/Fourth/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/AlexNet/Result/Fifth/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
##### Jigsaw
train:
python train_gd_pre.py --surrogate_model alexnet --val_dataset_name imagenet  --prior jigsaw
##### Perlin
train:
python train_gd_pre.py --surrogate_model alexnet --val_dataset_name imagenet  --prior perlin

#### Vgg16
##### Gauss
train:
python train_gd_pre.py --surrogate_model vgg16 --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
##### Jigsaw
train:
python train_gd_pre.py --surrogate_model vgg16 --val_dataset_name imagenet  --prior jigsaw
##### Perlin
train:
python train_gd_pre.py --surrogate_model vgg16 --val_dataset_name imagenet  --prior perlin

#### Vgg19
##### Gauss
train:
python train_gd_pre.py --surrogate_model vgg19 --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
##### Jigsaw
train:
python train_gd_pre.py --surrogate_model vgg19 --val_dataset_name imagenet  --prior jigsaw
##### Perlin
train:
python train_gd_pre.py --surrogate_model vgg19 --val_dataset_name imagenet  --prior perlin

#### ResNet152
##### Gauss
train:
python train_gd_pre.py --surrogate_model  resnet152 --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model  resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
##### Jigsaw
train:
python train_gd_pre.py --surrogate_model  resnet152 --val_dataset_name imagenet  --prior jigsaw
##### Perlin
train:
python train_gd_pre.py --surrogate_model resnet152 --val_dataset_name imagenet  --prior perlin

#### Googlenet
##### Gauss
train:
python train_gd_pre.py --surrogate_model googlenet --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy
##### Jigsaw
train:
python train_gd_pre.py --surrogate_model googlenet --val_dataset_name imagenet  --prior jigsaw
##### Perlin
train:
python train_gd_pre.py --surrogate_model googlenet --val_dataset_name imagenet  --prior perlin

##### Additional_CNN
##!/bin/bash
#
#PYTHON=python
#SCRIPT=train_gd_pre.py
#DATASET=imagenet
#
## =========================
## surrogate models
## =========================
#MODELS=(
#  resnet50
#  densenet121
#  mobilenet_v3_large
#  inception_v3
#  convnext_large
#  efficientnet_b2
#  regnet_y_8gf
#)
#
## =========================
## priors
## =========================
#PRIORS=(
#  gauss
#)
#
## =========================
## start training
## =========================
#for PRIOR in "${PRIORS[@]}"; do
#  for MODEL in "${MODELS[@]}"; do
#
#    echo "======================================"
#    echo "Training surrogate: ${MODEL}"
#    echo "Prior: ${PRIOR}"
#    echo "Dataset: ${DATASET}"
#    echo "======================================"
#
#    $PYTHON $SCRIPT \
#      --surrogate_model ${MODEL} \
#      --val_dataset_name ${DATASET} \
#      --prior ${PRIOR}
#
#  done
#done
#
#echo "All training finished."

### **#GD-UAP-HP**
#### AlexNet
##### Hybrid
train:
sharpness= 0.1
python train_gd.py --surrogate_model alexnet --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/GD_UAP_HP_alexnet_dataset=imagenet_seed=123_prior=hybrid.npy
#### Vgg16
##### Hybrid
train:
sharpness= 4
python train_gd.py --surrogate_model vgg16 --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/GD_UAP_HP_vgg16_dataset=imagenet_seed=123_prior=hybrid.npy
#### Vgg19
##### Hybrid
train:
sharpness= 1
python train_gd.py --surrogate_model vgg19 --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/GD_UAP_HP_vgg19_dataset=imagenet_seed=123_prior=hybrid.npy
#### ResNet152
##### Hybrid
train:
sharpness= 0.5
python train_gd.py --surrogate_model  resnet152 --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model  resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/GD_UAP_HP_resnet152_dataset=imagenet_seed=123_prior=hybrid.npy
#### Googlenet
##### Hybrid
train:
sharpness= 1
python train_gd.py --surrogate_model googlenet --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/GD_UAP_HP_googlenet_dataset=imagenet_seed=123_prior=hybrid.npy

### **#GD-UAP-HMP**
#### AlexNet
##### Hybrid
train:
sharpness= 0.1
python train_gd_HMP.py --surrogate_model alexnet --val_dataset_name imagenet  --prior hybrid
test:
python main_HPSR.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/Prior_List/GD_UAP_HP_alexnet_dataset=imagenet_seed=123_prior=hybrid.npy
#### Vgg16
##### Hybrid
train:
sharpness=4
python train_gd_HMP.py \
  --surrogate_model vgg16 \
  --val_dataset_name imagenet \
  --prior hybrid
test:
python main_HPSR.py \
  --surrogate_model vgg16 \
  --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val \
  --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/Prior_List/GD_UAP_HP_vgg16_dataset=imagenet_seed=123_prior=hybrid.npy
#### Vgg19
##### Hybrid
train:
sharpness=1
python train_gd_HMP.py \
  --surrogate_model vgg19 \
  --val_dataset_name imagenet \
  --prior hybrid

test:
python main_HPSR.py \
  --surrogate_model vgg19 \
  --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val \
  --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/Prior_List/GD_UAP_HP_vgg19_dataset=imagenet_seed=123_prior=hybrid.npy
#### ResNet152
##### Hybrid
train:
sharpness=0.5
python train_gd_HMP.py \
  --surrogate_model resnet152 \
  --val_dataset_name imagenet \
  --prior hybrid

test:
python main_HPSR.py \
  --surrogate_model resnet152 \
  --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val \
  --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/Prior_List/GD_UAP_HP_resnet152_dataset=imagenet_seed=123_prior=hybrid.npy
#### Googlenet
##### Hybrid
train:
sharpness=1
python train_gd_HMP.py \
  --surrogate_model googlenet \
  --val_dataset_name imagenet \
  --prior hybrid

test:
python main_HPSR.py \
  --surrogate_model googlenet \
  --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val \
  --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HP/Final_UAP/Prior_List/GD_UAP_HP_googlenet_dataset=imagenet_seed=123_prior=hybrid.npy

### **#GD-UAP-SR**
#### AlexNet
##### Gauss
eps=0.005 alpha=1
train:
python train_gd_sr.py --surrogate_model alexnet --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_SR/Final_UAP/GD_UAP_SR_alexnet_dataset=imagenet_seed=123_prior=gauss.npy

#### Vgg16
##### Gauss
eps=0.001 alpha=1
train:
python train_gd_sr.py --surrogate_model vgg16 --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_SR/Final_UAP/GD_UAP_SR_vgg16_dataset=imagenet_seed=123_prior=gauss.npy

#### Vgg19
##### Gauss
eps=0.005 alpha=1/2
train:
python train_gd_sr.py --surrogate_model vgg19 --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_SR/Final_UAP/GD_UAP_SR_vgg19_dataset=imagenet_seed=123_prior=gauss.npy

#### ResNet152
##### Gauss
eps=0.01 alpha=1
train:
python train_gd_sr.py --surrogate_model  resnet152 --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_SR/Final_UAP/GD_UAP_SR_resnet152_dataset=imagenet_seed=123_prior=gauss.npy

#### Googlenet
##### Gauss
eps=0.005 alpha=1/2
train:
python train_gd_sr.py --surrogate_model googlenet --val_dataset_name imagenet  --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_SR/Final_UAP/GD_UAP_SR_googlenet_dataset=imagenet_seed=123_prior=gauss.npy

### **#GD-UAP-HPSR**
#### AlexNet
##### Hybrid
train:
sharpness= 0.1 eps=0.005 alpha=1
python train_gdnear.py --surrogate_model alexnet --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/GD_UAP_HPSR_alexnet_dataset=imagenet_seed=123_prior=hybrid.npy
#### Vgg16
##### Hybrid
train:
sharpness = 4 eps=0.001 alpha=1
python train_gdnear.py --surrogate_model vgg16 --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/GD_UAP_HPSR_vgg16_dataset=imagenet_seed=123_prior=hybrid.npy
#### Vgg19
##### Hybrid
train:
sharpness= 1 eps=0.05 alpha=1/2
python train_gdnear.py --surrogate_model vgg19 --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/GD_UAP_HPSR_vgg19_dataset=imagenet_seed=123_prior=hybrid.npy
#### ResNet152
##### Hybrid
train:
sharpness= 0.5 eps=0.01 alpha=1
python train_gdnear.py --surrogate_model  resnet152 --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model  resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/GD_UAP_HPSR_resnet152_dataset=imagenet_seed=123_prior=hybrid.npy
#### Googlenet
##### Hybrid
train:
sharpness= 1 eps=0.001 alpha=1
python train_gdnear.py --surrogate_model googlenet --val_dataset_name imagenet  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/GD_UAP_HPSR_googlenet_dataset=imagenet_seed=123_prior=hybrid.npy
##### Additional_CNN
###### ResNet50
train:
sharpness= 0.5 eps=0.01 alpha=1
python train_gdnear.py --surrogate_model resnet50 --val_dataset_name imagenet  --prior hybrid
test:
python main_HPSR.py --surrogate_model resnet50 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/addcnn/GD_UAP_HPSR_resnet50_dataset=imagenet_seed=123_prior=hybrid.npy --additional_cnn
###### DenseNet121
train:
sharpness= 0.1 eps=0.01 alpha=1
python train_gdnear.py --surrogate_model densenet121 --val_dataset_name imagenet  --prior hybrid
test:
python main_HPSR.py --surrogate_model densenet121 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/addcnn/GD_UAP_HPSR_densenet121_dataset=imagenet_seed=123_prior=hybrid.npy --additional_cnn
###### MobileNet-v3-L
train:
sharpness= 1 eps=0.01 alpha=1
python train_gdnear.py --surrogate_model mobilenet_v3_large --val_dataset_name imagenet  --prior hybrid
test:
python main_HPSR.py --surrogate_model mobilenet_v3_large --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/addcnn/GD_UAP_HPSR_mobilenet_v3_large_dataset=imagenet_seed=123_prior=hybrid.npy --additional_cnn
###### Inception-v3
train:
sharpness= 1 eps=0.01 alpha=1
python train_gdnear.py --surrogate_model inception_v3 --val_dataset_name imagenet  --prior hybrid
test:
python main_HPSR.py --surrogate_model inception_v3 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/addcnn/GD_UAP_HPSR_inception_v3_dataset=imagenet_seed=123_prior=hybrid.npy --additional_cnn
###### Efficientnet_B2
train:
sharpness= 1 eps=0.01 alpha=1
python train_gdnear.py --surrogate_model efficientnet_b2 --val_dataset_name imagenet  --prior hybrid
test:
python main_HPSR.py --surrogate_model efficientnet_b2 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/addcnn/GD_UAP_HPSR_efficientnet_b2_dataset=imagenet_seed=123_prior=hybrid.npy --additional_cnn
#### regnet_y_8gf
##### Hybrid
train:
sharpness =0.5 eps=0.01 alpha=1
python train_gdnear.py --surrogate_model regnet_y_8gf --val_dataset_name imagenet  --prior hybrid
test:
python main_HPSR.py --surrogate_model regnet_y_8gf --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/addcnn/GD_UAP_HPSR_regnet_y_8gf_dataset=imagenet_seed=123_prior=hybrid.npy --additional_cnn


## **#TRM-UAP**
### **#TRM-UAP-ORI**
#### AlexNet
##### Gauss
train:
python train1.py --surrogate_model alexnet --target_model alexnet --val_dataset_name imagenet --p_active --n_active --p_rate 1.0 --n_rate 0.2 --lam 1.0  --prior gauss --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=gauss.npy
##### Jigasw
train:
python train1.py --surrogate_model alexnet --val_dataset_name imagenet  --p_active --n_active --p_rate 1.0 --n_rate 0.2 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=jigsaw.npy
##### Perlin
train:
    python train1.py --surrogate_model alexnet --val_dataset_name imagenet  --p_active --n_active --p_rate 1.0 --n_rate 0.2 --lam 1.0 --prior perlin --std 10 --gauss_t0 400 --gauss_gamma 10
test:
    python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=perlin.npy
#### Vgg16
##### Gauss
train:
python train1.py --surrogate_model vgg16 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.7 --lam 1.0 --prior gauss --std 10 --gauss_t0 400 --gauss_gamma 2
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=gauss.npy
##### Jigasw
train:
python train1.py --surrogate_model vgg19 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.7 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=jigsaw.npy
##### Perlin
train:
python train1.py --surrogate_model vgg19 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.7 --lam 1.0 --prior perlin --std 10 --gauss_t0 400 --gauss_gamma 2
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=perlin.npy
#### Vgg19
##### Gauss
train:
python train1.py --surrogate_model vgg19 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.8 --lam 0.5 --prior gauss --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=gauss.npy
##### Jigasw
train:
python train1.py --surrogate_model vgg19 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.8 --lam 0.5 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=jigsaw.npy
##### Perlin
train:
python train1.py --surrogate_model vgg19 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.8 --lam 0.5 --prior perlin --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=perlin.
#### ResNet152
##### Gauss
train:
python train1.py --surrogate_model resnet152 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.3 --n_rate 0.2 --lam 1.5 --prior gauss 
test:
python main_SelectData_ByKL.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=gauss.npy
##### Jigasw
train:
python train1.py --surrogate_model resnet152 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.3 --n_rate 0.2 --lam 1.5 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=jigsaw.npy
##### Perlin
train:
python train1.py --surrogate_model resnet152 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.3 --n_rate 0.2 --lam 1.5 --prior perlin
test:
python main_SelectData_ByKL.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=perlin.npy
#### GoogleNet
##### Gauss
train:
python train1.py --surrogate_model googlenet --val_dataset_name imagenet  --p_active --n_active --p_rate 0.65 --n_rate 0.2 --lam 1.0 --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_googlenet_dataset=imagenet_p_rate=0.65_n_rate=0.2_seed=123_lambda=1.0_prior=gauss.npy
##### Jigasw
train:
python train1.py --surrogate_model googlenet --val_dataset_name imagenet  --p_active --n_active --p_rate 0.65 --n_rate 0.2 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_googlenet_dataset=imagenet_p_rate=0.65_n_rate=0.2_seed=123_lambda=1.0_prior=jigsaw.npy
##### Perlin
train:
python train1.py --surrogate_model googlenet --val_dataset_name imagenet  --p_active --n_active --p_rate 0.65 --n_rate 0.2 --lam 1.0 --prior perlin
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_googlenet_dataset=imagenet_p_rate=0.65_n_rate=0.2_seed=123_lambda=1.0_prior=perlin.npy
##### addcnn
###### ResNet50
####### Jigasw
train:
python train1.py --surrogate_model ResNet50 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.7 --n_rate 0.7 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model resnet50 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/addcnn/TRM_UAP_ORI_resnet50_dataset=imagenet_p_rate=0.7_n_rate=0.7_seed=123_lambda=1.0_prior=jigsaw.npy --additional_cnn
###### DenseNet121
####### Jigasw
train:
python train1.py --surrogate_model DenseNet121 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.35 --n_rate 0.35 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model densenet121 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/addcnn/TRM_UAP_ORI_densenet121_dataset=imagenet_p_rate=0.35_n_rate=0.35_seed=123_lambda=1.0_prior=jigsaw.npy --additional_cnn
###### MobileNet-v3-large
###### gauss
train:
python train1.py --surrogate_model MobileNet-v3-large --val_dataset_name imagenet  --p_active --n_active --p_rate 0.9 --n_rate 0.9 --lam 1.0 --prior gauss
test:
python main_SelectData_ByKL.py --surrogate_model mobilenet_v3_large --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/addcnn/TRM_UAP_ORI_mobilenet_v3_large_dataset=imagenet_p_rate=0.9_n_rate=0.9_seed=123_lambda=1.0_prior=gauss.npy --additional_cnn
###### Inception-v3
##### Jigsaw
train:
python train1.py --surrogate_model Inception-v3 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.2 --n_rate 0.2 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model inception_v3 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/addcnn/TRM_UAP_ORI_inception_v3_dataset=imagenet_p_rate=0.2_n_rate=0.2_seed=123_lambda=1.0_prior=jigsaw.npy --additional_cnn
###### EfficientNet-b2
###### Jigsaw
train:
python train1.py --surrogate_model EfficientNet-b2 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.9 --n_rate 0.1 --lam 1.0 --prior jigsaw
test:
python main_HPSR.py --surrogate_model efficientnet_b2 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/addcnn/TRM_UAP_ORI_efficientnet_b2_dataset=imagenet_p_rate=0.9_n_rate=0.3_seed=123_lambda=1.0_prior=jigsaw.npy --additional_cnn
###### RegNet_Y_8gf
###### Jigsaw
train:
    python train1.py --surrogate_model RegNet_Y_8gf --val_dataset_name imagenet  --p_active --n_active --p_rate 1.0 --n_rate 1.0 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model regnet_y_8gf --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/addcnn/TRM_UAP_ORI_regnet_y_8gf_dataset=imagenet_p_rate=0.9_n_rate=0.1_seed=123_lambda=1.0_prior=jigsaw.npy --additional_cnn






### **#TRM-UAP-SR**
#### AlexNet
##### Gauss
eps = 0.0001 alpha = 1/2
train:
python train_trm_sr.py --surrogate_model alexnet --target_model alexnet --val_dataset_name imagenet --p_active --n_active --p_rate 1.0 --n_rate 0.2 --lam 1.0  --prior gauss --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_SR/Final_UAP/TRM_UAP_SR_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=gauss.npy
#### Vgg16
##### Gauss
eps = 0.001 alpha = 1/2
train:
python train_trm_sr.py --surrogate_model vgg16 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.7 --lam 1.0 --prior gauss --std 10 --gauss_t0 400 --gauss_gamma 2
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_SR/Final_UAP/TRM_UAP_SR_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=gauss.npy
#### Vgg19
##### Gauss
eps = 0.001 alpha = 1/2
train:
python train_trm_sr.py --surrogate_model vgg19 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.8 --n_rate 0.8 --lam 0.5 --prior gauss --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_SR/Final_UAP/TRM_UAP_SR_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=gauss.npy
#### ResNet152
##### Jigasw
eps = 0.0001 alpha = 1/4
train:
python train_trm_sr.py --surrogate_model resnet152 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.3 --n_rate 0.2 --lam 1.5 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_SR/Final_UAP/TRM_UAP_SR_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=jigsaw.npy
#### GoogleNet
##### Jigasw
eps = 0.0001 alpha = 1/2
train:
python train_trm_sr.py --surrogate_model googlenet --val_dataset_name imagenet  --p_active --n_active --p_rate 0.65 --n_rate 0.2 --lam 1.0 --prior jigsaw
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_SR/Final_UAP/TRM_UAP_SR_googlenet_dataset=imagenet_p_rate=0.65_n_rate=0.2_seed=123_lambda=1.0_prior=jigsaw.npy

### **#TRM-UAP-HP**
#### AlexNet
##### Hybrid
train:
sharpness = 0.1
python train.py --surrogate_model alexnet --target_model alexnet --val_dataset_name imagenet --p_active --n_active --p_rate 1.0 --n_rate 0.2 --lam 1.0  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/TRM_UAP_HP_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy
#### Vgg16
##### Hybrid
train:
sharpness = 4
python train.py --surrogate_model vgg16 --target_model vgg16 --val_dataset_name imagenet --p_active --n_active --p_rate 0.8 --n_rate 0.7 --lam 1.0  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 2
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/TRM_UAP_HP_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=hybrid.npy 
#### Vgg19
##### Hybrid
train:
sharpness = 1
python train.py --surrogate_model vgg19 --target_model vgg19 --val_dataset_name imagenet --p_active --n_active --p_rate 0.8 --n_rate 0.8 --lam 0.5  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/TRM_UAP_HP_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=hybrid.npy
#### ResNet152
##### Hybrid
train:
sharpness = 3
python train.py --surrogate_model resnet152 --target_model resnet152 --val_dataset_name imagenet --p_active --n_active --p_rate 0.3 --n_rate 0.2 --lam 1.5  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/TRM_UAP_HP_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=hybrid.npy

### **#TRM-UAP-HMP**
#### AlexNet
##### Hybrid
train:
sharpness = 0.01
python train_HMP.py --surrogate_model alexnet --target_model alexnet --val_dataset_name imagenet --p_active --n_active --p_rate 1.0 --n_rate 0.2 --lam 1.0  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_HPSR.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/Priors_List/TRM_UAP_HMP_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy
#### Vgg16
##### Hybrid
train:
sharpness = 4
python train_HMP.py --surrogate_model vgg16 --target_model vgg16 --val_dataset_name imagenet --p_active --n_active --p_rate 0.8 --n_rate 0.7 --lam 1.0  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 2
test:
python main_HPSR.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/Priors_List/TRM_UAP_HMP_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=hybrid.npy 
#### Vgg19
##### Hybrid
train:
sharpness = 2
python train_HMP.py --surrogate_model vgg19 --target_model vgg19 --val_dataset_name imagenet --p_active --n_active --p_rate 0.8 --n_rate 0.8 --lam 0.5  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_HPSR.py  --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/Priors_List/TRM_UAP_HMP_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=hybrid.npy
#### ResNet152
##### Hybrid
train:
sharpness = 3
python train_HMP.py --surrogate_model resnet152 --target_model resnet152 --val_dataset_name imagenet --p_active --n_active --p_rate 0.3 --n_rate 0.2 --lam 1.5  --prior hybrid
test:
python main_HPSR.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/Priors_List/TRM_UAP_HMP_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=hybrid.npy
#### GoogleNet
##### Hybrid
train:
sharpness = 0.5
python train_HMP.py --surrogate_model googlenet --target_model googlenet --val_dataset_name imagenet --p_active --n_active --p_rate 0.65 --n_rate 0.2 --lam 1.0  --prior hybrid
test:
python  main_HPSR.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HP/Final_UAP/Priors_List/TRM_UAP_HMP_googlenet_dataset=imagenet_p_rate=0.65_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy
### **#TRM-UAP-HPSR**
#### AlexNet
##### Hybrid
train:
sharpness = 0.1 eps = 0.0001 alpha = 1/2
python train_avg.py --surrogate_model alexnet --target_model alexnet --val_dataset_name imagenet --p_active --n_active --p_rate 1.0 --n_rate 0.2 --lam 1.0  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/TRM_UAP_HPSR_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy
#### Vgg16
##### Hybrid
train:
sharpness = 4 eps = 0.001 alpha = 1/2
python train_avg.py --surrogate_model vgg16 --target_model vgg16 --val_dataset_name imagenet --p_active --n_active --p_rate 0.8 --n_rate 0.7 --lam 1.0  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 2
test:
python main_SelectData_ByKL.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/TRM_UAP_HPSR_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=hybrid.npu
#### Vgg19
##### Hybrid
train:
sharpness = 1 eps = 0.001 alpha = 1/2
python train_avg.py --surrogate_model vgg19 --target_model vgg19 --val_dataset_name imagenet --p_active --n_active --p_rate 0.8 --n_rate 0.8 --lam 0.5  --prior hybrid --std 10 --gauss_t0 400 --gauss_gamma 10
test:
python main_SelectData_ByKL.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/TRM_UAP_HPSR_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=hybrid.npy
#### ResNet152
##### Hybrid
train:
sharpness = 3 eps = 0.001 alpha = 1
python train_avg.py --surrogate_model resnet152 --target_model resnet152 --val_dataset_name imagenet --p_active --n_active --p_rate 0.3 --n_rate 0.2 --lam 1.5  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/TRM_UAP_HPSR_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=hybrid.npy
#### GoogleNet
##### Hybrid
train:
sharpness = 1 eps = 0.0001 alpha = 1/2
python train_avg.py --surrogate_model googlenet --target_model googlenet --val_dataset_name imagenet --p_active --n_active --p_rate 0.55 --n_rate 0.2 --lam 1.0  --prior hybrid
test:
python main_SelectData_ByKL.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/TRM_UAP_HPSR_googlenet_dataset=imagenet_p_rate=0.65_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy

##### addcnn
###### ResNet50
###### Hybrid
train:
sharpness = 3 eps = 0.001 alpha = 1
python train_avg.py --surrogate_model resnet50 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.7 --n_rate 0.7 --lam 1.0 --prior hybrid
test:
python main_HPSR.py --surrogate_model resnet50 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/addcnn/TRM_UAP_HPSR_resnet50_dataset=imagenet_p_rate=0.7_n_rate=0.7_seed=123_lambda=1.0_prior=hybrid.npy --additional_cnn
###### DenseNet121
###### Hybrid
train:
sharpness = 1 eps = 0.001 alpha = 1
python train_avg.py --surrogate_model densenet121 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.35 --n_rate 0.35 --lam 1.0 --prior hybrid
test:
python main_HPSR.py --surrogate_model densenet121 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/addcnn/TRM_UAP_HPSR_densenet121_dataset=imagenet_p_rate=0.35_n_rate=0.35_seed=123_lambda=1.0_prior=hybrid.npy --additional_cnn
###### MobileNet-v3-large
###### Hybrid
train:
sharpness = 1 eps = 0.001 alpha = 1
python train_avg.py --surrogate_model mobilenet_v3_large --val_dataset_name imagenet  --p_active --n_active --p_rate 1.0 --n_rate 0.3 --lam 0.1 --prior hybrid
test:
python main_HPSR.py --surrogate_model mobilenet_v3_large --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/addcnn/TRM_UAP_HPSR_mobilenet_v3_large_dataset=imagenet_p_rate=0.9_n_rate=0.9_seed=123_lambda=1.0_prior=hybrid.npy --additional_cnn
###### Inception-v3
###### Hybrid
train:
sharpness = 1 eps = 0.001 alpha = 1
python train_avg.py --surrogate_model inception_v3 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.2 --n_rate 0.2 --lam 1.0 --prior hybrid
test:
python main_HPSR.py --surrogate_model inception_v3 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/addcnn/TRM_UAP_HPSR_inception_v3_dataset=imagenet_p_rate=0.2_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy --additional_cnn
###### EfficientNet-b2
###### Hybrid
train:
sharpness = 0.1 eps = 0.001 alpha = 1
python train_avg.py --surrogate_model efficientnet_b2 --val_dataset_name imagenet  --p_active --n_active --p_rate 0.9 --n_rate 0.1 --lam 1.0 --prior hybrid
test:
python main_HPSR.py --surrogate_model efficientnet_b2 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/addcnn/TRM_UAP_HPSR_efficientnet_b2_dataset=imagenet_p_rate=0.9_n_rate=0.9_seed=123_lambda=1.0_prior=hybrid.npy --additional_cnn
###### RegNet_Y_8gf
###### Hybrid
train:
sharpness = 0.1 eps = 0.001 alpha = 1
    python train_avg.py --surrogate_model regnet_y_8gf --val_dataset_name imagenet  --p_active --n_active --p_rate 1.0 --n_rate 0.1 --lam 1.0 --prior hybrid
test:
python main_HPSR.py --surrogate_model regnet_y_8gf --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/addcnn/TRM_UAP_HPSR_regnet_y_8gf_dataset=imagenet_p_rate=1.0_n_rate=1.0_seed=123_lambda=1.0_prior=hybrid.npy --additional_cnn

## **#PSP-UAP**
### **#PSP-UAP-ORI**
#### AlexNet
##### Gauss
train:
python main.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 1 --input_transform
##### Jigsaw
train:
python main.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior jigsaw --re_weight --temper 1 --input_transform
##### Perlin
train:
python main.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior perlin --re_weight --temper 1 --input_transform
#### Vgg16
##### Gauss
train:
python main.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 5 --input_transform
##### Jigsaw
train:
python main.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior jigsaw --re_weight --temper 5 --input_transform
##### Perlin
train:
python main.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior perlin --re_weight --temper 5 --input_transform
#### Vgg19
##### Gauss
train:
python main.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 5 --input_transform
##### Jigsaw
train:
python main.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior jigsaw --re_weight --temper 5 --input_transform
##### Perlin
train:
python main.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior perlin --re_weight --temper 5 --input_transform
#### ResNet152
##### Gauss
train:
python main.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior gauss --re_weight --temper 3 --input_transform
##### Jigsaw
train:
python main.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior jigsaw --re_weight --temper 3 --input_transform
##### Perlin
train:
python main.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior perlin --re_weight --temper 3 --input_transform
#### GoogleNet
##### Gauss
train:
python main.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior gauss --re_weight --temper 5 --input_transform
##### Jigsaw
train:
python main.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior jigsaw --re_weight --temper 5 --input_transform
##### Perlin
train:
python main.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior perlin --re_weight --temper 5 --input_transform
## **#add_cnn**
#### Resnet50
##### jigsaw
train:
python main.py --surrogate_model resnet50--data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.7 --p_active --prior jigsaw --re_weight --temper 3 --input_transform --additional_cnn
#### DenseNet121
##### jigsaw
train:
python main.py --surrogate_model densenet121 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.35 --p_active --prior jigsaw --re_weight --temper 10 --input_transform --additional_cnn
#### mobilenet_v3_large
##### gauss
train:
python main.py  --surrogate_model mobilenet_v3_large --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.9 --p_active --prior gauss --re_weight --temper 2 --input_transform --additional_cnn
#### inception_v3
##### jigsaw
train:
python  main.py  --surrogate_model inception_v3 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.2 --p_active --prior jigsaw --re_weight --temper 3 --input_transform --additional_cnn --delta_size 299
#### efficientnet_b2
##### jigsaw
train:
python main.py  --surrogate_model efficientnet_b2 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.9 --p_active --prior jigsaw --re_weight --temper 3 --input_transform --additional_cnn --delta_size 260
#### regnet_y_8gf
##### jigsaw
train:
python main.py --surrogate_model regnet_y_8gf --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior jigsaw --re_weight --temper 3 --input_transform

## **#PSP-UAP-HP**
#### AlexNet
##### hybrid
train:
sharpness = 0.5
python main_HP.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 3 --input_transform
#### Vgg16
##### hybrid
train:
sharpness = 4 
python main_HP.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 5 --input_transform
#### Vgg19
##### hybrid
train:
sharpness = 1
python main_HP.py --surr
python main_HP.py --sogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.9 --p_active --prior hybrid --re_weight --temper 5 --input_transform
#### ResNet152
##### hybrid
train:
sharpness = 4urrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior hybrid --re_weight --temper 3 --input_transform
#### GoogleNet
##### hybrid
train:
sharpness = 1
python main_HP.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior hybrid --re_weight --temper 5 --input_transform

## **#PSP-UAP-HMP**
#### AlexNet
##### hybrid
train:
sharpness = 0.5
python main_HMP.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 1 --input_transform
#### Vgg16
##### hybrid
train:
sharpness = 4 
python main_HMP.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 5 --input_transform
#### Vgg19
##### hybrid
train:
sharpness = 1
python main_HMP.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.9 --p_active --prior hybrid --re_weight --temper 5 --input_transform
#### ResNet152
##### hybrid
train:
sharpness = 0.1 
python main_HMP.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior hybrid --re_weight --temper 3 --input_transform
#### GoogleNet
##### hybrid
train:
sharpness = 0.1
python main_HMP.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior hybrid --re_weight --temper 5 --input_transform

## **#PSP-UAP-SR**
#### AlexNet
##### Gauss
eps =0.01 alpha = 1
train:
python main_SR.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 1 --input_transform
#### VGG16
##### Gauss
eps=0.01 alpha=1/2
train:
python main_SR.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 5 --input_transform
#### VGG19
##### Gauss
eps=0.01 alpha=1/2
train:
python main_SR.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 5 --input_transform
#### ResNet152
##### Jigsaw
eps=0.005 alpha=1
train:
python main_SR.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior jigsaw --re_weight --temper 3 --input_transform
#### GoogleNet
##### Jigsaw
eps=0.01 alpha=1/2
train:
python main_SR.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior jigsaw --re_weight --temper 5 --input_transform


## **#PSP-UAP-HPSR**
#### AlexNet
##### Hybrid
train:
sharpness = 0.5 eps =0.01 alpha = 1
python main_HPSR.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 1 --input_transform
 python main_HPSR_V2.py --surrogate_model alexnet --data_path /home/ubuntu/tanzhi/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 1 --input_transform --sharpness 0.5 --alpha 1
 python main_HPSR_V3.py --surrogate_model alexnet --data_path /home/ubuntu/tanzhi/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 1 --input_transform --sharpness 0.5 --alpha 1

python main_HPSR_Cosine.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 1 --input_transform --sharpness 1.0 --neighbor_step 0.01 --alpha 1

#### Vgg16
##### Hybrid
train:
sharpness = 4 eps=0.01 alpha=1/2
python main_HPSR.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 5 --input_transform
python main_HPSR_Cosine.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 5 --input_transform --sharpness 4.0 --neighbor_step 0.01 --alpha 0.5
python main_HPSR_V3.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 5 --input_transform --sharpness 4.0 --alpha 0.5


#### Vgg19
##### Hybrid
train:
sharpness = 1 eps=0.01 alpha=1/2
python main_HPSR.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.9 --p_active --prior hybrid --re_weight --temper 5 --input_transform
#### ResNet152
##### Hybrid
train:
sharpness = 4 eps=0.005 alpha=1
python main_HPSR.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior hybrid --re_weight --temper 3 --input_transform
#### GoogleNet
##### Hybrid
train:
sharpness = 1 eps=0.01 alpha=1/2
python main_HPSR.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior hybrid --re_weight --temper 5 --input_transform
## **#add_cnn**
#### Resnet50
##### Hybrid
train:
sharpness = 1 eps=0.01 alpha=1/2
python main_HPSR.py --surrogate_model resnet50--data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.7 --p_active --prior hybrid --re_weight --temper 3 --input_transform --additional_cnn
#### DenseNet121
##### Hybrid
train:
sharpness =1 eps=0.01 alpha=1
python main_HPSR.py --surrogate_model densenet121 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.35 --p_active --prior hybrid --re_weight --temper 10 --input_transform --additional_cnn
#### mobilenet_v3_large
##### Hybrid
train:
sharpness =3 eps=0.01 alpha=1
python main_HPSR.py  --surrogate_model mobilenet_v3_large --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 0.1 --input_transform --additional_cnn
#### inception_v3
##### Hybrid
train:
sharpness =0.5 eps=0.01 alpha=1
python main_HPSR.py  --surrogate_model inception_v3 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.2 --p_active --prior hybrid --re_weight --temper 3 --input_transform --additional_cnn --delta_size 299
#### efficientnet_b2
##### Hybrid
train:
sharpness =0.1 eps=0.01 alpha=1
python main_HPSR.py  --surrogate_model efficientnet_b2 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.9 --p_active --prior hybrid --re_weight --temper 3 --input_transform --additional_cnn --delta_size 260
#### regnet_y_8gf
##### Hybrid
train:
sharpness =0.5 eps=0.01 alpha=1
python main_HPSR.py  --surrogate_model regnet_y_8gf --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 3 --input_transform --additional_cnn