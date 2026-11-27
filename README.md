# Data-free Universal Adversarial Perturbation with Pseudo-semantic Prior

## Introduction
This repository contains the code for our submission to CVPR 2025 (ID: 2166).  
We propose a novel data-free universal adversarial attack method that leverages semantic samples drawn from a pseudo-semantic prior.  
The implementation is based on PyTorch.

## Preparation
* Our PSP-UAP method has been tested on the following environment:
  - **Operating System**: Ubuntu 20.04  
  - **Python**: 3.8  
  - **PyTorch**: 1.11.0  
  - **Torchvision**: 0.12.0  
  - **CUDA**: 11.3  
* To install the required Python packages, run the following commands:
```bash
conda create -y -n PSP python=3.8
conda activate PSP
conda install -y pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch
pip install matplotlib tqdm opencv-python scikit-image imageio
```

* Download the ImageNet validation set from [here](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php).
* Pre-trained models will be loaded automatically from Torchvision.

​
## Usage
### 1. Training
The commands below initiate training to craft a UAP using a surrogate model with optimal hyperparameters.
After training, the generated UAP will be evaluated for attack performance on predefined target models using the ImageNet validation set.

```bash
python main.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 1 --input_transform
python main_V1.py --surrogate_model alexnet --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 1 --input_transform

python main.py --surrogate_model vgg16 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 5 --input_transform
python main_V1.py --surrogate_model vgg16 --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --p_rate 1.0 --p_active --prior hybird --re_weight --temper 5 --input_transform

python main.py --surrogate_model vgg16 --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 5 --input_transform

python main.py --surrogate_model vgg19 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior gauss --re_weight --temper 5 --input_transform

python main.py --surrogate_model resnet152 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior jigsaw --re_weight --temper 3 --input_transform

python main_V14_for_PSP_V14.py --surrogate_model resnet152 --data_path /root/autodl-tmp/PSP_UAP/data/Imagenet/val --p_rate 0.65 --p_active --prior hybrid --re_weight --temper 3 --input_transform

python main.py --surrogate_model googlenet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 0.55 --p_active --prior jigsaw --re_weight --temper 5 --input_transform

python main.py --surrogate_model resnet50 --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --p_rate 0.7 --p_active --prior jigsaw --re_weight --temper 3 --input_transform --additional_cnn

python main.py --surrogate_model densenet121 --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --p_rate 0.9 --p_active --prior jigsaw --re_weight --temper 10 --input_transform --additional_cnn

python main.py --surrogate_model mobilenet_v3_large --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --p_rate 0.9 --p_active --prior gauss --re_weight --temper 2 --input_transform --additional_cnn
python main_V15.py --surrogate_model mobilenet_v3_large --data_path /root/autodl-tmp/PSP_UAP/data/Imagenet/val --p_rate 0.9 --p_active --prior hybrid --re_weight --temper 2 --input_transform --additional_cnn
python main_V15.py --surrogate_model inception_v3 --data_path /root/autodl-tmp/PSP_UAP/data/Imagenet/val --p_rate 0.2 --p_active --prior jigsaw --re_weight --temper 3 --input_transform --additional_cnn --delta_size 299
python main_V1.py --surrogate_model vgg16 --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --p_rate 1.0 --p_active --prior hybird --re_weight --temper 5 --input_transform
python main_SelectData_ByKLWeight.py --surrogate_model alexnet --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 5 --input_transform
python main_SelectData_ByKLWeight.py --surrogate_model efficientnet_b0 --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --p_rate 1.0 --p_active --prior hybrid --re_weight --temper 5 --input_transform --additional_cnn

```


### 2. Testing
To evaluate a pre-generated UAP, use the following command:

```bash
python main.py --data_path /mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val --uap_path /mnt/experiment_data/tanzhi/TRMUAP-main/perturbations/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy

python main.py --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --uap_path /home/ubuntu/tanzhi/PSP_UAP/results/additional/uap_reweight_3.0_6_10_resnet50_dataset=imagenet_p_rate=0.7_seed=126_prior=jigsaw_True.npy

python main.py --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --uap_path /home/ubuntu/tanzhi/PSP_UAP/results/additional/uap_reweight_3.0_6_10_resnet152_dataset=imagenet_p_rate=0.65_seed=126_prior=jigsaw_True.npy

python main.py --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --uap_path /home/ubuntu/tanzhi/PSP_UAP/results/additional/uap_reweight_5.0_6_10_googlenet_dataset=imagenet_p_rate=0.55_seed=126_prior=jigsaw_True.npy

python main.py --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --uap_path /home/ubuntu/tanzhi/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg16_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy

python main.py --data_path /home/ubuntu/tanzhi/TRMUAP-main/dataset/val --uap_path /home/ubuntu/tanzhi/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy
```
python main_V15.py --surrogate_model resnet152 --data_path /root/autodl-tmp/PSP_UAP/data/Imagenet/val --uap_path /root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_googlenet_dataset=imagenet_p_rate=0.55_seed=126_prior=jigsaw_True.npy

Alternatively, to evaluate the UAP on additional CNN models, use the following command:

```bash
python main.py --data_path DATA_PATH --uap_path UAP_PATH --additional_cnn
```