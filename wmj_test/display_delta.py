from functions import *
import torch
import os

# 设备配置
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    # 读取 UAP
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # alexnet
    # alexnetuap_iter_400 = get_uap(
    #     '/home/ubuntu/tanzhi/PSP_UAP/results/midState/alexnet_perlin_checkpoint_delta_iter_400.npy',
    #     device)
    # save(alexnetuap_iter_400, output_dir='/home/ubuntu/tanzhi/PSP_UAP/images/uap', filename='alexnetuap_perlin_iter_400.png')
    # plot(alexnetuap_iter_400)

    alexnetuap_hybrid = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HP/Final_UAP/Hard_Weight/PSPUAP_HP_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',
        "cpu")
    assert alexnetuap_hybrid.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(alexnetuap_hybrid, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_hybrid.png')
    # 可视化 UAP
    plot(alexnetuap_hybrid)

if __name__ == '__main__':
    main()



