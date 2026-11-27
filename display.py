from functions import *
import torch
import os

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    # 读取 UAP
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # alexnet
    # alexnetuap_iter_400= get_uap(
    #     '/home/ubuntu/tanzhi/PSP_UAP/results/midState/alexnet_perlin_checkpoint_delta_iter_400.npy',
    #     device)
    # save(alexnetuap_iter_400, output_dir='/home/ubuntu/tanzhi/PSP_UAP/images/uap', filename='alexnetuap_perlin_iter_400.png')
    # plot(alexnetuap_iter_400)


    # alexnetuap_hybrid = get_uap('/mnt//PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device)
    # assert alexnetuap_hybrid.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(alexnetuap_hybrid, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_hybrid.png')
    # # 可视化 UAP
    # plot(alexnetuap_hybrid)
    # alexnetuap_gauss = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device)
    # assert alexnetuap_gauss.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(alexnetuap_gauss, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_gauss.png')
    # # 可视化 UAP
    # plot(alexnetuap_gauss)

    # alexnetuap_jigsaw = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=jigsaw_True.npy',device)
    # assert alexnetuap_jigsaw.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(alexnetuap_jigsaw, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_jigsaw.png')
    # # 可视化 UAP
    # plot(alexnetuap_jigsaw)
    #
    # alexnet_uap = get_uap(
    #     # '/mnt/experiment_data/tanzhi/PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',
    #     '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_SR/Final_UAP/PSPUAP_SR_5.0_6_10_vgg16_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy',
    #     device)
    # assert alexnet_uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # plot(alexnet_uap)
    # vgg16uap_gauss = get_uap( '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/Cosine/PSPUAP_HPSR_Cosine_5.0_6_10_vgg16_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_0.5_0.5_True.npy',device)
    # assert vgg16uap_gauss.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(vgg16uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg16uap_hybrid.png')
    # # 可视化 UAP
    # plot(vgg16uap_gauss)
    # vgg16uap_jigsaw = get_uap( '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/AlexNet/PSPUAP_HPSR_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device)
    # assert vgg16uap_jigsaw.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # plot(vgg16uap_jigsaw)
    # vgg16uap_perlin = get_uap( '/mnt/experiment_data/tanzhi/UAP_DATA/loss_analysis/PSP_ORI_Loss/PSPUAP_ORI_loss_5.0_6_1_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy',device)
    # assert vgg16uap_perlin.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # plot(vgg16uap_perlin)
    # uap_perlin = get_uap( '/mnt/experiment_data/tanzhi/UAP_DATA/loss_analysis/PSP_ORI_Loss/PSPUAP_ORI_loss_3.0_6_1_resnet152_dataset=imagenet_p_rate=0.65_seed=126_prior=jigsaw_True.npy',device)
    # assert uap_perlin.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # plot(uap_perlin)
    vgg19uap = get_uap('/home/ubuntu/tanzhi/results/PSPUAP_HPSR_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_0.5_0.05_True.npy',device)
    assert vgg19uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(vgg16uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg16uap_hybrid.png')
    # 可视化 UAP
    plot(vgg19uap)
    # vgg19uap = get_uap('/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/VGG19/PSPUAP_ORI_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=jigsaw_True.npy',device)
    # assert vgg19uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(vgg16uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg16uap_hybrid.png')
    # # 可视化 UAP
    # plot(vgg19uap)
    # vgg19uap = get_uap('/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/VGG19/PSPUAP_ORI_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=perlin_True.npy',device)
    # assert vgg19uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(vgg16uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg16uap_hybrid.png')
    # 可视化 UAP
    # plot(vgg19uap)
    # resnet152uap = get_uap('/home/ubuntu/tanzhi/TRMUAP-main/perturbations/gduap/uap_resnet152_dataset=imagenet_seed=123_prior=hybrid.npy',device)
    # assert resnet152uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(vgg16uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg16uap_hybrid.png')
    # # 可视化 UAP
    # plot(resnet152uap)
    # googlenetuap = get_uap('/home/ubuntu/tanzhi/TRMUAP-main/perturbations/gduap/uap_googlenet_dataset=imagenet_seed=123_prior=perlin.npy',device)
    # assert googlenetuap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(vgg16uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg16uap_hybrid.png')
    # # 可视化 UAP
    # plot(googlenetuap)

    # vgg16uap_gauss = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg16_dataset=imagenet_p_rate=1.0_seed=42_prior=jigsaw_True.npy',device)
    # assert vgg16uap_gauss.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(vgg16uap_gauss, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg16uap_gauss.png')
    # # 可视化 UAP
    # plot(vgg16uap_gauss)
    #
    # alexnetuap_hybrid = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device)
    # assert alexnetuap_hybrid.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(alexnetuap_hybrid, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_hybrid.png')
    # # 可视化 UAP
    # plot(alexnetuap_hybrid)
    # alexnetuap_gauss= get_uap(
    #     '/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=42_prior=gauss_True.npy',
    #     device)
    # assert alexnetuap_gauss.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(alexnetuap_hybrid, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_hybrid.png')
    # # 可视化 UAP
    # plot(alexnetuap_gauss)
    # alexnetuap_hybrid = get_uap(
    #     '/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=42_prior=hybrid_True.npy',
    #     device)
    # assert alexnetuap_hybrid.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(alexnetuap_hybrid, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_hybrid.png')
    # # 可视化 UAP
    # plot(alexnetuap_hybrid)
    # alexnetuap_hybrid = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device)
    # assert alexnetuap_hybrid.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(alexnetuap_hybrid, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='alexnetuap_hybrid.png')
    # # 可视化 UAP
    # plot(alexnetuap_hybrid)
    # vgg19uap = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device)
    # assert vgg19uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(vgg19uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg19uap_hybrid.png')
    # # 可视化 UAP
    # plot(vgg19uap)
    # vgg19uap_1 = get_uap(
    #     '/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg19_dataset=imagenet_p_rate=0.9_seed=126_prior=hybrid_True.npy',
    #     device)
    # assert vgg19uap_1.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # 可视化 UAP
    # plot(vgg19uap_1)
    # vgg19uap_2 = get_uap(
    #     '/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg19_dataset=imagenet_p_rate=0.8_seed=126_prior=hybrid_True.npy',
    #     device)
    # assert vgg19uap_2.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(vgg19uap_2, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg19uap_hybrid.png')
    # # 可视化 UAP
    # plot(vgg19uap_2)
    # vgg19uap_gauss = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy',device)
    # assert vgg19uap_gauss.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # save(vgg19uap_gauss, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg19uap_gauss.png')
    # # 可视化 UAP
    # plot(vgg19uap_gauss)
    # vgg19uap = get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device)
    # assert vgg19uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(vgg19uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='vgg19uap_hybrid.png')
    # # 可视化 UAP
    # plot(vgg19uap)
    # # resnet152uap= get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_resnet152_dataset=imagenet_p_rate=0.55_seed=126_prior=hybrid_True.npy',device)
    # # assert  resnet152uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # # save( resnet152uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename=' resnet152uap_hybrid.png')
    # # # 可视化 UAP
    # # plot( resnet152uap)
    # resnet152uap= get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_3.0_6_10_resnet152_dataset=imagenet_p_rate=0.65_seed=126_prior=hybrid_True.npy',device)
    # assert  resnet152uap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save( resnet152uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename=' resnet152uap_hybrid.png')
    # # 可视化 UAP
    # plot( resnet152uap)
    # googlenetuap= get_uap('/root/autodl-tmp/PSP_UAP/results/additional/uap_reweight_5.0_6_10_googlenet_dataset=imagenet_p_rate=0.55_seed=126_prior=hybrid_True.npy',device)
    # assert googlenetuap.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x224x224"
    # # save(googlenetuap, output_dir='/root/autodl-tmp/PSP_UA/images/uap', filename='googlenetuap_hybrid.png')
    # # 可视化 UAP
    # plot(googlenetuap)


# 只有在运行该脚本时才会执行 main()
if __name__ == '__main__':
    main()


