import numpy as np
import torch
import os

from matplotlib import pyplot as plt


def get_uap(path,device):
    uap = np.load(path)
    uap = torch.tensor(uap, device=device)
    return uap


import torch
import numpy as np
import matplotlib.pyplot as plt


def plot(uap):
    """可视化 Universal Adversarial Perturbation，画布大小与图片一致"""
    if isinstance(uap, torch.Tensor):
        uap = uap.detach().cpu().numpy()

    # 去掉 batch 维度
    if uap.ndim == 4 and uap.shape[0] == 1:
        uap = uap.squeeze(0)

    # 调整通道顺序 (C,H,W) -> (H,W,C)
    if uap.shape[0] == 3:
        uap = np.transpose(uap, (1, 2, 0))

    # 归一化到 [0,1]
    uap = (uap - uap.min()) / (uap.max() - uap.min())

    h, w, _ = uap.shape
    dpi = 100  # 设置 DPI
    plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    plt.imshow(uap)
    plt.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 去掉边距
    plt.show()
def save(uap, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='uap.png'):
    """
    动态保存 Universal Adversarial Perturbation 图片

    参数:
    uap: Universal Adversarial Perturbation 数据
    output_dir: 输出目录，默认为 '/home/ubuntu/tanzhi/PSP_UAP/images/uap'
    filename: 文件名，默认为 'uap.png'
    """
    if isinstance(uap, torch.Tensor):
        uap = uap.detach().cpu().numpy()  # 转换为 NumPy

    if uap.shape == (1, 3, 224, 224):
        uap = uap.squeeze(0)  # 变成 (3, 224, 224)
    if uap.shape == (1, 3, 299, 299):
        uap = uap.squeeze(0)  # 变成 (3, 224, 224)
    if uap.shape == (1, 3, 260, 260):
        uap = uap.squeeze(0)  # 变成 (3, 224, 224)
    uap = np.transpose(uap, (1, 2, 0))  # 变成 (224, 224, 3) 以便 Matplotlib 处理
    uap = (uap - uap.min()) / (uap.max() - uap.min())  # 归一化到 [0,1]

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 构建完整的文件路径
    file_path = os.path.join(output_dir, filename)

    # 使用 imsave 保存图片
    plt.imsave(file_path, uap)

    print(f"UAP saved to {file_path}")
# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def main():
    # 读取 UAP
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # alexnet_GD_ORI
    alexnet_GD_ORI= get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/AlexNet/Result/First/GD_UAP_ORI_alexnet_dataset=imagenet_seed=123_prior=gauss.npy',
        device)
    save(alexnet_GD_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='alexnet_GD_ORI.png')
    plot(alexnet_GD_ORI)

    # vgg16_GD_ORI
    vgg16_GD_ORI= get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/VGG16/Result/First/GD_UAP_ORI_vgg16_dataset=imagenet_seed=123_prior=gauss.npy',
        device
    )
    save(vgg16_GD_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg16_GD_ORI.png')
    plot(vgg16_GD_ORI)

    # vgg19_GD_ORI
    vgg19_GD_ORI= get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/VGG19/Result/First/GD_UAP_ORI_vgg19_dataset=imagenet_seed=123_prior=gauss.npy',
        device
    )
    save(vgg19_GD_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg19_GD_ORI.png')
    plot(vgg19_GD_ORI)

    # resnet152_GD_ORI
    resnet152_GD_ORI= get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/ResNet152/Result/First/GD_UAP_ORI_resnet152_dataset=imagenet_seed=123_prior=gauss.npy',
        device
    )
    save(resnet152_GD_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='resnet152_GD_ORI.png')
    plot(resnet152_GD_ORI)

    # googlenet_GD_ORI
    googlenet_GD_ORI= get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_ORI/Final_UAP/GoogleNet/Result/First/GD_UAP_ORI_googlenet_dataset=imagenet_seed=123_prior=gauss.npy',
        device
    )
    save(googlenet_GD_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='googlenet_GD_ORI.png')
    plot(googlenet_GD_ORI)

    # alexnet_GD_HPSR
    alexnet_GD_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/AlexNet/Result/First/GD_UAP_HPSR_alexnet_dataset=imagenet_seed=123_prior=hybrid.npy',
        device)
    save(alexnet_GD_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='alexnet_GD_HPSR.png')
    plot(alexnet_GD_HPSR)

    # vgg16_GD_HPSR
    vgg16_GD_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/VGG16/Result/First/GD_UAP_HPSR_vgg16_dataset=imagenet_seed=123_prior=hybrid.npy',
        device
    )
    save(vgg16_GD_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg16_GD_HPSR.png')
    plot(vgg16_GD_HPSR)

    # vgg19_GD_HPSR
    vgg19_GD_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/VGG19/Result/First/GD_UAP_HPSR_vgg19_dataset=imagenet_seed=123_prior=hybrid.npy',
        device
    )
    save(vgg19_GD_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg19_GD_HPSR.png')
    plot(vgg19_GD_HPSR)

    # resnet152_GD_HPSR
    resnet152_GD_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/ResNet152/Result/First/GD_UAP_HPSR_resnet152_dataset=imagenet_seed=123_prior=hybrid.npy',
        device
    )
    save(resnet152_GD_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='resnet152_GD_HPSR.png')
    plot(resnet152_GD_HPSR)

    # googlenet_GD_HPSR
    googlenet_GD_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/GDUAP/GDUAP_HPSR/Final_UAP/GoogleNet/Result/First/GD_UAP_HPSR_googlenet_dataset=imagenet_seed=123_prior=hybrid.npy',
        device
    )
    save(googlenet_GD_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='googlenet_GD_HPSR.png')
    plot(googlenet_GD_HPSR)

    # alexnet_TRM_ORI
    alexnet_TRM_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/AlexNet/Result/First/TRM_UAP_ORI_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=gauss.npy',
        device
    )
    save(alexnet_TRM_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='alexnet_TRM_ORI.png')
    plot(alexnet_TRM_ORI)

    # vgg16_TRM_ORI
    vgg16_TRM_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/VGG16/Result/First/TRM_UAP_ORI_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=gauss.npy',
        device
    )
    save(vgg16_TRM_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg16_TRM_ORI.png')
    plot(vgg16_TRM_ORI)

    # vgg19_TRM_ORI
    vgg19_TRM_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/VGG19/Result/First/TRM_UAP_ORI_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=gauss.npy',
        device
    )
    save(vgg19_TRM_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg19_TRM_ORI.png')
    plot(vgg19_TRM_ORI)

    # resnet152_TRM_ORI
    resnet152_TRM_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/ResNet152/Result/First/TRM_UAP_ORI_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=jigsaw.npy',
        device
    )
    save(
        resnet152_TRM_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='resnet152_TRM_ORI.png'
    )
    plot(resnet152_TRM_ORI)

    # googlenet_TRM_ORI
    googlenet_TRM_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/GoogleNet/Result/First/TRM_UAP_ORI_googlenet_dataset=imagenet_p_rate=0.65_n_rate=0.2_seed=123_lambda=1.0_prior=jigsaw.npy',
        device
    )
    save(
        googlenet_TRM_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='googlenet_TRM_ORI.png'
    )
    plot(googlenet_TRM_ORI)

    # alexnet_TRM_HPSR
    alexnet_TRM_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/AlexNet/Result/First/TRM_UAP_HPSR_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy',
        device
    )
    save(
        alexnet_TRM_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='alexnet_TRM_HPSR.png'
    )
    plot(alexnet_TRM_HPSR)

    # vgg16_TRM_HPSR
    vgg16_TRM_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/VGG16/Result/First/TRM_UAP_HPSR_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=hybrid.npy',
        device
    )
    save(
        vgg16_TRM_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg16_TRM_HPSR.png'
    )
    plot(vgg16_TRM_HPSR)

    # vgg19_TRM_HPSR
    vgg19_TRM_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/VGG19/Result/First/TRM_UAP_HPSR_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=hybrid.npy',
        device
    )
    save(
        vgg19_TRM_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg19_TRM_HPSR.png'
    )
    plot(vgg19_TRM_HPSR)

    # resnet152_TRM_HPSR
    resnet152_TRM_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/ResNet152/Result/First/TRM_UAP_HPSR_resnet152_dataset=imagenet_p_rate=0.3_n_rate=0.2_seed=123_lambda=1.5_prior=hybrid.npy',
        device
    )
    save(
        resnet152_TRM_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='resnet152_TRM_HPSR.png'
    )
    plot(resnet152_TRM_HPSR)

    # googlenet_TRM_HPSR
    googlenet_TRM_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/GoogleNet/Result/First/TRM_UAP_HPSR_googlenet_dataset=imagenet_p_rate=0.55_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.npy',
        device
    )
    save(
        googlenet_TRM_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='googlenet_TRM_HPSR.png'
    )
    plot(googlenet_TRM_HPSR)

    # alexnet_PSP_ORI
    alexnet_PSP_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/AlexNet/Result/First/PSPUAP_ORI_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy',
        device
    )
    save(alexnet_PSP_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='alexnet_PSP_ORI.png')
    plot(alexnet_PSP_ORI)

    # vgg16_PSP_ORI
    vgg16_PSP_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/VGG16/Result/First/PSPUAP_ORI_5.0_6_10_vgg16_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy',device
    )
    save(vgg16_PSP_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg16_PSP_ORI.png')
    plot(vgg16_PSP_ORI)

    # vgg19_PSP_ORI
    vgg19_PSP_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/VGG19/Result/First/PSPUAP_ORI_5.0_6_10_vgg19_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy',device
    )
    save(vgg19_PSP_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg19_PSP_ORI.png')
    plot(vgg19_PSP_ORI)

    # resnet152_PSP_ORI
    resnet152_PSP_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/ResNet152/Result/First/PSPUAP_ORI_3.0_6_10_resnet152_dataset=imagenet_p_rate=0.65_seed=126_prior=jigsaw_True.npy',device
    )
    save(
        resnet152_PSP_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='resnet152_PSP_ORI.png'
    )
    plot(resnet152_PSP_ORI)

    # googlenet_PSP_ORI
    googlenet_PSP_ORI = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/GoogleNet/Result/First/PSPUAP_ORI_5.0_6_10_googlenet_dataset=imagenet_p_rate=0.55_seed=126_prior=jigsaw_True.npy',device
    )
    save(
        googlenet_PSP_ORI, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='googlenet_PSP_ORI.png'
    )
    plot(googlenet_PSP_ORI)

    # alexnet_PSP_HPSR
    alexnet_PSP_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/AlexNet/Result/First/PSPUAP_HPSR_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device
    )
    save(alexnet_PSP_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='alexnet_PSP_HPSR.png')
    plot(alexnet_PSP_HPSR)

    # vgg16_PSP_HPSR
    vgg16_PSP_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/VGG16/Result/First/PSPUAP_HPSR_5.0_6_10_vgg16_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',device
    )
    save(vgg16_PSP_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg16_PSP_HPSR.png')
    plot(vgg16_PSP_HPSR)

    # vgg19_PSP_HPSR
    vgg19_PSP_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/VGG19/Result/First/PSPUAP_HPSR_5.0_6_10_vgg19_dataset=imagenet_p_rate=0.9_seed=126_prior=hybrid_True.npy',device
    )
    save(vgg19_PSP_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='vgg19_PSP_HPSR.png')
    plot(vgg19_PSP_HPSR)

    # resnet152_PSP_HPSR
    resnet152_PSP_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/ResNet152/Result/First/PSPUAP_HPSR_3.0_6_10_resnet152_dataset=imagenet_p_rate=0.65_seed=126_prior=hybrid_True.npy',device
    )
    save(
        resnet152_PSP_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='resnet152_PSP_HPSR.png'
    )
    plot(resnet152_PSP_HPSR)

    # googlenet_PSP_HPSR
    googlenet_PSP_HPSR = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/GoogleNet/Result/First/PSPUAP_HPSR_5.0_6_10_googlenet_dataset=imagenet_p_rate=0.55_seed=126_prior=hybrid_True.npy',device
    )
    save(
        googlenet_PSP_HPSR, output_dir='/mnt/experiment_data/tanzhi/UAP_DATA/UAP_Plot', filename='googlenet_PSP_HPSR.png'
    )
    plot(googlenet_PSP_HPSR)

# 只有在运行该脚本时才会执行 main()
if __name__ == '__main__':
    main()


