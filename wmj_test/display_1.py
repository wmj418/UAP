from functions import *
import torch
import os
# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    # 读取 UAP
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inception_v3_uap_iter_200 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HP/Final_UAP/Easy_Weight/PSPUAP_HP_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy',
        device)
    assert inception_v3_uap_iter_200.shape == (1, 3, 224, 224), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_iter_200)
    inception_v3_uap_iter_400 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/iter_UAP/addcnn/PSP_UAP_HPSR_inception_v3_hybrid_checkpoint_delta_iter_400.npy',
        device)
    assert inception_v3_uap_iter_400.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_iter_400)
    inception_v3_uap_iter_800 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/iter_UAP/addcnn/PSP_UAP_HPSR_inception_v3_hybrid_checkpoint_delta_iter_800.npy',
        device)
    assert inception_v3_uap_iter_800.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_iter_800)
    inception_v3_uap_iter_1800 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/iter_UAP/addcnn/PSP_UAP_HPSR_inception_v3_hybrid_checkpoint_delta_iter_1800.npy',
        device)
    assert inception_v3_uap_iter_1800.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_iter_1800)
    inception_v3_uap_iter_3400 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/iter_UAP/addcnn/PSP_UAP_HPSR_inception_v3_hybrid_checkpoint_delta_iter_3400.npy',
        device)
    assert inception_v3_uap_iter_3400.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_iter_3400)
    inception_v3_uap_final = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/addcnn/PSPUAP_HPSR_3.0_6_10_inception_v3_dataset=imagenet_p_rate=0.2_seed=126_prior=hybrid_True.npy',
        device)
    assert inception_v3_uap_final.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_final)
    inception_v3_uap_ori_iter_200 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP/addcnn/PSP_UAP_ORI_inception_v3_jigsaw_checkpoint_delta_iter_200.npy',
        device)
    assert inception_v3_uap_ori_iter_200.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_ori_iter_200)
    inception_v3_uap_ori_iter_400 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP/addcnn/PSP_UAP_ORI_inception_v3_jigsaw_checkpoint_delta_iter_400.npy',
        device)
    assert inception_v3_uap_ori_iter_400.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_ori_iter_400)
    inception_v3_uap_ori_iter_800 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP/addcnn/PSP_UAP_ORI_inception_v3_jigsaw_checkpoint_delta_iter_800.npy',
        device)
    assert inception_v3_uap_ori_iter_800.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_ori_iter_800)
    inception_v3_uap_ori_iter_1800 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP/addcnn/PSP_UAP_ORI_inception_v3_jigsaw_checkpoint_delta_iter_1800.npy',
        device)
    assert inception_v3_uap_ori_iter_1800.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_ori_iter_1800)
    inception_v3_uap_ori_iter_3400 = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP/addcnn/PSP_UAP_ORI_inception_v3_jigsaw_checkpoint_delta_iter_3400.npy',
        device)
    assert inception_v3_uap_ori_iter_3400.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_ori_iter_3400)
    inception_v3_uap_ori_final = get_uap(
        '/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/addcnn/PSPUAP_ORI_3.0_6_10_inception_v3_dataset=imagenet_p_rate=0.2_seed=126_prior=jigsaw_True.npy',
        device)
    assert inception_v3_uap_ori_final.shape == (1, 3, 299, 299), "UAP must be of shape 1x3x299x299"
    plot(inception_v3_uap_ori_final)

# 只有在运行该脚本时才会执行 main()
if __name__ == '__main__':
    main()


