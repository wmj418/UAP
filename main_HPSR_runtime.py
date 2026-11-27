#!/usr/bin/env python3
import argparse
import random
import torch
import numpy as np
import os
import time
import datetime
from torchvision import models
import torch.nn.functional as F
from functions import validate_arguments, prepare_for_model, get_uap
from PSP_UAP_HPSR import psp_uap

# ===============================
# TorchHub 路径
# ===============================
download_path = '/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'
torch.hub.set_dir(download_path)

# ===============================
# 统一日志文件路径
# ===============================
LOG_FILE = "/mnt/experiment_data/tanzhi/UAP_DATA/Runtime/PSPUAP_HPSR/psp_uap_hpsr_runtime.log"
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='./',
                        help='Imagenet data path')
    parser.add_argument('--surrogate_model', default='googlenet',
                        help='The substitute network eg. vgg19')
    parser.add_argument('--target_model', default='vgg16',
                        help='The target model eg. vgg19')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='The batch size to use for testing')
    parser.add_argument('--patience_interval', type=int, default=5,
                        help='The number of iterations to wait to verify convergence')
    parser.add_argument('--val_dataset_name', default='imagenet', choices=['imagenet'],
                        help='The dataset to be used as test')

    parser.add_argument('--p_active', action="store_true",
                        help='maximize the positive activation the conv layer')
    parser.add_argument('--p_rate', default=0.65, type=float,
                        help='positive proportion of conv layer used')

    parser.add_argument('--semantic_prior', action='store_true',
                        help='using pseudo-semantic prior')
    parser.add_argument('--input_transform', action='store_true',
                        help='using input transformation')

    parser.add_argument('--angle', default=6, type=float,
                        help='value of the angle')
    parser.add_argument('--scale_t_low', default=0.8, type=float,
                        help='minimum value of scaling factor')
    parser.add_argument('--scale_t_high', default=4, type=float,
                        help='maximum value of scaling factor')
    parser.add_argument('--shuffle_block', default=2, type=int,
                        help='the number of blocks for shuffling')
    parser.add_argument('--temper', default=0.7, type=float,
                        help='temperature parameter')
    parser.add_argument('--num_copies', default=10, type=int,
                        help='the number of semantic samples')
    parser.add_argument('--re_weight', action="store_true",
                        help='chose sample rewighting')
    parser.add_argument('--additional_cnn', action="store_true",
                        help='chose additional_cnn models')

    parser.add_argument('--seed', default=126, type=int,
                        help='random seed')
    parser.add_argument('--epsilon', default=10 / 255, type=float,
                        help='the infinite norm limitation of UAP')
    parser.add_argument('--delta_size', default=224, type=int,
                        help='the size of delta')
    parser.add_argument('--uap_lr', default=0.1, type=float,
                        help='the leraning rate of UAP')
    parser.add_argument('--device', default='cuda:0', type=str,
                        help='the leraning rate of UAP')
    parser.add_argument('--prior', default='gauss', choices=['gauss', 'jigsaw', 'None', 'perlin', 'hybrid'], type=str,
                        help='the range prior of perturbations')
    parser.add_argument('--prior_batch', default=1, type=int,
                        help='the batch size of prior')
    parser.add_argument('--std', default=10, type=int,
                        help='initialize the standard deviation of gaussian noise')
    parser.add_argument('--fre', default=1, type=int,
                        help='initialize the frequency of jigsaw image')
    parser.add_argument('--uap_path', default=None, type=str,
                        help='the path of UAP')
    parser.add_argument('--gauss_weight', default=1, type=float,
                        help=('the weight of gaussian noise'))
    parser.add_argument('--softmax_temp', default=1, type=float,
                        help=('the temperature parameter of softmax'))
    parser.add_argument('--gauss_t0', default=400, type=int,
                        help='the threshold to adjust the increasing rate of standard deviation(gauss)')
    parser.add_argument('--gauss_gamma', default=10, type=int,
                        help='the step size(gauss)')
    parser.add_argument('--jigsaw_t0', default=600, type=int,
                        help='the threshold to adjust the increasing rate of standard deviation(jigsaw)')
    parser.add_argument('--jigsaw_gamma', default=1, type=int,
                        help='the step size(jigsaw)')
    parser.add_argument('--jigsaw_end_iter', default=4200, type=int,
                        help='the iterations which stop the increment of frequency(jigsaw)')
    parser.add_argument('--stage', default='First', choices=['First', 'Second', 'Third', 'Fourth', 'Fifth'], type=str,
                        help='the stage')
    parser.add_argument('--neighbor_step', default=0.1, type=float,
                        help='step size for updates along the neighboring perturbation')
    parser.add_argument('--alpha', default=1, type=float,
                        help='weighting factor to balance the main loss and the regularization term')
    parser.add_argument('--sharpness', default=1, type=float,
                        help='hyperparameter controlling the sharpness of adaptive weight allocation among prior groups')
    args = parser.parse_args()

    # ===============================
    # 设置随机种子
    # ===============================
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ===============================
    # 检查模型
    # ===============================
    validate_arguments(args.surrogate_model)
    model = prepare_for_model(args, args.surrogate_model, device, initialize=True)

    # ===============================
    # 输出文件
    # ===============================
    filename = f"/mnt/experiment_data/tanzhi/UAP_DATA/Runtime/PSPUAP_HPSR/PSPUAP_HPSR_{args.surrogate_model}_{args.prior}_eps={args.epsilon}.npy"
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    print("Start training UAP...")

    # ===============================
    # 🔹 训练计时
    # ===============================
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_start = time.time()

    if args.uap_path is None:
        uap = psp_uap(model, args, device, prior=args.prior)
    else:
        uap = get_uap(args.uap_path, device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_end = time.time()
    train_time = train_end - train_start
    print(f"Training time: {train_time:.2f} seconds")

    # ===============================
    # 💾 保存计时
    # ===============================
    save_start = time.time()
    np.save(filename, uap.detach().cpu().numpy())
    save_end = time.time()
    save_time = save_end - save_start
    print(f"Saving time: {save_time:.2f} seconds")
    print(f"UAP saved to {filename}")

    # ===============================
    # 📝 写入统一日志
    # ===============================
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, 'a') as f:
        f.write(f"===== {now} =====\n")
        f.write(f"Model: {args.surrogate_model}, Prior: {args.prior}, Epsilon: {args.epsilon}, Seed: {args.seed}\n")
        f.write(f"Training time: {train_time:.4f} seconds\n")
        f.write(f"Saving time: {save_time:.4f} seconds\n")
        f.write(f"Total time: {train_time + save_time:.4f} seconds\n")
        f.write("-" * 50 + "\n\n")

    print("Only training finished. Skip evaluation.")

if __name__ == '__main__':
    main()