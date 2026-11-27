import argparse
import time
import random
from torchvision import models
import torch
import numpy as np
import os
import torch.nn.functional as F
import datetime
from functions import validate_arguments, prepare_for_model, get_data_loader, get_uap
from PSP_UAP import psp_uap, get_fooling_rate

download_path = '/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'
torch.hub.set_dir(download_path)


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

    parser.add_argument('--prior', default='gauss', choices=['gauss', 'jigsaw','perlin','None'], type=str,
                        help='the range prior of perturbations')
    parser.add_argument('--prior_batch', default=1, type=int,
                        help='the batch size of prior')
    parser.add_argument('--std', default=10, type=int,
                        help='initialize the standard deviation of gaussian noise')
    parser.add_argument('--fre', default=1, type=int,
                        help='initialize the frequency of jigsaw image')
    parser.add_argument('--uap_path', default=None, type=str,
                        help='the path of UAP')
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
    parser.add_argument('--stage', default='First', choices=['First', 'Second','Third','Fourth','Fifth'], type=str,
                        help='the stage')

    args = parser.parse_args()

    # ===== 检查模型 =====
    validate_arguments(args.surrogate_model)

    # ===== 目标模型 =====
    if args.additional_cnn:
        target_models = [
            models.resnet50, models.densenet121,
            models.mobilenet_v3_large, models.inception_v3,
            models.efficientnet_b2, models.regnet_y_8gf
        ]
    else:
        target_models = [
            models.alexnet, models.vgg16,
            models.vgg19, models.resnet152,
            models.googlenet
        ]

    # ===== 随机种子 =====
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ===== 加载模型 =====
    model = prepare_for_model(args, args.surrogate_model, device, initialize=True)

    # ===== 文件路径 =====

    # ===== 文件路径 =====
    filename = f"/mnt/experiment_data/tanzhi/UAP_DATA/Runtime/PSP_UAP_ORI_{args.surrogate_model}_{args.prior}_eps={args.epsilon}.npy"
    dir_path = os.path.dirname(filename)
    if dir_path != "":
        os.makedirs(dir_path, exist_ok=True)

    # =====================================================
    # 🚀 训练 UAP + 精确计时
    # =====================================================
    print("Start training UAP...")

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

    # =====================================================
    # 💾 保存 UAP + 计时
    # =====================================================
    save_start = time.time()

    uap_np = uap.detach().cpu().numpy()  # ✅ 避免重复调用
    np.save(filename, uap_np)

    save_end = time.time()
    save_time = save_end - save_start

    print(f"Saving time: {save_time:.2f} seconds")
    print(f"UAP saved to {filename}")

    # =====================================================
    # 📝 写日志（统一日志文件）
    # =====================================================
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ✅ 统一日志目录
    log_dir = "/mnt/experiment_data/tanzhi/UAP_DATA/Runtime/logs"

    # ✅ 防止目录不存在
    os.makedirs(log_dir, exist_ok=True)

    # ✅ 统一日志文件（关键）
    log_file_path = os.path.join(log_dir, "psp_uap_runtime.log")

    with open(log_file_path, 'a') as f:
        f.write(f"===== {now} =====\n")
        f.write(f"Model: {args.surrogate_model}, Prior: {args.prior}, Eps: {args.epsilon}, Seed: {args.seed}\n")

        f.write(f"Training time: {train_time:.4f} seconds\n")
        f.write(f"Saving time: {save_time:.4f} seconds\n")
        f.write(f"Total time: {train_time + save_time:.4f} seconds\n")

        f.write("-" * 50 + "\n\n")
    print('Finish')


if __name__ == '__main__':
    main()