import copy

import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import noise
from torchvision.models import InceptionOutputs
from tqdm import tqdm
import json
from torchvision import datasets
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
import matplotlib.pyplot as plt
from functions import *
from skimage import filters
from skimage.morphology import disk
from strategy_V1 import *
import torch.nn.functional as F
import collections
import pandas as pd
debug = False
import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import numpy as np
def plot_final_class_distribution(class_distribution_history, iter_num, save_dir=None):
    """
    堆叠柱状图：Gauss / Jigsaw / Perlin
    - 只显示出现过的类别
    - 横向长条
    - 数量显示在柱子最右端
    - 不显示0
    - y轴高度自适应防止标签重叠
    """

    # 所有先验的类别合集，只保留出现过的
    all_classes = set()
    for prior_name in ["gauss", "jigsaw", "perlin"]:
        counter = class_distribution_history[prior_name]
        all_classes.update(cls for cls, cnt in counter.items() if cnt > 0)
    all_classes = sorted(all_classes)

    if not all_classes:
        print(f"No classes with counts at iter {iter_num}.")
        return

    # 初始化每个先验的 counts
    gauss_counts = np.array([class_distribution_history["gauss"].get(cls, 0) for cls in all_classes])
    jigsaw_counts = np.array([class_distribution_history["jigsaw"].get(cls, 0) for cls in all_classes])
    perlin_counts = np.array([class_distribution_history["perlin"].get(cls, 0) for cls in all_classes])

    y = np.arange(len(all_classes))

    # 自适应高度：每个类别分配0.5英寸高度，最少8英寸
    height_per_class = 0.5
    fig_height = max(8, len(all_classes) * height_per_class)
    plt.figure(figsize=(14, fig_height))

    # 堆叠柱状图
    plt.barh(y, gauss_counts, color='#6baed6', label='Gauss')
    plt.barh(y, jigsaw_counts, left=gauss_counts, color='#fd8d3c', label='Jigsaw')
    left_sum = gauss_counts + jigsaw_counts
    plt.barh(y, perlin_counts, left=left_sum, color='#74c476', label='Perlin')

    # 美化
    plt.yticks(y, all_classes, fontsize=10)
    plt.xlabel("Sample Count", fontsize=12)
    plt.ylabel("Class ID", fontsize=12)
    plt.title(f"Class Distribution (iter={iter_num})", fontsize=14)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.legend(fontsize=10)

    # 显示总数量
    total_counts = gauss_counts + jigsaw_counts + perlin_counts
    max_total = max(total_counts) if len(total_counts) > 0 else 1
    for i, total in enumerate(total_counts):
        if total > 0:
            plt.text(total + max_total*0.01, i, str(total), va='center', ha='left', fontsize=9, fontweight='bold', color='black')

    plt.tight_layout()

    if save_dir is not None:
        plt.savefig(f"{save_dir}/class_distribution_iter{iter_num}.png", dpi=200)
    plt.show()


    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"class_dist_iter{iter_num}.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[Iter {iter_num}] 三个先验分布图已保存到 {save_path}")
        plt.close()
    else:
        plt.show()
def make_perlin_noise(height, width, scale=50, octaves=6, persistence=0.5, lacunarity=2.0):
    '''生成单张柏林噪声图像'''
    base_seed = random.randint(0, 10000)
    noise_img = np.zeros((height, width), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            noise_val = noise.pnoise2(i / scale, j / scale,
                                      octaves=octaves,
                                      persistence=persistence,
                                      lacunarity=lacunarity,
                                      repeatx=width,
                                      repeaty=height,
                                      base=base_seed)
            noise_img[i][j] = noise_val
    # 归一化到 0~255
    noise_img = (noise_img - noise_img.min()) / (noise_img.max() - noise_img.min())
    noise_img = (noise_img * 255).astype(np.uint8)
    return np.stack([noise_img] * 3, axis=-1)  # 转为3通道
def get_conv_layers(model):
    '''
    Get all the convolution layers in the network.
    '''
    return [module for module in model.modules() if type(module) == nn.Conv2d]


def l2_layer_loss(model, delta,args,device):
    '''
    Compute the loss of TRM
    '''
    loss = torch.tensor(0., device=device)
    activations = []
    p_activations = []
    deactivations = []
    remove_handles = []

    def check_zero(tensor):
        if tensor.equal(torch.zeros_like(tensor)):
            return False
        else:
            return True
    def activation_recorder_hook(self, input, output):
        activations.append(output)
        return None

    for conv_layer in get_conv_layers(model):
        handle = conv_layer.register_forward_hook(activation_recorder_hook)
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()
    delta = delta.to(device)
    model(delta)

    # unregister hook so activation tensors have no references
    for handle in remove_handles:
        handle.remove()

    #calculation of truncated positive activation
    if args.p_active == True:
        # calculate the number of retained layers
        truncate = int(len(activations)* args.p_rate)
        if truncate <=0 and args.p_rate != 0.0:
            #avoid the zero of the number of the retained layer, i.e. truncated>=1
            truncate += 1
        for i in range(truncate):
            ac_tensor = activations[i].view(-1)
            # activate the positve value like Relu
            ac_tensor = torch.where(ac_tensor > 0, ac_tensor, torch.zeros_like(ac_tensor))
            p_activations.append(ac_tensor)

        truncate = int(len(activations)* args.n_rate)

        #calculation of truncated negative activation
        if truncate <=0 and args.n_rate != 0.0:
            truncate += 1
        for i in range(truncate):
            ac_tensor = activations[i].view(-1)
            # activate the negative value contrary to Relu
            ac_tensor = torch.where(ac_tensor < 0, ac_tensor, torch.zeros_like(ac_tensor))
            deactivations.append(ac_tensor)

    else:
        # maximize the positive activation of all layers
        for i in range(len(activations)):
            activations[i] = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(device)

    #calculate the loss by truncated ratio maximization problem
    if args.p_active == True:
        #add a tiny decement(1e-9) to avoid the zero value of activations
        p_loss = sum(list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2+ 1e-9), p_activations)))
        loss = -p_loss
        n_loss = 0
        #compute the loss of the negative part
        if args.n_active == True:
            n_loss = sum(list(map(lambda deactivation: torch.log(torch.norm(deactivation,2)/2+1e-9 ), deactivations)))
            loss = args.lam * n_loss - p_loss
            # #observe the change of loss
            # if args.loss_show == True:
            #     print(f'positivie loss:{p_loss} negetive loss:{n_loss} loss:{loss}')

            return loss,p_loss,n_loss
        return loss,p_loss,n_loss

    else:
        #calculate the loss of maximizing the positive activation of all layers
        loss = -sum(list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), activations)))

        return loss,loss,0.0


def get_fooling_rate(model, delta, data_loader, device):
    """
    Computes the fooling rate of the UAP on the dataset.
    """
    flipped = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating Fooling Rate", unit="batch"):
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(normalize(images))
            _, predicted = torch.max(outputs.data, 1)

            adv_images = torch.add(delta, images).clamp(0, 1)
            adv_outputs = model(normalize(adv_images))

            _, adv_predicted = torch.max(adv_outputs.data, 1)

            total += images.size(0)
            flipped += (predicted != adv_predicted).sum().item()

    fooling_rate = flipped / total
    return round(fooling_rate, 5)  # 保留四位小数

def get_rate_of_saturation(delta, xi):
    """
    Returns the proportion of pixels in delta
    that have reached the max-norm limit xi
    """
    return np.sum(np.equal(np.abs(delta), xi)) / np.size(delta)


def get_gauss_prior(args):
    '''
    The Gaussian noise is used
    as range-prior to simulate the real image.
    '''

    for i in range(args.prior_batch):
        im = None
        if args.prior in ('gauss', 'hybrid', 'hybrid_extreme', 'hybrid_blank_direct'):
            im = make_some_noise_gauss(args.std,args.delta_size)
        # elif args.range_prior == 'uniform':
        #     im = make_some_noise_uniform(args.std,args.delta_size)
        else:
            return None
            #im = make_some_noise_uniform(args.std)
            #im = make_cifar10_noise(args.std)
        # if prior_path == None and im == None:
        #     return None
        prior = img_preprocess(im = im,size=args.delta_size,augment=True)
        prior = np.moveaxis(prior, -1, 1)/255
        prior = torch.Tensor(prior)#.unsqueeze(0)
        if i == 0:
            prior_batch = prior
        else:
            prior_batch = torch.cat([prior_batch, prior], dim=0)


    return prior_batch

def get_jigsaw(img,args,min=0,max=256,filter=False):
    img_shape = torch.zeros_like(img.cpu().detach()).squeeze(0)
    img_batch = torch.zeros_like(img.cpu().detach()).squeeze(0)

    for j in range(args.prior_batch):
        #googlenet used the set of args.fre+2 and args.fre for the jigsaw image
        if args.surrogate_model == 'googlenet':
            ximg = shuffle(img_shape, args.fre+2, args.fre, min,max)
        else:
            ximg = shuffle(img_shape, args.fre, args.fre,min,max)

        if filter == True:
            ximg = ximg.numpy()
            for i in range(len(ximg)):
                ximg[i] = filters.median(ximg[i], disk(5))
            ximg = torch.Tensor(ximg)
        ximg = ximg.unsqueeze(0)  # .to(device)
        ximg = ximg / 255
        if j == 0:
            img_batch = ximg
        else:
            img_batch = torch.cat([img_batch, ximg], dim=0)
    return img_batch

def get_perlin_prior(args):
    '''
    使用 Perlin 噪声生成模拟图像 batch
    '''
    for i in range(args.prior_batch):
        if args.prior in ('perlin', 'hybrid', 'hybrid_extreme', 'hybrid_blank_direct'):
            im = make_perlin_noise(args.delta_size, args.delta_size,
                                   scale=args.perlin_scale if hasattr(args, 'perlin_scale') else 50)
        else:
            return None

        # 图像预处理流程
        prior = img_preprocess(im=im, size=args.delta_size, augment=True, model_name=args.surrogate_model)
        prior = np.moveaxis(prior, -1, 1) / 255
        prior = torch.Tensor(prior)

        if i == 0:
            prior_batch = prior
        else:
            prior_batch = torch.cat([prior_batch, prior], dim=0)

    return prior_batch


def kd_loss(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    log_s = torch.log_softmax(student / T, dim=-1)
    soft_t = torch.softmax(teacher / T, dim=-1)
    loss = torch.nn.functional.kl_div(log_s, soft_t, reduction='none') * (T ** 2)
    loss = loss.sum(dim=-1, keepdim=True)
    return loss


def get_blank_prior(args):
    """Zero-information prior: all-black (zero) image, truly carries no signal."""
    imgs = []
    for _ in range(args.prior_batch):
        img = np.zeros((args.delta_size, args.delta_size, 3), dtype=np.uint8)
        prior = img_preprocess(img, augment=False, size=args.delta_size)
        prior = np.moveaxis(prior, -1, 1) / 255
        imgs.append(torch.Tensor(prior))
    return torch.cat(imgs, dim=0)


def truncated_ratio_maximization(model, args, device, prior=False):
    """
    Compute the UAP with the truncated ratio maximization.
    Return a single UAP tensor.
    """

    max_iter = 10000
    size = args.delta_size
    countgauss = 0
    countjigsaw = 0
    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False

    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0
    iter_num = 0

    xi_min = -args.epsilon
    xi_max = args.epsilon
    args1 = copy.deepcopy(args)
    args2 = copy.deepcopy(args)
    args3 = copy.deepcopy(args)
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    class_distribution_history = {
        "gauss": collections.Counter(),
        "jigsaw": collections.Counter(),
        "perlin": collections.Counter(),
    }

    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    prev_grad = torch.zeros_like(delta)
    optimizer = optim.Adam([delta], lr=args.uap_lr)

    val_loader, _ = get_data_loader(args.val_dataset_name,args.seed,batch_size=args.batch_size)  # ,shuffle=True
    _,test_loader =get_data_loader(args.val_dataset_name,args.seed,batch_size=args.batch_size,shuffle=True)

    for i in tqdm(range(max_iter)):
        iter_num +=1
        iter_since_last_fooling += 1
        optimizer.zero_grad()
        # Sample artifical images from gaussian or jigsaw distribtuion
        if prior != None:


            if prior == 'gauss':

                args = curriculum_strategy_gauss(iter_num,args)
                random_batch = get_gauss_prior(args=args)


            elif prior == 'jigsaw':


                if args.surrogate_model == 'resnet152':
                    args = curriculum_strategy_jigsaw_resnet152(iter_num,args)
                elif args.surrogate_model == 'googlenet':
                    args = curriculum_strategy_jigsaw_googlenet(iter_num,args)
                else:
                    args = curriculum_strategy_jigsaw(iter_num,args)


                random_batch = get_jigsaw(delta,args,filter=True)
            if prior == 'hybrid':
                # 获取两个先验
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)
                # 设置并获取拼图先验
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)

                # 设置并获取 Perlin 噪声先验
                args3 = curriculum_strategy_perlin(iter_num, args3)
                perlin_batch = get_perlin_prior(args=args3)
                if gauss_batch is not None and jigsaw_batch is not None and perlin_batch is not None:
                    # 将先验图像转到 device（不加扰动）
                    # 将所有先验图像转移到指定设备
                    gauss_prior = gauss_batch.detach().to(device)
                    jigsaw_prior = jigsaw_batch.detach().to(device)
                    perlin_prior = perlin_batch.detach().to(device)
                    # 注意这里要用 gauss_prior 等，而不是 gauss_batch
                    gauss_semantic_delta = delta + gauss_prior.detach()
                    jigsaw_semantic_delta = delta + jigsaw_prior.detach()
                    perlin_semantic_delta = delta + perlin_prior.detach()
                    # eps_list = args.neighbor_step_list
                    # if "resnet152" in args.surrogate_model.lower():
                    #     eps_list = [
                    #         random.uniform(0.0001, 0.001)
                    #         for _ in range(10)
                    #     ]
                    # else:
                    #     eps_list = [
                    #         random.uniform(0.0001, 0.001)
                    #         for _ in range(10)
                    #     ]
                    # 3. 初始化 delta_near_list
                    eps_list = args.neighbor_step_list
                    delta_near_list = []
                    for eps in eps_list:
                        delta_near_k = delta - eps * prev_grad.sign()
                        delta_near_list.append(delta_near_k)
                    # delta_near_list = []
                    #
                    # for eps in eps_list:
                    #     delta_near_k = delta - eps * prev_grad.sign()
                    #     delta_near_list.append(delta_near_k)

                    # 计算 logits 值 (kd_loss defined at module level)
                    model.eval()
                    with torch.no_grad():
                        gauss_semantic_delta_logits = model(gauss_semantic_delta)
                        gauss_semantic_priors_kd_logits = model(gauss_prior)
                        ac_gauss = kd_loss(gauss_semantic_delta_logits, gauss_semantic_priors_kd_logits, T=1)
                        jigsaw_semantic_delta_logits = model(jigsaw_semantic_delta)
                        jigsaw_semantic_priors_kd_logits = model(jigsaw_prior)
                        ac_jigsaw = kd_loss(jigsaw_semantic_delta_logits, jigsaw_semantic_priors_kd_logits, T=1)
                        perlin_semantic_delta_logits = model(perlin_semantic_delta)
                        perlin_semantic_priors_kd_logits = model(perlin_prior)
                        ac_perlin = kd_loss(perlin_semantic_delta_logits, perlin_semantic_priors_kd_logits, T=1)
                    loss_near_list = []
                    for delta_near_k in delta_near_list:
                        # ==== 1) 计算每个 near_k 的 semantic图像 ====
                        gauss_semantic_delta_near_k = delta_near_k + gauss_prior
                        jigsaw_semantic_delta_near_k = delta_near_k + jigsaw_prior
                        perlin_semantic_delta_near_k = delta_near_k + perlin_prior

                        # ==== 2) KD logits（near）====
                        with torch.no_grad():
                            gauss_semantic_delta_near_logits_k = model(gauss_semantic_delta_near_k)
                            jigsaw_semantic_delta_near_logits_k = model(jigsaw_semantic_delta_near_k)
                            perlin_semantic_delta_near_logits_k = model(perlin_semantic_delta_near_k)

                            ac_gauss_near_k = kd_loss(
                                gauss_semantic_delta_near_logits_k, gauss_semantic_priors_kd_logits, T=1)
                            ac_jigsaw_near_k = kd_loss(
                                jigsaw_semantic_delta_near_logits_k, jigsaw_semantic_priors_kd_logits, T=1)
                            ac_perlin_near_k = kd_loss(
                                perlin_semantic_delta_near_logits_k, perlin_semantic_priors_kd_logits, T=1)

                            def safe_item(x):
                                if isinstance(x, torch.Tensor):
                                    return x.mean().item()  # 聚合成标量后取 item
                                return float(x)

                            ga_near = safe_item(ac_gauss_near_k)
                            ji_near = safe_item(ac_jigsaw_near_k)
                            pe_near = safe_item(ac_perlin_near_k)
                            ac_tensor_near = torch.tensor([ga_near, ji_near, pe_near], dtype=torch.float32)
                            mean_near = ac_tensor_near.mean()
                            norm_diff_near = (ac_tensor_near - mean_near).abs()
                            sharpness = args.sharpness
                            score_near = (1 / norm_diff_near) ** sharpness
                            weights_tensor_near = score_near / score_near.sum()
                            weights_near = {
                                "gauss": weights_tensor_near[0].item(),
                                "jigsaw": weights_tensor_near[1].item(),
                                "perlin": weights_tensor_near[2].item(),
                            }
                            gauss_loss_near_k, gauss_p_loss_near_k, gauss_n_loss_near_k = l2_layer_loss(model,
                                                                                                  gauss_semantic_delta_near_k,
                                                                                                  args1, device)
                            jigsaw_loss_near_k, jigsaw_p_loss_near_k, jigsaw_n_loss_near_k = l2_layer_loss(model,
                                                                                                     jigsaw_semantic_delta_near_k,
                                                                                                     args2, device)
                            perlin_loss_near_k, perlin_p_loss_near_k, perlin_n_loss_near_k = l2_layer_loss(model,
                                                                                                     perlin_semantic_delta_near_k,
                                                                                                     args3, device)
                            # 按原权重加权
                            loss_near_k = (
                                    weights_near['gauss'] * gauss_loss_near_k +
                                    weights_near['jigsaw'] * jigsaw_loss_near_k +
                                    weights_near['perlin'] * perlin_loss_near_k
                            )

                            loss_near_list.append(loss_near_k)
                    def safe_item(x):
                        if isinstance(x, torch.Tensor):
                            return x.mean().item()  # 聚合成标量后取 item
                        return float(x)
                        # 记录激活差

                    ga = safe_item(ac_gauss)
                    ji = safe_item(ac_jigsaw)
                    pe = safe_item(ac_perlin)

                    ac_tensor = torch.tensor([ga, ji, pe], dtype=torch.float32)

                    mean = ac_tensor.mean()
                    norm_diff = (ac_tensor - mean).abs()
                    sharpness = args.sharpness
                    score = (1 / norm_diff) ** sharpness
                    weights_tensor = score / score.sum()
                    weights = {
                        "gauss": weights_tensor[0].item(),
                        "jigsaw": weights_tensor[1].item(),
                        "perlin": weights_tensor[2].item(),
                    }

                    print(weights)

                    gauss_loss,gauss_p_loss,gauss_n_loss = l2_layer_loss(model,gauss_semantic_delta,args1,device)
                    jigsaw_loss,jigsaw_p_loss,jigsaw_n_loss = l2_layer_loss(model,jigsaw_semantic_delta,args2,device)
                    perlin_loss,perlin_p_loss,perlin_n_loss = l2_layer_loss(model,perlin_semantic_delta,args3,device)
                    # loss,p_loss,n_loss= l2_layer_loss(model, example_prior,args,device)
                    loss = weights['gauss'] * gauss_loss + weights['jigsaw'] * jigsaw_loss + weights['perlin'] * perlin_loss
                    # loss.backward()
                    alpha = args.alpha

                    loss_near = torch.stack(loss_near_list).mean()
                    loss_total = loss + alpha * torch.norm((loss - loss_near), 2)

                    # loss_total = loss
                    # 打印信息
                    print(
                        f"loss_total = {loss_total.item():.6f}, loss = {loss.item():.6f}, loss_near = {loss_near.item():.6f}")
                    # 反向传播更新
                    loss_total.backward()
                    prev_grad = delta.grad.clone().detach()
                    # prev_grad = prev_grad / (prev_grad.norm() + 1e-8)
                    optimizer.step()
                    # args.loss_show = False
                    # if iter_since_last_fooling %50 == 0:
                    #     args.loss_show = True
                    # optimizer.step()

            elif prior == 'hybrid_extreme':
                # 4-prior version: Gauss + Jigsaw + Perlin + Blank (useless)
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)
                args3 = curriculum_strategy_perlin(iter_num, args3)
                perlin_batch = get_perlin_prior(args=args3)
                blank_batch = get_blank_prior(args)

                if all(x is not None for x in [gauss_batch, jigsaw_batch, perlin_batch, blank_batch]):
                    prior_list = {
                        "gauss": (gauss_batch.detach().to(device), args1),
                        "jigsaw": (jigsaw_batch.detach().to(device), args2),
                        "perlin": (perlin_batch.detach().to(device), args3),
                        "blank": (blank_batch.detach().to(device), args),
                    }

                    eps_list = args.neighbor_step_list
                    delta_near_list = [delta - eps * prev_grad.sign() for eps in eps_list]

                    # --- KD weights (no_grad) ---
                    model.eval()
                    ac_values = {}
                    with torch.no_grad():
                        for pname, (p_batch, _) in prior_list.items():
                            p_prior = p_batch.to(device)
                            sem_delta = delta + p_prior
                            ac = kd_loss(model(sem_delta), model(p_prior), T=1).mean().item()
                            ac_values[pname] = ac

                    n_priors = len(prior_list)
                    keys = list(prior_list.keys())
                    ac_tensor = torch.tensor([ac_values[k] for k in keys], dtype=torch.float32)
                    norm_diff = (ac_tensor - ac_tensor.mean()).abs()
                    score = (1.0 / norm_diff) ** args.sharpness
                    wt = (score / score.sum()).tolist()
                    weights = {k: wt[i] for i, k in enumerate(keys)}

                    # --- Losses ---
                    losses = {}
                    for pname, (p_batch, p_args) in prior_list.items():
                        sem_delta = delta + p_batch.to(device)
                        l, _, _ = l2_layer_loss(model, sem_delta, p_args, device)
                        losses[pname] = l

                    loss = sum(losses[k] * weights[k] for k in keys)

                    # --- Near losses (single neighbor_step) ---
                    delta_near_k = delta - args.neighbor_step_list[0] * prev_grad.sign()
                    losses_near = {}
                    for pname, (p_batch, p_args) in prior_list.items():
                        sem_delta_near = delta_near_k + p_batch.to(device)
                        l, _, _ = l2_layer_loss(model, sem_delta_near, p_args, device)
                        losses_near[pname] = l
                    loss_near = sum(losses_near[k] * weights[k] for k in keys)

                    alpha = args.alpha
                    loss_total = loss + alpha * torch.norm((loss - loss_near), 2)
                    print(f"loss_total={loss_total.item():.4f} loss={loss.item():.4f} loss_near={loss_near.item():.4f} wt={weights}")
                    loss_total.backward()
                    prev_grad = delta.grad.clone().detach()
                    optimizer.step()

            elif prior == 'hybrid_blank_direct':
                # 3 normal priors (weighted) + blank prior (raw loss, no weighting)
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)
                args3 = curriculum_strategy_perlin(iter_num, args3)
                perlin_batch = get_perlin_prior(args=args3)
                blank_batch = get_blank_prior(args)

                if all(x is not None for x in [gauss_batch, jigsaw_batch, perlin_batch, blank_batch]):
                    # Normal priors: KD-weighted
                    normal_list = {
                        "gauss": (gauss_batch.detach().to(device), args1),
                        "jigsaw": (jigsaw_batch.detach().to(device), args2),
                        "perlin": (perlin_batch.detach().to(device), args3),
                    }
                    model.eval()
                    ac_values = {}
                    with torch.no_grad():
                        for pname, (p_batch, _) in normal_list.items():
                            p_prior = p_batch.to(device)
                            sem_delta = delta + p_prior
                            ac = kd_loss(model(sem_delta), model(p_prior), T=1).mean().item()
                            ac_values[pname] = ac

                    keys = list(normal_list.keys())
                    ac_tensor = torch.tensor([ac_values[k] for k in keys], dtype=torch.float32)
                    norm_diff = (ac_tensor - ac_tensor.mean()).abs()
                    score = (1.0 / norm_diff) ** args.sharpness
                    wt = (score / score.sum()).tolist()
                    weights = {k: wt[i] for i, k in enumerate(keys)}

                    # Weighted losses for normal priors
                    losses = {}
                    for pname, (p_batch, p_args) in normal_list.items():
                        sem_delta = delta + p_batch.to(device)
                        l, _, _ = l2_layer_loss(model, sem_delta, p_args, device)
                        losses[pname] = l
                    loss = sum(losses[k] * weights[k] for k in keys)

                    # Blank prior: raw loss directly added (NO weighting)
                    blank_sem_delta = delta + blank_batch.detach().to(device)
                    blank_loss, _, _ = l2_layer_loss(model, blank_sem_delta, args, device)
                    loss = loss + blank_loss

                    # Near losses (same treatment)
                    delta_near_k = delta - args.neighbor_step_list[0] * prev_grad.sign()
                    losses_near = {}
                    for pname, (p_batch, p_args) in normal_list.items():
                        sem_delta_near = delta_near_k + p_batch.to(device)
                        l, _, _ = l2_layer_loss(model, sem_delta_near, p_args, device)
                        losses_near[pname] = l
                    loss_near = sum(losses_near[k] * weights[k] for k in keys)
                    blank_sem_delta_near = delta_near_k + blank_batch.detach().to(device)
                    blank_loss_near, _, _ = l2_layer_loss(model, blank_sem_delta_near, args, device)
                    loss_near = loss_near + blank_loss_near

                    loss_total = loss + args.alpha * torch.norm(loss - loss_near, 2)
                    print(f"loss_total={loss_total.item():.4f} loss={loss.item():.4f} loss_near={loss_near.item():.4f} "
                          f"blank_loss={blank_loss.item():.4f} wt={weights}")
                    loss_total.backward()
                    prev_grad = delta.grad.clone().detach()
                    optimizer.step()

        # Clip the UAP to satisfy the restrain of the infinite norm
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        # Compute rate of saturation on a clamped UAP
        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)
        # if i % 200 == 0 and i > 0:
        #     np.save(
        #         f'/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/iter_UAP/Point_List/random/10_points/TRMUAP_HPSR_{args.surrogate_model}_{args.prior}checkpoint_delta_iter_{i}.npy',
        #         delta.cpu().detach().numpy())
        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True

        # fooling rate is measured every 200 iterations if saturation threshold is crossed/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/Alexnet/Result/Fifth/TRM_UAP_HPSR_alexnet_dataset=imagenet_p_rate=1.0_n_rate=0.2_seed=123_lambda=1.0_prior=hybrid.
        # otherwise, fooling rate is measured every 400 iterations
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0

            print("\nGetting latest fooling rate...")

            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta,xi_min,xi_max), val_loader, device)
            print(f"\nLatest fooling rate: {current_fooling_rate}")
            target_model = prepare_for_model(args, args.target_model, device, initialize=False)
            test_fooling_rate = get_fooling_rate( target_model, torch.clamp(delta,xi_min,xi_max), test_loader, device,)
            print(f"\ntest fooling rate: {test_fooling_rate}")
            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                #best_uap = delta
            else:
                iter_since_last_best += 1

            # if the best fooling rate has not been overcome after patience_interval iterations
            # then training is considered complete
            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            #if the UAP is saturated, then compress it
            if iter_since_last_best < args.patience_interval-1:
                with torch.no_grad():
                    delta.data = delta.data/2
            else:
                with torch.no_grad():
                    delta.data = delta.data*0.8
            sat_should_rescale = False
    return delta
