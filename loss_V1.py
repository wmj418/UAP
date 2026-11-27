import torch.nn as nn
import torch.nn.functional
import torch.storage
from tqdm import tqdm

from skimage import filters
from skimage.morphology import disk
from semantic_aug import *
from torchvision.models.inception import InceptionOutputs
debug = False

# def get_conv_layers(model):
#     '''
#     Get all the convolution layers in the network.
#     '''
#     return [module for module in model.modules() if type(module) == nn.Conv2d]
def get_conv_layers(model):
    '''
    Get all the convolution layers in the network.
    Returns: List of nn.Conv2d modules.
    '''
    conv_layers = []

    def recurse(module):
        for _, child in module.named_children():
            if isinstance(child, nn.Conv2d):
                conv_layers.append(child)
            else:
                recurse(child)

    recurse(model)
    return conv_layers


def l2_layer_loss(model, delta, args, device):
    '''
    Compute the loss of TRM
    '''
    loss = torch.tensor(0.)
    activations = []
    p_activations = []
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
    model(delta)

    for handle in remove_handles:
        handle.remove()

    if args.p_active == True:
        truncate = int(len(activations) * args.p_rate)
        if truncate <= 0 and args.p_rate != 0.0:
            truncate += 1

        for i in range(truncate):
            ac_tensor = activations[i].reshape(-1)
            ac_tensor = torch.where(ac_tensor > 0, ac_tensor, torch.zeros_like(ac_tensor))
            p_activations.append(ac_tensor)


    else:
        for i in range(len(activations)):
            activations[i] = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(
                device)
    if args.p_active == True:
        p_loss = sum(
            list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), p_activations)))
        loss = -p_loss
        return loss

    else:
        loss = -sum(
            list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), activations)))

        return loss

def l2_layer_loss_weight(model, delta, semantic_prior, args,num_copies, device):
    '''
    Compute the loss of TRM
    '''
    loss = torch.tensor(0.)
    activations = []
    p_activations = []
    remove_handles = []
    T = args.temper

    with torch.no_grad():
        output_semantic = model(semantic_prior)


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
    output_delta = model(delta)

    weights = kd_loss(output_delta, output_semantic, T=args.temper)

    weights = 1/weights
    weights = torch.sqrt(weights)

    weights = weights.squeeze(-1)

    for handle in remove_handles:
        handle.remove()

    if args.p_active == True:
        truncate = int(len(activations)* args.p_rate)
        if truncate <=0 and args.p_rate != 0.0:
            truncate += 1


        for i in range(truncate):
            layer_activations = activations[i]
            ac_tensor = layer_activations.view(-1)
            ac_tensor = torch.where(ac_tensor > 0, ac_tensor, torch.zeros_like(ac_tensor))
            ac_tensor = layer_activations.view(num_copies*args.prior_batch, -1)
            weighted_activations = ac_tensor * weights.detach().view(num_copies*args.prior_batch, 1)
            weighted_activations = weighted_activations.view(-1)
            p_activations.append(weighted_activations)


    else:
        for i in range(len(activations)):
            activations[i] = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(device)

    if args.p_active == True:
        p_loss = sum(list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2+ 1e-9), p_activations)))
        loss = -p_loss

        return loss

    else:
        loss = -sum(list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), activations)))

        return loss
def l2_layer_loss_weight_curriculum(model, delta, semantic_prior, args, num_copies, device,iter_num):
    '''
    Compute the loss of TRM with curriculum-weighted KL divergence
    '''
    loss = torch.tensor(0.).to(device)
    activations = []
    p_activations = []
    remove_handles = []
    T = args.temper

    with torch.no_grad():
        output_semantic = model(semantic_prior)

    def activation_recorder_hook(self, input, output):
        activations.append(output)
        return None

    for conv_layer in get_conv_layers(model):
        handle = conv_layer.register_forward_hook(activation_recorder_hook)
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()
    output_delta = model(delta)

    kl_divs = kd_loss(output_delta, output_semantic, T=T).squeeze(-1)
    mu = kl_divs.mean()
    slope = args.curriculum_slope if hasattr(args, 'curriculum_slope') else 1.0

    max_iters = args.max_iters if hasattr(args, 'max_iters') else 10000
    # progress_speed = 5.0 alexnet
    # progress_speed = 10.0 alexnet vgg16
    # progress_speed = 1 vgg19不行
    progress_speed = 5
    progress = min(iter_num * progress_speed / max_iters, 1.0)

    weights_high_KL = torch.sigmoid((kl_divs - mu) * slope)  # 初期关注KL大样本
    weights_low_KL = 1 - weights_high_KL  # 后期关注KL小样本
    weights = (1 - progress) * weights_high_KL + progress * weights_low_KL

    # === hook 清除 ===
    for handle in remove_handles:
        handle.remove()

    # === 激活处理 ===
    if args.p_active:
        truncate = int(len(activations) * args.p_rate)
        if truncate <= 0 and args.p_rate != 0.0:
            truncate += 1

        for i in range(truncate):
            layer_activations = activations[i]
            ac_tensor = torch.where(layer_activations > 0, layer_activations, torch.zeros_like(layer_activations))
            ac_tensor = ac_tensor.view(num_copies * args.prior_batch, -1)
            weighted_activations = ac_tensor * weights.detach().view(-1, 1)
            weighted_activations = weighted_activations.view(-1)
            p_activations.append(weighted_activations)

        p_loss = sum([torch.log(torch.sum(a ** 2) / 2 + 1e-9) for a in p_activations])
        loss = -p_loss
        return loss

    else:
        for i in range(len(activations)):
            activations[i] = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(device)

        loss = -sum([torch.log(torch.sum(a ** 2) / 2 + 1e-9) for a in activations])
        return loss


def kd_loss(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    log_s = torch.log_softmax(student / T, dim=-1)
    soft_t = torch.softmax(teacher / T, dim=-1)
    loss = torch.nn.functional.kl_div(log_s, soft_t, reduction='none')*(T**2)
    loss = loss.sum(dim=-1, keepdim=True)
    return loss


def ac_loss(student, teacher, T):
    """
       计算干净伪样本 student 和扰动伪样本 teacher 之间的 KL 蒸馏损失，并进行归一化，
       使不同类型样本的 loss 在同一尺度方便比较。

       Args:
           student: Tensor [B, C]，干净伪样本的 logits 输出
           teacher: Tensor [B, C]，扰动伪样本的 logits 输出
           T: float，温度系数

       Returns:
           scalar Tensor，归一化后的 KL loss，越大表示扰动效果越强
       """
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits

    # 计算 KL 散度
    log_s = torch.log_softmax(student / T, dim=-1)
    soft_t = torch.softmax(teacher / T, dim=-1)
    kl_elementwise = torch.nn.functional.kl_div(log_s, soft_t, reduction='none') * (T ** 2)
    kl_loss = kl_elementwise.sum(dim=-1)  # shape [B]
    # 取 batch 平均
    mean_kl = kl_loss.mean()
    # 归一化：以自身均值作为尺度，避免除零
    scale = mean_kl.detach() + 1e-6
    normalized_kl = mean_kl / scale

    return normalized_kl


def get_fooling_rate(model, delta, data_loader, device):
    """
    Computes the fooling rate of the UAP on the dataset.
    """
    flipped = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Calculating Fooling Rate"):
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

    return flipped / total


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
        if args.prior == 'gauss' or args.prior == 'hybrid':
            im = make_some_noise_gauss(args.std,args.delta_size)
        else:
            return None
        prior = img_preprocess(im = im,size=args.delta_size,augment=True, model_name=args.surrogate_model)
        prior = np.moveaxis(prior, -1, 1)/255
        prior = torch.Tensor(prior)
        if i == 0:
            prior_batch = prior
        else:
            prior_batch = torch.cat([prior_batch, prior], dim=0)


    return prior_batch
def get_perlin_prior(args):
    '''
    使用 Perlin 噪声生成模拟图像 batch
    '''
    for i in range(args.prior_batch):
        if args.prior == 'perlin' or args.prior == 'hybrid':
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
def get_jigsaw(img,args,min=0,max=256,filter=False):
    img_shape = torch.zeros_like(img.cpu().detach()).squeeze(0)
    img_batch = torch.zeros_like(img.cpu().detach()).squeeze(0)

    for j in range(args.prior_batch):
        if args.surrogate_model == 'googlenet' or 'inception_v3':
            ximg = shuffle(img_shape, args.fre+2, args.fre, min,max)
        else:
            ximg = shuffle(img_shape, args.fre, args.fre,min,max)

        if filter == True:
            ximg = ximg.numpy()
            for i in range(len(ximg)):
                ximg[i] = filters.median(ximg[i], disk(5))
            ximg = torch.Tensor(ximg)
        ximg = ximg.unsqueeze(0)
        ximg = ximg / 255
        if j == 0:
            img_batch = ximg
        else:
            img_batch = torch.cat([img_batch, ximg], dim=0)
    return img_batch