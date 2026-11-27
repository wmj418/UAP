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
    model.eval()  # 固定 BN/Dropout，确保前向确定性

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


def l2_layer_loss_weight(model, delta, semantic_prior, args, num_copies, device):
    '''
    Compute the loss of TRM
    '''
    model.eval()  # 固定 BN/Dropout，确保前向确定性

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

    weights = 1 / weights
    weights = torch.sqrt(weights)

    weights = weights.squeeze(-1)

    for handle in remove_handles:
        handle.remove()

    if args.p_active == True:
        truncate = int(len(activations) * args.p_rate)
        if truncate <= 0 and args.p_rate != 0.0:
            truncate += 1

        for i in range(truncate):
            layer_activations = activations[i]
            ac_tensor = layer_activations.reshape(num_copies * args.prior_batch, -1)
            weighted_activations = ac_tensor * weights.detach().view(num_copies * args.prior_batch, 1)
            # weighted_activations = ac_tensor
            weighted_activations = weighted_activations.view(-1)
            p_activations.append(weighted_activations)


    else:
        for i in range(len(activations)):
            activations[i] = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(
                device)

    if args.p_active == True:
        p_loss = sum(
            list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), p_activations)))
        # p_loss_diff = sum(
        #     list(map(lambda activation: torch.log(
        #         torch.norm((activation - torch.mean(activation)), 2) / (torch.std(activation) + 1e-9) + 1e-9),
        #              p_activations)))
        # lambda_diff = 0.1
        # loss = -p_loss + lambda_diff * p_loss_diff
        loss = -p_loss
        return loss

    else:
        loss = -sum(
            list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), activations)))

        return loss

def l2_layer_loss_mlp(model, delta, args, device, vit_layers=None):
    """
    Compute TRM loss for ViT by recording MLP layer activations.
    delta: [B, C, H, W] perturbation
    vit_layers: list of block indices to hook, default all
    """
    delta = delta.to(device)
    loss = torch.tensor(0., device=device)
    activations = []
    p_activations = []

    if vit_layers is None:
        vit_layers = list(range(len(model.blocks)))  # 默认抓所有 Transformer block

    # hook MLP 输出
    def activation_hook(module, input, output):
        # output: [B, N, D]
        activations.append(output.reshape(output.size(0), -1))  # Flatten token & dim
        return None

    handles = []
    for i, blk in enumerate(model.blocks):
        if i in vit_layers:
            handle = blk.mlp.register_forward_hook(activation_hook)
            handles.append(handle)

    model.eval()
    model.zero_grad()
    _ = model(delta)

    for h in handles:
        h.remove()

    # 处理 activations
    if args.p_active:
        truncate = int(len(activations) * args.p_rate)
        truncate = max(truncate, 1) if args.p_rate != 0 else 0
        for i in range(truncate):
            ac = torch.relu(activations[i])
            p_activations.append(ac.reshape(-1))
        p_loss = sum([torch.log(torch.sum(act**2)/2 + 1e-9) for act in p_activations])
        loss = -p_loss
    else:
        for i in range(len(activations)):
            activations[i] = torch.relu(activations[i])
        loss = -sum([torch.log(torch.sum(act**2)/2 + 1e-9) for act in activations])

    return loss
def l2_layer_loss_weight_mlp(model, delta, semantic_prior, args, num_copies, device, vit_layers=None):
    """
    Weighted TRM loss for ViT MLP layers.
    delta: perturbation
    semantic_prior: prior image for KD weighting
    """
    delta = delta.to(device)
    semantic_prior = semantic_prior.to(device)
    loss = torch.tensor(0., device=device)
    activations = []
    p_activations = []

    if vit_layers is None:
        vit_layers = list(range(len(model.blocks)))

    with torch.no_grad():
        output_semantic = model(semantic_prior)

    # hook MLP outputs
    def activation_hook(module, input, output):
        activations.append(output.reshape(output.size(0), -1))
        return None

    handles = []
    for i, blk in enumerate(model.blocks):
        if i in vit_layers:
            handle = blk.mlp.register_forward_hook(activation_hook)
            handles.append(handle)

    model.eval()
    model.zero_grad()
    output_delta = model(delta)

    # KD 权重
    weights = kd_loss(output_delta, output_semantic, T=args.temper)
    weights = torch.sqrt(1 / (weights + 1e-9)).squeeze(-1)

    for h in handles:
        h.remove()

    # 处理 activations
    if args.p_active:
        truncate = int(len(activations) * args.p_rate)
        truncate = max(truncate, 1) if args.p_rate != 0 else 0
        for i in range(truncate):
            layer_acts = activations[i]
            w = weights.detach().view(-1,1).expand_as(layer_acts)
            weighted_acts = layer_acts * w
            p_activations.append(weighted_acts.reshape(-1))
        p_loss = sum([torch.log(torch.sum(act**2)/2 + 1e-9) for act in p_activations])
        loss = -p_loss
    else:
        for i in range(len(activations)):
            activations[i] = torch.relu(activations[i])
        loss = -sum([torch.log(torch.sum(act**2)/2 + 1e-9) for act in activations])

    return loss
# def l2_layer_loss_weight(model, delta, semantic_prior, args, num_copies, device):
#     """
#     Compute TRM loss with internal class imbalance reweighting.
#     Each sample’s loss is multiplied by the inverse of its class frequency
#     inferred from semantic_prior predictions.
#     """
#     loss = torch.tensor(0., device=device)
#     activations, p_activations, remove_handles = [], [], []
#     T = args.temper
#
#     # ===== 1️⃣ 计算 semantic_prior 对应的类别输出（不带梯度）=====
#     with torch.no_grad():
#         output_semantic = model(semantic_prior)  # [N, num_classes]
#         # 取每个样本的预测类别
#         pred_labels = torch.argmax(output_semantic, dim=1)  # [N]
#         # 统计类别样本数
#         unique, counts = torch.unique(pred_labels, return_counts=True)
#         class_counts = {int(k.item()): int(v.item()) for k, v in zip(unique, counts)}
#
#     # ===== 2️⃣ 注册激活钩子 =====
#     def activation_recorder_hook(self, input, output):
#         activations.append(output)
#         return None
#
#     for conv_layer in get_conv_layers(model):
#         handle = conv_layer.register_forward_hook(activation_recorder_hook)
#         remove_handles.append(handle)
#
#     # ===== 3️⃣ Forward pass with delta =====
#     model.eval()
#     model.zero_grad()
#     output_delta = model(delta)
#
#     # ===== 4️⃣ 计算KD权重 =====
#     weights = kd_loss(output_delta, output_semantic, T=T)
#     weights = torch.sqrt(1 / (weights + 1e-9)).squeeze(-1)
#
#     # ===== 5️⃣ 类别不平衡权重：按 semantic_prior 内部类别统计倒数 =====
#     beta_class = getattr(args, "beta_class", 1/4)  # 调节尾部放大强度，默认=1
#     inv_class_weights = torch.zeros_like(weights)
#     for i, label in enumerate(pred_labels):
#         count = class_counts.get(int(label.item()), 1)
#         inv_class_weights[i] = (1.0 / (count + 1e-6)) ** beta_class
#
#     # 归一化（防止整体尺度飘）
#     inv_class_weights = inv_class_weights / inv_class_weights.mean()
#     weights = weights * inv_class_weights.detach()
#
#     for handle in remove_handles:
#         handle.remove()
#
#     if args.p_active == True:
#         truncate = int(len(activations) * args.p_rate)
#         if truncate <= 0 and args.p_rate != 0.0:
#             truncate += 1
#
#         for i in range(truncate):
#             layer_activations = activations[i]
#             ac_tensor = layer_activations.reshape(num_copies * args.prior_batch, -1)
#             weighted_activations = ac_tensor * weights.detach().view(num_copies * args.prior_batch, 1)
#             weighted_activations = weighted_activations.view(-1)
#             p_activations.append(weighted_activations)
#     else:
#         for i in range(len(activations)):
#             activations[i] = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(
#                 device)
#
#     if args.p_active == True:
#         p_loss = sum(
#             list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), p_activations)))
#         loss = -p_loss
#         return loss
#
#     else:
#         loss = -sum(
#             list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), activations)))
#
#         return loss


# def l2_layer_loss_weight(model, delta, semantic_prior, args, num_copies, device, lambda_var=0.5):
#     '''
#     Compute the loss of TRM with variance reduction
#     '''
#     activations = []
#     p_activations = []
#     remove_handles = []
#     T = args.temper
#
#     with torch.no_grad():
#         output_semantic = model(semantic_prior)
#
#     def activation_recorder_hook(self, input, output):
#         activations.append(output)
#         return None
#
#     for conv_layer in get_conv_layers(model):
#         handle = conv_layer.register_forward_hook(activation_recorder_hook)
#         remove_handles.append(handle)
#
#     model.eval()
#     model.zero_grad()
#     output_delta = model(delta)
#
#     weights = kd_loss(output_delta, output_semantic, T=args.temper)
#     weights = 1 / weights
#     weights = torch.sqrt(weights).squeeze(-1)
#
#     for handle in remove_handles:
#         handle.remove()
#
#     # -------- 方差缩减逻辑 --------
#     layer_losses = []
#
#     if args.p_active:
#         truncate = int(len(activations) * args.p_rate)
#         if truncate <= 0 and args.p_rate != 0.0:
#             truncate += 1
#
#         for i in range(truncate):
#             ac_tensor = activations[i].reshape(num_copies * args.prior_batch, -1)
#             weighted_activations = ac_tensor * weights.detach().view(num_copies * args.prior_batch, 1)
#             l = torch.log(torch.sum(weighted_activations ** 2) / 2 + 1e-9)
#             layer_losses.append(l)
#     else:
#         for i in range(len(activations)):
#             ac = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(device)
#             l = torch.log(torch.sum(ac ** 2) / 2 + 1e-9)
#             layer_losses.append(l)
#
#     # 聚合 + 方差缩减
#     layer_losses = torch.stack(layer_losses)  # [num_layers]
#     loss_mean = layer_losses.mean()
#     loss_var = layer_losses.var(unbiased=False)  # 避免小样本偏置
#     loss = -(loss_mean - lambda_var * loss_var)
#
#     return loss


# def l2_layer_loss_weight(model, delta, semantic_prior, args, num_copies, device, lambda_var=0.95):
#     """
#     TRM loss with adaptive proportion-based variance regularization
#     - 针对 VGG16 改进：层自适应 λ + 截断正则 + 归一化 var_ratio
#     """
#     activations = []
#     remove_handles = []
#
#     with torch.no_grad():
#         output_semantic = model(semantic_prior)
#
#     def activation_recorder_hook(self, input, output):
#         activations.append(output)
#         return None
#
#     # 注册 hook
#     for conv_layer in get_conv_layers(model):
#         handle = conv_layer.register_forward_hook(activation_recorder_hook)
#         remove_handles.append(handle)
#
#     model.eval()
#     model.zero_grad()
#     output_delta = model(delta)
#
#     # KD 权重
#     weights = kd_loss(output_delta, output_semantic, T=args.temper)
#     weights = 1 / (weights + 1e-9)
#     weights = torch.sqrt(weights).squeeze(-1)
#
#     for handle in remove_handles:
#         handle.remove()
#
#     layer_losses = []
#     num_layers = len(activations)
#
#     # 逐层计算 loss
#     if args.p_active:
#         truncate = int(num_layers * args.p_rate)
#         if truncate <= 0 and args.p_rate != 0.0:
#             truncate = 1
#         layer_indices = range(truncate)
#     else:
#         layer_indices = range(num_layers)
#
#     for i in layer_indices:
#         # 层自适应 λ
#         lambda_layer = lambda_var * (i + 1) / num_layers
#
#         if args.p_active:
#             ac_tensor = activations[i].reshape(num_copies * args.prior_batch, -1)
#             weighted_ac = ac_tensor * weights.detach().view(num_copies * args.prior_batch, 1)
#             sum_sq = torch.sum(weighted_ac ** 2) + 1e-9
#             var = torch.var(weighted_ac, unbiased=False)
#         else:
#             ac = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(device)
#             sum_sq = torch.sum(ac ** 2) + 1e-9
#             var = torch.var(ac, unbiased=False)
#
#         # 归一化方差比，确保在 [0,1)
#         var_ratio = var / (sum_sq + var + 1e-9)
#
#         # 截断比例，避免过度抑制
#         scale = torch.clamp(1 - lambda_layer * var_ratio, 0.5, 1.0)
#
#         # 层 loss
#         layer_loss = torch.log(sum_sq) * scale
#         layer_losses.append(layer_loss)
#
#     # 聚合
#     loss = -torch.stack(layer_losses).sum()
#     return loss



def l2_layer_loss_weight_mid(model, delta, semantic_prior, args, num_copies, device):
    '''
    Compute TRM loss with emphasis on medium-difficulty samples based on KD loss.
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

    # ---- Step 1: 获取每个样本的 KD loss ----
    kd_losses = kd_loss(output_delta, output_semantic, T=T).detach().view(-1)  # shape: [B]

    # ---- Step 2: 计算中等难度权重 ----
    mean = kd_losses.mean()
    epsilon = 1e-6
    sharpness = 2.0  # 越大越偏向中值附近
    # 越靠近平均值，(abs diff) 越小 → 权重越大
    scores = 1.0 / ((kd_losses - mean).abs() + epsilon) * sharpness
    sample_weights = scores / scores.sum()  # shape: [B]

    # ---- Step 3: hook 清除 ----
    for handle in remove_handles:
        handle.remove()

    # ---- Step 4: 激活值处理 ----
    if args.p_active == True:
        truncate = int(len(activations) * args.p_rate)
        if truncate <= 0 and args.p_rate != 0.0:
            truncate += 1
        for i in range(truncate):
            layer_activations = activations[i]
            layer_activations = torch.relu(layer_activations)  # 只保留正值
            B = num_copies * args.prior_batch
            ac_tensor = layer_activations.view(B, -1)

            weighted_activations = ac_tensor * sample_weights.view(B, 1)
            weighted_activations = weighted_activations.view(-1)
            p_activations.append(weighted_activations)

        p_loss = sum(torch.log(torch.sum(a ** 2) / 2 + 1e-9) for a in p_activations)
        loss = -p_loss

    else:
        activations = [torch.relu(a).to(device) for a in activations]
        loss = -sum(torch.log(torch.sum(a ** 2) / 2 + 1e-9) for a in activations)

    return loss

def kd_loss(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    log_s = torch.log_softmax(student / T, dim=-1)
    soft_t = torch.softmax(teacher / T, dim=-1)
    loss = torch.nn.functional.kl_div(log_s, soft_t, reduction='none')*(T**2)
    loss = loss.sum(dim=-1, keepdim=True)
    return loss
def kd_loss_logits(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    log_s = torch.log_softmax(student / T, dim=-1)
    soft_t = torch.softmax(teacher / T, dim=-1)
    loss = torch.nn.functional.kl_div(log_s, soft_t, reduction='none')*(T**2)
    loss = loss.sum(dim=-1, keepdim=True)
    return loss
def cosine_diff(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    p_s = torch.softmax(student / T, dim=-1)
    p_t = torch.softmax(teacher / T, dim=-1)
    return 1 - torch.nn.functional.cosine_similarity(p_s, p_t, dim=-1)
def l2_diff(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    p_s = torch.softmax(student / T, dim=-1)
    p_t = torch.softmax(teacher / T, dim=-1)
    return torch.norm(p_s - p_t, p=2, dim=-1)

def cosine_loss(student, teacher):
    """
    计算 student 和 teacher logits / 特征之间的 cosine 相似度损失
    Loss 越大表示差异越大
    """
    # 对最后一维进行归一化
    student_norm = F.normalize(student, p=2, dim=-1)  # [B, C]
    teacher_norm = F.normalize(teacher, p=2, dim=-1)  # [B, C]

    # cosine similarity: [B]
    cos_sim = (student_norm * teacher_norm).sum(dim=-1)  # <v_s, v_t>

    # 转化为损失（相似度越高 loss 越小）
    loss = 1.0 - cos_sim  # [B]

    # batch 平均
    loss = loss.sum()
    return loss
def pixelwise_cosine_loss(x, y, eps=1e-8):
    """
    对输入图像 x, y 计算像素级别的 cosine 相似度损失
    x, y: [B, C, H, W]
    返回: batch 求和的标量 loss
    """
    B, C, H, W = x.shape

    # reshape 到 [B, H*W, C]，每个像素是一个向量
    x_flat = x.permute(0, 2, 3, 1).reshape(B, H*W, C)  # [B, H*W, C]
    y_flat = y.permute(0, 2, 3, 1).reshape(B, H*W, C)  # [B, H*W, C]

    # 对每个像素向量归一化
    x_norm = x_flat / (x_flat.norm(p=2, dim=-1, keepdim=True) + eps)
    y_norm = y_flat / (y_flat.norm(p=2, dim=-1, keepdim=True) + eps)

    # 每个像素的 cosine similarity: [B, H*W]
    cos_sim = (x_norm * y_norm).sum(dim=-1)

    # 转化为 loss
    loss = 1.0 - cos_sim  # [B, H*W]

    # batch + 所有像素求和
    loss = loss.sum()
    return loss
# def kd_loss(student, teacher, T=1.0):
#     """
#     支持：
#       - 单个 logits tensor（原版）
#       - 中间卷积层特征列表 list[Tensor]
#     student: Tensor 或 list[Tensor]
#     teacher: Tensor 或 list[Tensor]
#     T: 温度
#     """
#     # 如果是 InceptionOutputs，取 logits
#     if isinstance(teacher, InceptionOutputs):
#         teacher = teacher.logits
#
#     # 如果输入是单个 Tensor（原 logits 方式）
#     if isinstance(student, torch.Tensor):
#         log_s = torch.log_softmax(student / T, dim=-1)
#         soft_t = torch.softmax(teacher / T, dim=-1)
#         loss = F.kl_div(log_s, soft_t, reduction='none') * (T**2)
#         loss = loss.sum(dim=-1, keepdim=True)
#         return loss
#
#     # 如果输入是 list[Tensor]（卷积特征方式）
#     elif isinstance(student, list):
#         assert isinstance(teacher, list)
#         loss = 0.0
#         for f_s, f_t in zip(student, teacher):
#             # 展平为 [B, C*H*W]
#             f_s_flat = f_s.view(f_s.size(0), -1)
#             f_t_flat = f_t.view(f_t.size(0), -1)
#
#             log_s = torch.log_softmax(f_s_flat / T, dim=1)
#             soft_t = torch.softmax(f_t_flat / T, dim=1)
#
#             loss += F.kl_div(log_s, soft_t, reduction='batchmean') * (T**2)
#         loss /= len(student)
#         return loss
#
#     else:
#         raise TypeError(f"Unsupported type for student: {type(student)}")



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
        if args.surrogate_model in ('googlenet', 'inception_v3'):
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
def get_voronoi_jigsaw(img, args, min=0, max=256, filter=False):
    """
    Voronoi-Jigsaw prior generator (interface aligned with get_jigsaw)

    Args:
        img: dummy input tensor, only used for shape/device (1,C,H,W)
        args.fre: controls number of Voronoi regions
        args.prior_batch: batch size
        filter: whether to apply median filter

    Returns:
        img_batch: (B, C, H, W) tensor in [0,1]
    """

    _, C, H, W = img.shape
    device = img.device

    img_batch = []

    for j in range(args.prior_batch):
        # ===== 1. number of Voronoi regions =====
        num_regions = args.fre * args.fre  # 与 jigsaw fre 对齐（块数）

        # ===== 2. random seed points =====
        points = np.stack([
            np.random.randint(0, H, size=num_regions),
            np.random.randint(0, W, size=num_regions)
        ], axis=1)

        # ===== 3. coordinate grid =====
        yy, xx = np.meshgrid(np.arange(H), np.arange(W))
        coords = np.stack([xx, yy], axis=-1)  # (H, W, 2)

        # ===== 4. Voronoi assignment =====
        dists = np.linalg.norm(
            coords[:, :, None, :] - points[None, None, :, :],
            axis=-1
        )
        labels = np.argmin(dists, axis=-1)

        # ===== 5. random color per region =====
        colors = np.random.randint(min, max, size=(num_regions, C), dtype=np.uint8)
        vor_img = colors[labels]  # (H, W, C)

        # ===== 6. optional filtering =====
        if filter:
            for c in range(C):
                vor_img[:, :, c] = filters.median(vor_img[:, :, c], disk(5))

        # ===== 7. to tensor =====
        vor_img = torch.from_numpy(vor_img).permute(2, 0, 1).float() / 255.0
        img_batch.append(vor_img.unsqueeze(0))

    img_batch = torch.cat(img_batch, dim=0).to(device)
    return img_batch