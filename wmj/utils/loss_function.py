import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from torch.nn.modules.loss import _WeightedLoss
from torch_dct import dct_2d, idct_2d

from model.get_layers_feature import get_layer_input, get_layer_output, get_vit_layer_attn


def list_avg(a_list):
    return sum(a_list) / len(a_list)

def get_threshold(tensor, percentile=0.8):
    flattened_tensor = tensor.view(-1)  # 展平张量
    sorted_tensor, _ = torch.sort(flattened_tensor)  # 对张量进行升序排序
    index = int((1 - percentile) * len(sorted_tensor))  # 计算第 percentile% 的索引位置
    threshold_value = sorted_tensor[index]  # 返回对应的阈值
    return threshold_value

def get_grad_mask(args,
                  model : nn.Module,
                  uap : torch.Tensor,   
                  mask_ratio : float # 掩码遮蔽率
                  ):
    all_gradients = 0
    uap = uap.clone().detach()
    uap.requires_grad = True
    layers_outputs_list = get_layer_output(model,uap)

    truncate = int(len(layers_outputs_list)* args.diff_layer_rate)   # 使用层的比例
    if truncate <= 0:    # 确保被截断的层数（truncated）大于等于1
        truncate += 1

    for idx,layer_output in enumerate(layers_outputs_list):   # 将前n层的梯度评分取平均
        grad_outputs = torch.ones_like(layer_output)
        layer_grad = torch.autograd.grad(layer_output,uap,grad_outputs=grad_outputs,retain_graph=True)[0]
        layer_grad_norm = (layer_grad - layer_grad.min()) / (layer_grad.max() - layer_grad.min())
        if idx < truncate:
            all_gradients += layer_grad_norm
        else:
            if 0:
                all_gradients -= layer_grad_norm
            else:
                break
    _ = torch.autograd.grad(layer_output,uap,grad_outputs=grad_outputs)[0]  # 清理计算图

    threshold = get_threshold(all_gradients, percentile=(1-mask_ratio)) # 找出阈值
    torch.set_printoptions(threshold=torch.inf)
    gradmask = (all_gradients >= threshold).float() # 大于阈值的都保留，
    return gradmask


def get_loss(args, model,
             uap,
             raw_inputs,
             adv_inputs,
             loss_mode,
             true_labels=None,
             target_labels=None):
    
    """
    计算对抗样本的综合损失函数。全部计算以可直接最小化为优化目标的损失函数
    """
    # -------- 1. 将 loss_mode 转为列表 --------
    if isinstance(loss_mode, str):
        loss_list = loss_mode.split(",")
    else:
        loss_list = loss_mode

    # -------- 2. 定义损失函数 --------
    LOSS_FUNCS = {
        "MDM": lambda: -loss_function_untarget_layer_diff(   # 最大化各个层的差异
            args, raw_inputs, adv_inputs, model,
            diff_type=args.diff_type,
            layer_reverse=args.layer_reverse
        )
    }

    # -------- 3. 逐个计算 raw loss --------
    raw_losses = []
    for key in loss_list:
        if key not in LOSS_FUNCS:
            raise ValueError(f"无效损失函数: {key}")
        loss = LOSS_FUNCS[key]()
        raw_losses.append(loss)

    if len(raw_losses) == 1:
        return raw_losses[0]

    # -------- 4. 使用 Softmax 做自适应权重 --------
    raw_losses_tensor = torch.stack(raw_losses)  # (N,)

    # 温度系数（可调，越大越平均）
    temp = getattr(args, "loss_temp", 5.0)

    weights = torch.softmax(raw_losses_tensor / temp, dim=0).detach()  # (N,)
    total_loss = (weights * raw_losses_tensor).sum()

    return total_loss


def one_hot(class_labels, num_classes=None):
    if num_classes==None:
        return torch.zeros(len(class_labels), class_labels.max()+1).scatter_(1, class_labels.unsqueeze(1), 1.)
    else:
        return torch.zeros(len(class_labels), num_classes).scatter_(1, class_labels.unsqueeze(1), 1.)

def kl_divergence(p, q, eps=1e-10):
    # p, q 必须是概率分布（即已经 softmax），并且 p 是 target，q 是预测（要取 log）
    p = p + eps
    q = q + eps
    return torch.sum(p * torch.log(p / q), dim=-1)

def jsd(p_output, q_output):
    """p_output 和 q_output 都是 softmax 后的概率分布"""
    p_output = F.softmax(p_output, dim=1)
    q_output = F.softmax(q_output, dim=1)
    m = 0.5 * (p_output + q_output)

    jsd_val = 0.5 * (F.kl_div(m.log(), p_output, reduction='batchmean') +
                     F.kl_div(m.log(), q_output, reduction='batchmean'))
    return jsd_val

def feature_cross_entropy(feat_a: torch.Tensor, feat_b: torch.Tensor, dim: int = 1, eps: float = 1e-12) -> torch.Tensor:
    """
    计算两个特征之间的“行级 cross entropy”，适合中间层特征或任意张量。
    
    Args:
        feat_a: Tensor, 待比较的第一个特征, 任意 shape
        feat_b: Tensor, 待比较的第二个特征, shape 必须与 feat_a 相同
        dim: int, 计算 softmax 的维度 (通常是 channel/feature 维度)
        eps: float, 避免 log(0)
    
    Returns:
        loss: scalar tensor, 平均后的 cross-entropy
    """
    if feat_a.shape != feat_b.shape:
        raise ValueError(f"feat_a and feat_b must have the same shape, got {feat_a.shape} vs {feat_b.shape}")

    # 对 feat_a, feat_b 做 softmax / log_softmax
    p = torch.softmax(feat_a, dim=dim)
    q = torch.softmax(feat_b, dim=dim)
    loss = - torch.sum(q * torch.log(p + eps), dim=dim) # 计算 cross-entropy: H(q, p) = -Σ q_i log p_i
    return loss.mean()  # 对 batch 或其它维度求平均


def compute_diff(output_a, output_b, mode):
    """
    计算两个模型输出（logits / 特征 / 概率分布 / 标签）之间的差异度量。

    参数说明
    ----------
    output_a : torch.Tensor
        模型 A 的输出，可以是：
        - logits (B, C)
        - 特征图 (B, C, H, W)
        - 展平后的特征 (B, D)

    output_b : torch.Tensor
        模型 B 的输出，语义与 output_a 对齐：
        - logits / 特征 / 概率分布 / 或整数标签

    mode : str
        差异度量方式，可选：
        - "L1"          : L1 距离（平均绝对误差）
        - "L2"          : L2 范数
        - "JS"          : Jensen–Shannon 散度（基于 softmax 概率）
        - "KL"          : 对称 KL 散度
        - "COS_flatten" : 全维度展开后的余弦距离
        - "COS"         : 特征级余弦相似度（取负作为损失）
        - "MSE"         : 均方误差
        - "CE"          : 交叉熵（支持 label-level 与 feature-level）

    返回
    ----------
    diff : torch.Tensor
        标量张量，表示两输出之间的差异（可直接作为 loss 使用）
    """

    # L1 距离：|a - b|
    if mode == "L1":
        # 对所有元素取绝对值后求均值
        # 常用于特征对齐、蒸馏、鲁棒性约束
        diff = torch.mean(torch.abs(output_a - output_b))

    # L2 距离（欧氏距离）
    elif mode == "L2":
        # 对差值张量计算 L2 范数
        # 注意：不是 MSE，而是整体向量距离
        diff = torch.norm(output_a - output_b, p=2)

    # JS 散度（对称、稳定）
    elif mode == "JS":
        # 先将 logits 转为概率分布
        probs_a = F.softmax(output_a, dim=1)
        probs_b = F.softmax(output_b, dim=1)

        # jsd 为自定义函数，通常形式：
        # JSD(P||Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
        # 其中 M = (P + Q) / 2
        diff = jsd(probs_a, probs_b)

    # 对称 KL 散度
    elif mode == "KL":
        # softmax 得到概率分布
        output_a_prob = F.softmax(output_a, dim=1)
        output_b_prob = F.softmax(output_b, dim=1)

        # KL(A || B)
        diff_a_b = F.kl_div(
            output_a_prob.log(),
            output_b_prob,
            reduction='batchmean'
        )

        # KL(B || A)
        diff_b_a = F.kl_div(
            output_b_prob.log(),
            output_a_prob,
            reduction='batchmean'
        )

        # 对称 KL，避免单向 KL 的不稳定性
        diff = (diff_a_b + diff_b_a) / 2

    # 余弦距离（flatten 后）
    elif mode == "COS_flatten":
        # 将所有维度展平为一维向量
        a = output_a.contiguous().view(-1)
        b = output_b.contiguous().view(-1)

        # cosine_similarity ∈ [-1, 1]
        # 这里使用 |cos|，并转换为距离形式
        # 距离 = 1 - |cos|
        diff = 1 - F.cosine_similarity(a, b, dim=0).abs().double()

    # 余弦相似度（特征级）
    elif mode == "COS":
        # cossim 通常是自定义函数：
        # 返回 batch 级余弦相似度
        # 取负号使其可最小化
        diff = - cossim(output_a, output_b)

    # 均方误差
    elif mode == "MSE":
        # 标准 MSE loss
        diff = F.mse_loss(output_a, output_b)

    # 交叉熵（label-level / feature-level）
    elif mode == "CE":

        # 情况 1：output_b 是整数标签（分类任务）
        if output_b.dtype in [torch.int64, torch.long]:
            # 使用标准 CrossEntropyLoss
            # output_a: logits (B, C)
            # output_b: labels (B,)
            diff = nn.CrossEntropyLoss()(output_a, output_b)

        # 情况 2：output_b 是概率 / 特征（蒸馏或特征对齐）
        else:
            # 要求形状一致
            if output_a.shape != output_b.shape:
                raise ValueError(
                    f"output_a and output_b must have the same shape, "
                    f"got {output_a.shape} vs {output_b.shape}"
                )

            # 若为高维特征图 (B, C, H, W)，需展平为 token 级
            if output_a.dim() > 2:
                B = output_a.shape[0]
                C = output_a.shape[1]

                # (B, C, H, W) → (B, HW, C) → (B*HW, C)
                output_a = (
                    output_a
                    .view(B, C, -1)
                    .permute(0, 2, 1)
                    .reshape(-1, C)
                )
                output_b = (
                    output_b
                    .view(B, C, -1)
                    .permute(0, 2, 1)
                    .reshape(-1, C)
                )

            # feature_cross_entropy：
            # 通常表示 token / 特征级 soft-label CE
            diff = feature_cross_entropy(output_a, output_b)

    # 未知模式
    else:
        raise ValueError(f"不支持的距离计算方式{mode}！")

    return diff


def _broadcast_tensors(output_a, output_b):
    """
    智能广播两个张量，使其形状兼容
    
    示例:
        [B, C, H, W] & [C, H, W] -> [B, C, H, W] & [1, C, H, W] (广播)
        [B, C] & [C] -> [B, C] & [1, C]
        [B, C] & [B, C] -> 保持不变
    """
    # 如果维度不同，给低维张量添加batch维度
    if output_a.dim() != output_b.dim():
        if output_a.dim() > output_b.dim():
            # output_b缺少batch维度
            output_b = output_b.unsqueeze(0)
        else:
            # output_a缺少batch维度
            output_a = output_a.unsqueeze(0)
    
    # 检查batch维度是否兼容
    if output_a.shape[0] != output_b.shape[0]:
        if output_a.shape[0] == 1:
            output_a = output_a.expand(output_b.shape[0], *output_a.shape[1:])
        elif output_b.shape[0] == 1:
            output_b = output_b.expand(output_a.shape[0], *output_b.shape[1:])
        else:
            raise ValueError(
                f"Batch维度不兼容且无法广播: {output_a.shape[0]} vs {output_b.shape[0]}"
            )
    
    return output_a, output_b


def compute_diff_fast(outputs_a, outputs_b, mode):
    """
    批量计算多个输出与单个目标的距离
    
    Args:
        outputs_a: [num_layers, batch, ...] 或列表
        output_b: [batch, ...] 单个目标
        mode: 距离模式
    
    Returns:
        losses: [num_layers] 每层的损失
    """
    if isinstance(outputs_a, list):
        outputs_a = torch.stack(outputs_a, dim=0)

    if outputs_a.shape != outputs_b.shape:  # num_layers = outputs_a.shape[0]
        outputs_a, outputs_b = _broadcast_tensors(outputs_a, outputs_b)

    if mode == "COS":   # 向量化余弦相似度
        outputs_flat = outputs_a    # .flatten(start_dim=2)  # [L, B, D]
        target_flat = outputs_b # .flatten(start_dim=1).unsqueeze(0)  # [1, B, D]
        
        # 批量归一化
        outputs_norm = F.normalize(outputs_flat, dim=-1)
        target_norm = F.normalize(target_flat, dim=-1)
        
        # [L, B] -> [L]
        cos_sim = (outputs_norm * target_norm).sum(dim=-1).abs().mean(dim=-1)
        losses = 1 - cos_sim
        
    elif mode in ["L1", "L2", "MSE"]:    # 向量化L1/L2/MSE
        target_expanded = outputs_b.unsqueeze(0).expand_as(outputs_a)
        if mode == "L1":
            losses = torch.abs(outputs_a - target_expanded).mean(dim=tuple(range(1, outputs_a.dim())))
        elif mode == "L2":
            losses = torch.norm((outputs_a - target_expanded).flatten(start_dim=1), p=2, dim=1)
            losses = losses / outputs_a[0].numel()**0.5
        else:  # MSE
            losses = ((outputs_a - target_expanded) ** 2).mean(dim=tuple(range(1, outputs_a.dim())))
    
    else:   # 其他模式逐层计算
        losses = []
        for layer_output in outputs_a:
            losses.append(compute_diff(layer_output, outputs_b, mode))
        losses = torch.stack(losses)
    
    return losses


def cossim(out1, out2):     # 计算cos相似度
    n_out1 = len(out1)
    n_out2 = len(out2)
    if n_out1 == n_out2:
        return torch.cosine_similarity(out1, out2, dim=1).mean()
    elif n_out1 > n_out2:
        batch = int(n_out1 / n_out2)
        sim = torch.tensor(0).float().to(out1.device)
        for i in range(n_out2):
            sim += torch.cosine_similarity(
                out1[i * batch:(i + 1) * batch], out2[i].unsqueeze(0), dim=1).mean()
        return torch.mean(sim)
    else:
        raise('Please reverse the input order from cal_cossim(a, b) to cal_cossim(b, a).')

##################损失函数定义#####################

class BoundedLogitLossFixedRef(_WeightedLoss):  # 基于边界的损失函数
    def __init__(self, num_classes, confidence):
        super(BoundedLogitLossFixedRef, self).__init__()
        self.num_classes = num_classes
        self.confidence = confidence

    def forward(self, input, target_label):
        if not isinstance(target_label,torch.Tensor):  # 如果不是张量
            target = torch.ones(input.shape[0], dtype=torch.int64) * target_label
        else:
            target = target_label
        one_hot_labels = one_hot(target.cpu(), num_classes=self.num_classes)    # 获取攻击目标
        one_hot_labels = one_hot_labels.to(input.device)  # 使用输入所在的设备

        target_logits = (one_hot_labels * input).sum(1) # 获取目标类别的logit值
        not_target_logits = ((1. - one_hot_labels) * input - one_hot_labels * 10000.).max(1)[0] # 获取无目标类别的logit最大值
        logit_loss = torch.clamp(not_target_logits.data.detach() - target_logits, min=-self.confidence)
        return torch.mean(logit_loss)


def loss_function_untarget_layer_diff(args, raw_inputs, adv_inputs, model, 
                                          diff_type="COS",layer_reverse=False):
    raw_layer_outputs = get_layer_output(model,raw_inputs,model.mode)[0:model.feature_layer_idx+1]  # 提取模型需要计算的中间层特征
    adv_layer_outputs = get_layer_output(model,adv_inputs,model.mode)[0:model.feature_layer_idx+1]

    # 逆序计算，启用则截断浅层特征，只计算深层特征
    if layer_reverse:
        raw_layer_outputs = list(reversed(raw_layer_outputs))
        adv_layer_outputs = list(reversed(adv_layer_outputs))

    if "aux" not in model.name: # 只在原始替代模型上使用
        truncate = math.floor(len(raw_layer_outputs)* model.truncate_layer_rate)   # 使用层的比例，向下取整
    else:
        truncate = len(raw_layer_outputs)  
    assert truncate > 0, f"非法的替代模型layer_truncate值：{args.diff_layer_rate}！"

    all_layer_cos_loss = torch.tensor(0.).to(raw_layer_outputs[0].device).requires_grad_(True)   # 初始化
    layers_loss = []
    assert len(raw_layer_outputs) == len(adv_layer_outputs), "特征数量不匹配！"
    layer_list = range(len(raw_layer_outputs))
    for idx in layer_list: 
        idx = int(idx) 
        if diff_type == "COS":
            loss = compute_diff(raw_layer_outputs[idx],adv_layer_outputs[idx],mode=diff_type)
        if idx < truncate:  # 对在截断范围内的层使用正向损失
            layers_loss.append(loss)
            all_layer_cos_loss = all_layer_cos_loss + loss
        else:
            if args.layer_min:  # 尝试将差异最大化优化集中在截断范围，非截断范围内的相似度差异最小化
                all_layer_cos_loss = all_layer_cos_loss - loss
            else:
                break   # 超出范围中止循环

    # 计算分类器logits损失
    raw_outputs = model(raw_inputs)
    adv_outputs = model(adv_inputs)
    if diff_type == "COS":
        classifier_loss = (1 - compute_diff(raw_outputs,adv_outputs,mode = diff_type))
        layers_loss.append(classifier_loss)
        all_layer_cos_loss = all_layer_cos_loss + classifier_loss
    else:
        classifier_loss = compute_diff(model(raw_inputs),model(adv_inputs),mode = diff_type)
        layers_loss.append(classifier_loss)
        all_layer_cos_loss = all_layer_cos_loss + classifier_loss

    return all_layer_cos_loss/(len(raw_layer_outputs)+1)

# KL分离损失
def _get_gt_mask(logits, target):
    target = target.reshape(-1)
    mask = torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1).bool()
    return mask

def _get_other_mask(logits, target):
    target = target.reshape(-1)
    mask = torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0).bool()
    return mask

def cat_mask(t, mask1, mask2):
    t1 = (t * mask1).sum(dim=1, keepdims=True)
    t2 = (t * mask2).sum(1, keepdims=True)
    rt = torch.cat([t1, t2], dim=1)
    return rt

def ND_loss(logits_a, logits_b, target, alpha=0.5, beta=0.5, temperature=1):    #a为学生，b为教师
    gt_mask = _get_gt_mask(logits_a, target)  # 目标类别掩码，表示真实类别对应的 mask。
    other_mask = _get_other_mask(logits_a, target)    # 目标类别掩码，表示真实类别对应的 mask。
    pred_a = F.softmax(logits_a / temperature, dim=1)
    pred_b = F.softmax(logits_b / temperature, dim=1)
    pred_a = cat_mask(pred_a, gt_mask, other_mask)
    pred_b = cat_mask(pred_b, gt_mask, other_mask)
    log_pred_a = torch.log(pred_a)
    tckd_loss = (   # 目标类别
            F.kl_div(log_pred_a, pred_b, reduction='sum')
            * (temperature ** 2)
            / target.shape[0]
    )
    
    # 通过减去一个大数值（1000.0）来屏蔽目标类别，只对非目标类别进行 softmax。
    pred_b_part2 = F.softmax(   # 非目标类别
        logits_b / temperature - 1000.0 * gt_mask, dim=1)

    log_pred_a_part2 = F.log_softmax(
        logits_a / temperature - 1000.0 * gt_mask, dim=1)
    
    nckd_loss = (   # 非目标类别
            F.kl_div(log_pred_a_part2, pred_b_part2, reduction='sum')
            * (temperature ** 2)
            / target.shape[0])
    return alpha * tckd_loss + beta * nckd_loss

def KL_Divergence(scores, targets, temperature):    # 蒸馏学习
    soft_pred = F.log_softmax(scores / temperature, dim=1)
    soft_target = F.softmax(targets / temperature, dim=1)
    loss = torch.nn.KLDivLoss(reduction='batchmean')(soft_pred, soft_target)
    return loss







