import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from model.get_layers_feature import *

from torch.nn.modules.loss import _WeightedLoss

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


def get_loss(args,model,
             raw_inputs,
             adv_inputs,
             loss_mode,
             true_labels = None,
             target_labels = None,):

    if loss_mode == "untarget_ce":
        loss = loss_function_untarget_ce(adv_inputs, model, true_labels)
    elif loss_mode == "untarget_all_layer_cos":
        loss = -loss_function_untarget_all_layer_diff(args, raw_inputs, adv_inputs, model, diff_type="COS", layer_reverse=args.layer_reverse, weighting=args.layer_weighting)    # 最大化各卷积层与分类器的差异
    else:
        assert 0,f"{loss_mode}无效！"
    return loss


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

def compute_diff(output_a,output_b,mode): #计算模型输出之间的距离
    if mode == "L1":
        diff = torch.mean(torch.abs(output_a - output_b)) # 计算模型预测概率分布绝对值差的平均值，平均L1距离
    elif mode == "L2":
        diff = torch.norm(output_a - output_b, p=2)   # 计算模型预测概率分布的L2距离
    elif mode == "JS":  # 实际计算的是js散度
        probs_a = F.softmax(output_a, dim=1)
        probs_b = F.softmax(output_b, dim=1)
        diff = jsd(probs_a, probs_b)

    elif mode == "KL": 
        output_a_prob = F.softmax(output_a, dim=1)
        output_b_prob = F.softmax(output_b, dim=1)
        diff_a_b = F.kl_div(output_a_prob.log(), output_b_prob, reduction='batchmean')  # 计算模型预测概率分布的KL散度
        diff_b_a = F.kl_div(output_b_prob.log(), output_a_prob, reduction='batchmean')  # 计算模型预测概率分布的KL散度
        diff = (diff_a_b + diff_b_a) / 2

    elif mode == "COS":
        a = output_a.contiguous().view(-1)   # resize张量使其成为一维
        b = output_b.contiguous().view(-1)
        diff = 1 - F.cosine_similarity(a,b,dim=0).abs().double() # 在batch维度上计算，当余弦相似度为0时，距离最大
    elif mode == "MSE":
        diff = F.mse_loss(output_a, output_b)
    elif mode == "CE":
        diff = nn.CrossEntropyLoss()(output_a, output_b)
    else:
        assert 0,"计算距离模式出错！"    
    return diff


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
    
def loss_function_target_ce(inputs, model, target_labels):  #基于交叉熵和距离的损失
    # outputs = get_model_output(model,inputs)
    outputs = model(inputs)
    loss_ce = F.cross_entropy(outputs, target_labels)
    loss = loss_ce
    return loss

def loss_function_target_confidence(inputs, model, target_labels):  #基于置信度和距离的损失
    # outputs = get_model_output(model,inputs)
    outputs = model(inputs)
    loss_confidence_a = F.softmax(outputs, dim=1)[0,target_labels.item()]
    loss = loss_confidence_a
    return loss

def loss_function_target_margin(inputs, model, target_labels):
    k = 10.  # 置信度阈值
    loss_function_margin = BoundedLogitLossFixedRef(num_classes=1000, confidence=k)
    # logits = get_model_output(model,inputs)
    logits = model(inputs)
    loss = loss_function_margin(logits, target_labels)
    return loss

def loss_function_non_target_margin(inputs, model, true_labels, kappa=10):
    """
    logits: (B, C) - 输出未经过 softmax 的 logits
    true_labels: (B,) - 每个样本的真实类别
    kappa: margin，float scalar
    """
    logits = model(inputs)

    B, C = logits.shape
    
    # 获取真实类别的 logits 分数
    gt_logits = logits[torch.arange(B), true_labels]

    # 将真实类别位置的值设为 -inf，这样取 max 不会取到它
    logits_ = logits.clone()
    logits_[torch.arange(B), true_labels] = float('-inf')
    max_other_logits = logits_.max(dim=1)[0]

    # 计算 margin loss
    loss = torch.max(gt_logits - max_other_logits, torch.tensor(-kappa, device=logits.device))
    return loss.mean()

def loss_function_untarget_ce(inputs, model, true_labels):  # 基于交叉熵损失的无目标攻击
    # outputs = get_model_output(model,inputs)
    outputs = model(inputs)
    loss_ce = F.cross_entropy(outputs, true_labels)
    loss = loss_ce
    return loss

def loss_function_untarget_cos(raw_inputs, adv_inputs, model):
    raw_outputs = model(raw_inputs)[0:model.feature_layer_idx+1]
    adv_outputs = model(adv_inputs)[0:model.feature_layer_idx+1]
    loss = 1 - compute_diff(raw_outputs,adv_outputs,mode = "COS")     # 计算余弦相似度
    return loss

def loss_function_untarget_layer_diff(args,raw_inputs, adv_inputs, model, diff_type="COS"):
    raw_layer_outputs = get_layer_output(model,raw_inputs)
    adv_layer_outputs = get_layer_output(model,adv_inputs)

    truncate = int(len(raw_layer_outputs)* args.diff_layer_rate)   # 使用层的比例
    if truncate <= 0:
        # truncate += 1   # 确保被截断的层数（truncated）大于等于1
        assert 0, f"非法的替代模型layer_truncate值：{args.diff_layer_rate}！"

    all_layer_cos_loss = torch.tensor(0.).to(raw_layer_outputs[0].device)
    for idx,raw_layer_output,adv_layer_output in zip(range(truncate),raw_layer_outputs,adv_layer_outputs):
        if diff_type == "COS":
            loss = 1 - compute_diff(raw_layer_output,adv_layer_output,mode = diff_type)
        else:
            loss = compute_diff(raw_layer_output,adv_layer_output,mode = diff_type)
        all_layer_cos_loss += loss
    return all_layer_cos_loss/len(raw_layer_outputs)

def loss_function_untarget_all_layer_diff_old(args, raw_inputs, adv_inputs, model,   # 无加权版
                                          diff_type="COS",layer_reverse=False):
    raw_layer_outputs = get_layer_output(model,raw_inputs,model.mode)[0:model.feature_layer_idx+1]
    adv_layer_outputs = get_layer_output(model,adv_inputs,model.mode)[0:model.feature_layer_idx+1]

    # 逆序计数
    if layer_reverse:
        raw_layer_outputs = list(reversed(raw_layer_outputs))
        adv_layer_outputs = list(reversed(adv_layer_outputs))

    if "aux" not in model.name: # 只在原始替代模型上使用
        truncate = math.floor(len(raw_layer_outputs)* model.truncate_layer_rate)   # 使用层的比例，向下取整
    else:
        truncate = len(raw_layer_outputs)
    if truncate <= 0:    
        truncate += 1 # 确保被截断的层数（truncated）大于0
        # assert 0, f"非法的替代模型layer_truncate值：{args.diff_layer_rate}！"

    all_layer_cos_loss = torch.tensor(0.).to(raw_layer_outputs[0].device)
    for idx,raw_layer_output,adv_layer_output in zip(range(len(raw_layer_outputs)),raw_layer_outputs,adv_layer_outputs): 
        if args.layer_SVD:  # 尝试SVD分解
            try:
                raw_layer_output = get_svd_matrix(raw_layer_output)
                adv_layer_output = get_svd_matrix(adv_layer_output)
            except:
                print(f"分解第{idx}层时出错！")
                print(adv_inputs)
                print(adv_layer_output)
                raise

        if diff_type == "COS":
            loss = 1 - compute_diff(raw_layer_output,adv_layer_output,mode = diff_type)
        else:
            loss = compute_diff(raw_layer_output,adv_layer_output,mode = diff_type)
        if idx < truncate:  # 对在截断范围内的层使用正向损失
            all_layer_cos_loss += loss
        else:
            if args.layer_min:  # 尝试将差异最大化优化集中在截断范围，非截断范围内的相似度差异最小化
                all_layer_cos_loss -= loss
            else:
                break   # 超出范围中止循环

    # 计算分类器logits损失
    if diff_type == "COS":
        all_layer_cos_loss += (1 - compute_diff(model(raw_inputs),model(adv_inputs),mode = diff_type))
    else:
        all_layer_cos_loss += compute_diff(model(raw_inputs),model(adv_inputs),mode = diff_type)

    return all_layer_cos_loss/(len(raw_layer_outputs)+1)


def loss_function_untarget_all_layer_diff(args, raw_inputs, adv_inputs, model,   # 加权版
                                          diff_type="COS",layer_reverse=False,
                                          weighting = None # 层损失加权计算
                                          ):
    
    # 添加梯度加权计算
    # 尝试对各层激活进行归一化？
    # 添加自适应加权计算
    
    raw_layer_outputs = get_layer_output(model,raw_inputs,model.mode)[0:model.feature_layer_idx+1]
    adv_layer_outputs = get_layer_output(model,adv_inputs,model.mode)[0:model.feature_layer_idx+1]

    # 逆序计算，启用则截断浅层特征，只计算深层特征
    if layer_reverse:
        raw_layer_outputs = list(reversed(raw_layer_outputs))
        adv_layer_outputs = list(reversed(adv_layer_outputs))

    if "aux" not in model.name: # 只在原始替代模型上使用
        truncate = math.floor(len(raw_layer_outputs)* model.truncate_layer_rate)   # 使用层的比例，向下取整
    else:
        truncate = len(raw_layer_outputs)
    if truncate <= 0:    
        truncate += 1 # 确保被截断的层数（truncated）大于0
        print(f"非法的替代模型layer_truncate值：{args.diff_layer_rate}！")

    all_layer_cos_loss = torch.tensor(0.).to(raw_layer_outputs[0].device).requires_grad_(True)   # 初始化
    layers_loss = []
    layer_weights = []
    for idx,raw_layer_output,adv_layer_output in zip(range(len(raw_layer_outputs)),raw_layer_outputs,adv_layer_outputs): 
        if args.layer_SVD:  # 尝试SVD分解
            raw_layer_output = get_svd_matrix(raw_layer_output)
            adv_layer_output = get_svd_matrix(adv_layer_output)

        if diff_type == "COS":
            loss = 1 - compute_diff(raw_layer_output,adv_layer_output,mode = diff_type)
        else:
            loss = compute_diff(raw_layer_output,adv_layer_output,mode = diff_type)
        if idx < truncate:  # 对在截断范围内的层使用正向损失
            layers_loss.append(loss)
            all_layer_cos_loss = all_layer_cos_loss + loss
        else:
            if args.layer_min:  # 尝试将差异最大化优化集中在截断范围，非截断范围内的相似度差异最小化
                all_layer_cos_loss = all_layer_cos_loss - loss
            else:
                break   # 超出范围中止循环
        # 计算完损失后计算权重
        if weighting == "grad":
            layer_weight = torch.autograd.grad(loss, adv_inputs, retain_graph=True)[0].norm(2)
            layer_weights.append(layer_weight)
        elif weighting == "train":
            layer_weights.append(model.layer_weighting[idx])

            
    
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

    if weighting == "grad":
        layer_weight = torch.autograd.grad(classifier_loss, adv_inputs, retain_graph=True)[0].norm(2)
        layer_weights.append(layer_weight)
    elif weighting == "train":
        layer_weights.append(model.layer_weighting[-1])


    if weighting:   # 权重归一化
        if not isinstance(layer_weights,torch.Tensor) :
            layer_weights = torch.tensor(layer_weights)
        layer_weights = torch.softmax(layer_weights, dim=0) 

        all_layer_cos_loss = 0 

        if len(layer_weights) != len(layers_loss):

            print(len(raw_layer_outputs))
            print(len(layer_weights))
            print(len(layers_loss))
            assert 0 

        for layer_weight,layer_loss in zip(layer_weights,layers_loss):
            all_layer_cos_loss += layer_weight * layer_loss # 加权计算
        
        return all_layer_cos_loss
    else:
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