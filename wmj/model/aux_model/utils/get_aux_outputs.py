# 获取Aux_avliable class模型输出的函数库
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models.inception as inception
import torchvision.models.resnet as resnet 

from torchvision.models.googlenet import BasicConv2d, Inception, InceptionAux
from ..base_modules import BaseAuxModel

inception_modules = [inception.InceptionA, inception.InceptionB, inception.InceptionC, inception.InceptionD, inception.InceptionE]
googlenet_modules = [BasicConv2d, Inception, InceptionAux]
resnet_modules = [resnet.Bottleneck,resnet.BasicBlock]
VIT_KEYWORDS = ('deit', 'hierarchical', 'ensemble', 't2t', 'swin', 'vit', 'tnt', 'visformer', 'pit', 'cait')

def get_conv_layers(model):
    '''
    获取网络中所有的卷积层
    '''
    conv_layers = [module for module in model.modules() if type(module) == nn.Conv2d]
    if hasattr(model,"aux_conv"):   # 去除辅助卷积层
        conv_layers.pop()
    return conv_layers

def get_inception_layers(model):
    '''
    获取实际(不包括归一化层)网络中所有的mixed层,用children只获取模型直属的block
    '''
    return [module for module in model.children() if type(module) in inception_modules]

def get_resnet_layers(model):
    '''
    获取实际(不包括归一化层)网络中所有的resnet_block，非预定义所以用modules
    '''
    return [module for module in model.modules() if type(module) in resnet_modules]

def get_googlenet_layers(model):
    '''
    获取实际(不包括归一化层)网络中所有的googlenet_block,用children只获取模型直属的block
    '''
    return [module for module in model.children() if type(module) in googlenet_modules]

def get_transformer_blocks(model):
    '''
    获取vit网络blocks中所有的block
    '''
    return [block for block in model.blocks]

def get_transformer_blocks_norm(model):
    '''
    获取vit网络blocks中所有的block.norm2
    '''
    return [block.norm2 for block in model.blocks]

def get_transformer_attn_blocks(model):
    '''
    获取vit网络blocks中所有的block注意力
    '''
    return [block.attn for block in model.blocks]

def get_clip_image_encoder_blocks(model):
    '''
    获取Clip_vit网络blocks中所有的block注意力
    '''
    return [block.attn for block in model.transformer.resblocks]

def get_clip_image_encoder_layers(model):
    '''
    获取Clip编码器中所有层的特征
    '''
    return [layer for layer in model.children()]  

def get_before_output_layer(layer_model, model_name):
    '''
    获取输出层的前一层
    '''
    if any(keyword in model_name for keyword in ['deit', 'hierarchical', 'ensemble', 'T2t', 'swin', 'vit', 'tnt', 'visformer', 'pit']):
        layers_to_opt = ['head']

    elif model_name == 'vgg' or 'alexnet' in model_name:
        layers_to_opt = ['classifier.6']

    elif 'resnet' in model_name or 'googlenet' in model_name:
        layers_to_opt = ['fc']

    layers = []
    for name, layer in layer_model.named_modules():
        if (name in layers_to_opt):
            layers.append(layer)
    return layers

def get_layers(model, 
               name:str, 
               layers_type:str
               ) -> list:
    """
    获取普通模型的指定类型的层对象列表
    """
    if hasattr(model,"model"):  # 决定从内置模型还是正常模型获取层信息
        layer_model = model.model
    else:
        layer_model = model

    if layers_type == "conv":
        layers_list = get_conv_layers(layer_model)
    elif layers_type == "block":
        if ("vgg" in name) or ("alexnet" in name):
            layers_list = get_conv_layers(layer_model)
        elif "resnet" in name:
            layers_list = get_resnet_layers(layer_model)
        elif "googlenet" in name:
            layers_list = get_googlenet_layers(layer_model)
        elif "inception" in name:
            layers_list = get_inception_layers(layer_model)
        else:
            assert 0 , f"{name}为未定义的模型！"
            layers_list = get_conv_layers(layer_model)
    elif layers_type == "transformer":
        layers_list = get_transformer_blocks(layer_model)
    elif layers_type == "transformer_norm2":
        layers_list = get_transformer_blocks_norm(layer_model)  
    elif layers_type == "attn":
        layers_list = get_transformer_attn_blocks(layer_model)
    elif "CLIP" in layers_type:
        if "ViT" in name:
            layers_list = get_clip_image_encoder_blocks(layer_model)
        elif "RN" in name:
            layers_list = get_clip_image_encoder_layers(layer_model)
    elif "before_output" in layers_type:    # 获取输出层的前一层特征
        layers_list = get_before_output_layer(layer_model,name)
    else:
        raise ValueError(f"{layers_type}未定义")
    if hasattr(model,"feature_layer_idx"):  # 如果没有这个属性就是自然模型
        if model.feature_layer_idx < 0: # 将负数转换为正数
            feature_layer_idx = len(layers_list) + model.feature_layer_idx + 1 
        else:
            feature_layer_idx = model.feature_layer_idx + 1
    else:
        model.feature_layer_idx = len(layers_list) - 1  # 设置模型默认层数
        feature_layer_idx = len(layers_list) + model.feature_layer_idx + 1 
    return layers_list[0:feature_layer_idx]    # 只返回模型所需要的


def get_layers_feature(model, 
                       model_name,
                       inputs, 
                       layers_type=None, 
                       relu=True): 
    """
    获取模型指定类型的中间层特征
    model: 普通模型
    input: 原始输入或归一化后的输入
    """
    remove_handles = []
    activations = []

    def activation_recorder_hook(self, inputs, output):
        activations.append(output)
        return None

    layers_list = get_layers(model,model_name,layers_type)
    for layer in layers_list:   # 注册一个前向传播钩子到模型中的每个层
        if layers_type in ["conv","block","transformer","transformer_norm2"]:
            handle = layer.register_forward_hook(activation_recorder_hook)
        else:
            raise ValueError(f"不支持的layers_type：{layers_type}！")
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()

    # 运行模型前向传播以获取层特征（核心模型必须正确归一化）
    model(inputs)

    for handle in remove_handles:   # 取消之前注册的钩子函数
        handle.remove()

    if relu:
        if layers_type == "conv": # 如果是提取卷积层，补上relu
            activations = [F.relu(activation) for activation in activations]
    
    if "CLIP" in layers_type:
        activations = [activation[0] for activation in activations] # 它的注意力模块返回两个元素，只要一个
    
    return activations

def get_vit_layer_attn(model, inputs, mode="normal", layers_type=None):
    layers_type = layers_type if layers_type is not None else model.layers_type
    remove_handles = []
    activations = []
    attns = []

    def vit_hook(m, i, o): # 获取attn和QKV的值
        facet = "key"   # 获取QKV中key的值
        i = i[0]    # 获取输入张量，i是包含输入张量的元组，取第一个元素
        B, N, C = i.shape   # 解构输入张量的形状：批次大小(B)、token数量(N)、通道数(C)
        qkv = ( # 计算QKV矩阵并进行形状变换
            m.qkv(i)    # 调用注意力模块的qkv线性层计算QKV矩阵
            .reshape(B, N, 3, m.num_heads, C // m.num_heads)    # 重塑形状：将QKV矩阵分为3个分量，每个分量有num_heads个头
            .permute(2, 0, 3, 1, 4) # 调整维度顺序：将3个分量维度放到最前面，便于索引提取
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # 每个 (B, heads, N, head_dim)
        facet_idx_map = {"query": q, "key": k, "value": v}  # 定义QKV三个分量的索引映射字典
        activations.append(facet_idx_map[facet])
        attn = torch.einsum("bhid,bhjd->bhij", q, k) / (q.shape[-1] ** 0.5)  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = attn.detach()
        attn = attn[:, :, 0, 1:]
        attn = attn.mean(dim=1, keepdim=True)
        attn = attn.unsqueeze(-1) * 100
        attns.append(attn) 
        return None

    layers_list = get_layers(model,None,layers_type)
    for layer in layers_list:   # 注册一个前向传播钩子到模型中的每个层
        handle = layer.register_forward_hook(vit_hook)
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()
    model(inputs)

    for handle in remove_handles:   # 取消之前注册的钩子函数
        handle.remove()

    new_activations = []
    for act in activations:
        act = act[:, :, 1:, :]  # 1. 移除 CLS token (act: (B, num_heads, t, head_dim)) -> (B, num_heads, t-1, head_dim)
        act = act.permute(0, 2, 3, 1)   # 2. 调整维度顺序 → (B, t-1, head_dim, num_heads)
        act = act.flatten(start_dim=-2, end_dim=-1) # 3. 展平最后两个维度 → (B, t-1, head_dim * num_heads)
        act = act.unsqueeze(dim=1)  # 4. 在维度1添加新维度 → (B, 1, t-1, D)
        new_activations.append(act)
    activations = new_activations

    return activations, attns

def get_layer_input(model, inputs, mode="normal", layers_type="before_output", relu=True): # 获取层的输入
    layers_type = layers_type if layers_type is not None else model.layers_type
    remove_handles = []
    activations = [0]
    activations[0] = None

    def get_norm_input(self, forward_input, forward_output):
        try:
            if activations[0] is None:
                activations[0] = forward_input[0]  
            else: 
                activations[0] = torch.cat((activations[0], forward_input[0]), dim=0)
        except:
            raise

    layers_list = get_layers(model,None,layers_type)
    for layer in layers_list:   # 注册一个前向传播钩子到模型中的每个层
        if layers_type in ["before_output"]:
            handle = layer.register_forward_hook(get_norm_input)
        else:
            raise ValueError("不支持的layers_type：{layers_type}！")
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()
    model(inputs)

    for handle in remove_handles:   # 取消之前注册的钩子函数
        handle.remove()

    if "CLIP" in layers_type:
        activations = [activation[0] for activation in activations] # 它的注意力模块返回两个元素，只要一个
    
    return activations

def get_layer_grad(model,inputs,mode="normal"):
    remove_handles = []
    grads = {}
    def save_grad(name):
        def hook(grad):
            grads[name] = grad
        return hook
    def grad_recorder_hook(self, inputs, output):
        grads.append(output)
        return None
    layers_list = get_layers(model)
    for layer in layers_list:   #注册一个前向传播钩子到模型中的每个层
        handle = layer.register_forward_hook(grad_recorder_hook)
        remove_handles.append(handle)
    model.eval()
    model.zero_grad()
    model(inputs)    
    for handle in remove_handles:
        handle.remove() # 取消之前注册的钩子函数
    return grads

def get_classifier_output(model: BaseAuxModel, 
                          x: torch.Tensor
                          ): # 传统模型的代码
    if "classifier" in model.mode:
        return model.new_classifier(x)
    else:
        if ("vgg" in model.name) or ("alexnet" in model.name) or ("densenet" in model.name):
            return model.classifier(x)
        elif "inception_v3" in model.name or "resnet" in model.name or "googlenet" in model.name:
            return model.fc(x)
        elif any(keyword in model.name for keyword in VIT_KEYWORDS):
            return model.head(x)
        else:
            assert 0, f"输入的模型参数{model.name}无效！"
    
def _l2normalize(v, eps=1e-10):
    return v / (torch.norm(v,dim=2,keepdim=True) + eps)

def get_svd_matrix_fast(matrix, iter=10):
    """
    使用 Power Iteration 方法近似 SVD，加速提取特征矩阵的主导 rank-1 结构。

    该函数对输入的特征张量 (B, C, H, W)：
        1. 将其 reshape 为二维矩阵 A ∈ ℝ^{C×(HW)}
        2. 通过 Power Iteration 近似计算最大奇异值 σ 及对应的
           左、右奇异向量 (u, v)
        3. 构造 rank-1 近似矩阵：
               A ≈ σ · u · v^T
        4. 将结果 reshape 回原始特征图形状

    相比完整 SVD：
        - 仅提取第一主成分（k=1）
        - 计算效率显著提升
        - 适用于大规模特征图与中间层特征

    参数：
        matrix (torch.Tensor):
            输入特征张量，形状为 (B, C, H, W)
        iter (int):
            Power Iteration 的迭代次数，迭代次数越多，
            对最大奇异向量的近似越准确

    返回：
        sub (torch.Tensor):
            rank-1 近似重建后的特征张量，形状为 (B, C, H, W)

    作用：
        - 提取特征中能量最集中的主导结构
        - 抑制次要模式和高频噪声
        - 可用于特征净化、低秩正则或特征级攻击
    """

    B, C, H, W = matrix.size()
    A = matrix.view(B, C, H * W)    # 将特征图 reshape 为二维矩阵 A ∈ ℝ^{B×C×(HW)}
    u = torch.randn(B, 1, C, device=A.device, dtype=A.dtype)    # 随机初始化左奇异向量 u ∈ ℝ^{B×1×C}
    v = torch.randn(B, H * W, 1, device=A.device, dtype=A.dtype)    # 随机初始化右奇异向量 v ∈ ℝ^{B×(HW)×1}
    for _ in range(iter):    # Power Iteration 迭代，逼近最大奇异向量
        v = _l2normalize(u.bmm(A)).transpose(1, 2)  # 更新 v：v ← normalize(u^T A)
        u = _l2normalize(A.bmm(v).transpose(1, 2))  # 更新 u：u ← normalize(A v)
    sigma = u.bmm(A).bmm(v)  # (B, 1, 1)    # 近似计算最大奇异值 σ
    sub = sigma * u.transpose(1, 2).bmm(v.transpose(1, 2))  # 构造 rank-1 近似矩阵 σ · u · v^T
    sub = sub.view(B, C, H, W)  # reshape 回原始特征图形状
    return sub

def get_svd_matrix(batch_tensor, k=1):
    """
    对输入的 batch 特征图执行基于 SVD 的低秩分解，并重建前 k 个主导奇异分量。

    数学形式：
        对每个样本 X ∈ ℝ^{C×H×W}，
        先 reshape 为 X' ∈ ℝ^{C×(HW)}，
        再进行奇异值分解：
            X' = U Σ V^T
        最终重建低秩特征：
            Z = Σ_{i=1}^k σ_i · u_i · v_i^T

    参数说明：
        batch_tensor (torch.Tensor):
            输入特征张量，形状为 (B, C, H, W)
        k (int):
            保留的奇异值个数（即低秩近似的秩）
            k=1 表示仅保留最主要的 rank-1 特征结构

    返回：
        Z_l_batch (torch.Tensor):
            低秩重建后的特征张量，形状与输入一致 (B, C, H, W)

    作用：
        - 提取特征中能量最集中的主导结构
        - 抑制高频噪声与次要特征模式
        - 可用于特征净化、防御或特征级攻击建模
    """

    batch_size, channels, height, width = batch_tensor.shape
    Z_l_batch = torch.zeros_like(batch_tensor)  # 初始化输出张量，用于存放每个样本的低秩重建特征
    for b in range(batch_size): # 对 batch 中的每一个样本独立进行 SVD 分解
        reshaped_matrix = batch_tensor[b].view(channels, height * width)    # 将三维特征图展平为二维矩阵 (C, H*W)
        try:    # 对展平后的特征矩阵执行奇异值分解
            u, s, v = torch.linalg.svd(reshaped_matrix, full_matrices=True) # U: (C, C), S: (min(C, HW)), V: (HW, HW)
        except Exception as e:
            print("SVD failed on sample:", b)
            print(reshaped_matrix)
            raise e
        Z_l = torch.zeros_like(reshaped_matrix) # 初始化低秩重建矩阵
        for i in range(min(k, len(s))): # 仅使用前 k 个奇异值及其对应的奇异向量进行重建
            Z_l += s[i] * torch.outer(u[:, i], v[i, :]) # σ_i · u_i · v_i^T（rank-1 分量）
        Z_l_batch[b] = Z_l.view(channels, height, width)    # 将低秩矩阵 reshape 回原始特征图形状
    return Z_l_batch

def get_model_key_layer_idx(model, inputs, true_labels):
    """
    基于梯度范数的关键层选择函数。

    该函数通过一次前向 + 反向传播，计算模型中各可训练层
    权重参数的梯度 L2 范数，并返回梯度范数最大的层索引，
    该层可被视为对当前输入最敏感的“关键层”。

    数学形式：
        对每一层 l 的权重 W_l，计算：
            g_l = || ∂L / ∂W_l ||_2
        返回：
            l* = argmax_l g_l

    参数：
        model (torch.nn.Module):
            待分析的神经网络模型
        inputs (torch.Tensor):
            输入样本（通常为一个 batch）
        true_labels (torch.Tensor):
            对应的真实标签

    返回：
        max_grad_idx (int):
            梯度范数最大的层在 layers_list 中的索引
        max_grad_norm (float):
            该层对应的梯度范数（数值形式）

    作用：
        - 识别对当前样本最敏感的网络层
        - 可用于关键层攻击、特征扰动、层选择正则化等任务
    """
    layers_list = get_layers(model) # 获取模型中所有具有权重参数的层
    model.zero_grad()   # 清空历史梯度，避免梯度累积干扰结果
    outputs = model(inputs) # 前向传播
    loss = torch.nn.functional.cross_entropy(outputs, true_labels)  # 计算分类损失
    loss.backward() # 反向传播，计算各层梯度
    grad_norm_list = []
    for layer in layers_list:   # 遍历各层，计算权重梯度的 L2 范数
        if not hasattr(layer, "weight"):    # 跳过没有梯度或被冻结的层
            grad_norm_list.append(0.0)
            continue
        if layer.weight.grad is None:
            grad_norm_list.append(0.0)
            continue
        grad = layer.weight.grad
        grad_norm = torch.norm(grad, p=2).item()
        grad_norm_list.append(grad_norm)
    max_grad_norm = max(grad_norm_list) # 选取梯度范数最大的层
    max_grad_idx = grad_norm_list.index(max_grad_norm)
    return max_grad_idx, max_grad_norm

def get_model_output(model: BaseAuxModel,
                     inputs: torch.Tensor,
                     mode:str = None
                     ):
    """
    获取Avaliable_aux模型的输出
    """
    if model.mode in ["ensemble","normal"] or mode == "normal":
        return model.model(inputs)    # 直接继续核心模型前向传播
    else:   # 需要提取中间层特征再继续前向传播
        layer_outputs = get_layers_feature(model.model,model.name,
                                           inputs,model.layers_type)  # 获取模型的中间层特征
        x = layer_outputs[model.feature_layer_idx]

        # 如果是vit模型
        if any(keyword in model.name for keyword in ['deit', 'hierarchical', 'ensemble', 'T2t', 'swin', 'vit', 'tnt']):
            x1 = model.norm(x)
            if "conv_skip" in model.mode or "features_skip" in model.mode:
                x2 = model.aux_conv(x1)
            else:
                x2 = x1
            x3 = model.forward_head(x2)
            outputs = x3

        else:   # 对基于block的残差网络进行特殊处理
            if any(name in model.name for name in ["resnet"]) and model.layers_type == "block":  
                layers_list = get_layers(model.model, model.name, model.layers_type)
                layer = layers_list[model.feature_layer_idx]
                if model.feature_layer_idx >= 1:
                    identity = layer_outputs[model.feature_layer_idx-1]
                    if layer.downsample is not None:
                        identity = layer.downsample(identity)
                    x = x - identity    # 还原block的原始输出
            if "conv_skip" in model.mode or "features_skip" in model.mode:
                x0 = model.aux_conv(x)
            elif "conv_insert" in model.mode:
                x_ = model.aux_conv(x)
                x0 = model.under_features(x_)
            elif "svd_insert" in model.mode:
                x_ = get_svd_matrix(x, k=1) # svd分解
                x0 = model.under_features(x_)
            else:
                x0 = x

            if "densenet" in model.name.lower():    # 对densenet的特殊支持
                x1 = torch.nn.functional.adaptive_avg_pool2d(torch.relu(x0), (1, 1))
            else:
                x1 = model.avgpool(x0)
            x2 = torch.flatten(x1, 1)
            x3 = get_classifier_output(model,x2)
            outputs = x3
        return outputs