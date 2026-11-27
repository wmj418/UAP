import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models.inception as inception
import torchvision.models.resnet as resnet 


from torchvision.models.googlenet import BasicConv2d, Inception, InceptionAux
from timm import create_model

inception_modules = [inception.InceptionA, inception.InceptionB, inception.InceptionC, inception.InceptionD, inception.InceptionE]
googlenet_modules = [BasicConv2d, Inception, InceptionAux]
resnet_modules = [resnet.Bottleneck,resnet.BasicBlock]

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

def get_layers(model, name=None, layers_type=None):
    if layers_type == None:
        layers_type = model.layers_type

    if name == None:
        name = model.name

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
        assert 0,f"{layers_type}未定义"
    if hasattr(model,"feature_layer_idx"):  # 如果没有这个属性就是自然模型
        if model.feature_layer_idx < 0: # 将负数转换为正数
            feature_layer_idx = len(layers_list) + model.feature_layer_idx + 1 
        else:
            feature_layer_idx = model.feature_layer_idx + 1
    else:
        model.feature_layer_idx = len(layers_list) - 1  # 设置模型默认层数
        feature_layer_idx = len(layers_list) + model.feature_layer_idx + 1 
    return layers_list[0:feature_layer_idx]    # 只返回模型所需要的


def get_layer_output(model, 
                     inputs, 
                     mode="normal", 
                     layers_type=None, 
                     relu=True): 
    layers_type = layers_type if layers_type is not None else model.layers_type
    remove_handles = []
    activations = []

    def activation_recorder_hook(self, inputs, output):
        activations.append(output)
        return None

    layers_list = get_layers(model,None,layers_type)
    for layer in layers_list:   # 注册一个前向传播钩子到模型中的每个层
        if layers_type in ["conv","block","transformer","transformer_norm2"]:
            handle = layer.register_forward_hook(activation_recorder_hook)
        else:
            raise ValueError(f"不支持的layers_type：{layers_type}！")
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()

    # 运行模型的原始前向传播
    if hasattr(model, "raw_forward") and mode == "normal":
        model.raw_forward(inputs)
    else:
        model(inputs)

    for handle in remove_handles:   # 取消之前注册的钩子函数
        handle.remove()

    if relu:
        if model.layers_type == "conv": # 如果是提取卷积层，补上relu
            activations = [F.relu(activation) for activation in activations]
    
    if "CLIP" in layers_type:
        activations = [activation[0] for activation in activations] # 它的注意力模块返回两个元素，只要一个
    
    return activations

def get_vit_layer_attn(model, 
                       inputs, 
                       mode="normal",
                       soft = True
                       ):
    """
    获取ViT模型各层的注意力（Attention）和QKV值（activations）。

    参数:
        model: ViT模型实例。
        inputs: 输入张量，形状通常为 (B, C, H, W)。
        mode: "normal" 或其他，控制调用的前向方法。如果模型有 raw_forward 方法且 mode=="normal"，
              使用 raw_forward，否则使用常规 forward。

    返回:
        activations: 每层的 key 激活值，形状调整后为 (B, 1, token_num-1, D), 根据soft参数决定是否softmax。
        attns: [[Questions],[Keys],[Values]]
    """
    
    layers_type = "attn"    # 针对注意力进行提取
    remove_handles = [] # 存储钩子句柄，以便最后移除
    activations = [[],[],[]]    # 存储每层的注意力，QKV三个列表
    attns = []  # 存储每层的注意力矩阵

    # 定义钩子函数，用于捕获每层的 QKV 和注意力
    def vit_hook(m, i, o): 
        """
        前向钩子函数：
        m: 模块（即ViT中的某个注意力层）
        i: 模块输入（tuple），取第一个元素作为输入张量
        o: 模块输出（未使用）
        """
        
        i = i[0]  # 从输入 tuple 中取出张量
        B, N, C = i.shape  # B: batch size, N: token 数量, C: embedding维度

        # 计算 QKV 矩阵并调整形状
        qkv = (
            m.qkv(i)  # (B, N, 3*C) 线性层生成 QKV
            .reshape(B, N, 3, m.num_heads, C // m.num_heads)  # 分离 Q/K/V，(B, N, 3, heads, head_dim)
            .permute(2, 0, 3, 1, 4)  # 调整维度顺序: (3, B, heads, N, head_dim)
        )

        # 分别提取 Q、K、V,并保存
        q, k, v = qkv[0], qkv[1], qkv[2]  # 每个形状: (B, heads, N, head_dim)
        activations[0].append(q)
        activations[1].append(k)
        activations[2].append(v) 

        # 计算注意力分数 (scaled dot-product attention)
        attn = torch.einsum("bhid,bhjd->bhij", q, k) / (q.shape[-1] ** 0.5)  # (B, heads, N, N)
        if soft:
            attn = attn.softmax(dim=-1)  # 对 token 维度做 softmax
        attns.append(attn)  # 保存注意力矩阵
        return None  # 钩子函数不改变前向输出

    layers_list = get_layers(model, None, layers_type)  # 获取模型中需要注册钩子的层
    for layer in layers_list:   # 对每一层注册前向钩子
        handle = layer.register_forward_hook(vit_hook)
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()
    if hasattr(model, "raw_forward") and mode == "normal":  # 根据 mode 选择调用 raw_forward 或普通 forward
        model.raw_forward(inputs)
    else:
        model(inputs)

    for handle in remove_handles:   # 移除所有注册的钩子
        handle.remove()
        
    return activations, attns  # 返回每层 key 激活值和注意力矩阵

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
    if hasattr(model, "raw_forward") and mode == "normal":
        model.raw_forward(inputs)
    else:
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
    if mode == "normal":
        model.raw_forward(inputs)
    else:
        model(inputs)    
    for handle in remove_handles:
        handle.remove() # 取消之前注册的钩子函数
    return grads

def get_classifier_output(model,x): # 传统模型的代码
    if "classifier" in model.mode:
        return model.new_classifier(x)
    else:
        if ("vgg" in model.name) or ("alexnet" in model.name):
            return model.classifier(x)
        elif "inception_v3" in model.name or "resnet" in model.name or "googlenet" in model.name:
            return model.fc(x)
        elif any(keyword in model.name for keyword in ['deit', 'hierarchical', 'ensemble', 'T2t', 'swin', 'vit', 'tnt']):
            return model.head(x)
        else:
            assert 0, f"输入的模型参数{model.name}无效！"
    
def _l2normalize(v, eps=1e-10):
    return v / (torch.norm(v,dim=2,keepdim=True) + eps)

#Power Iteration as SVD substitute for accleration
def get_svd_matrix_fast(matrix, iter=10):
    B, C, H, W = matrix.size()
    A = matrix.view(B, C, H * W)
    
    u = torch.FloatTensor(1, A.size(1)).normal_(0, 1).view(1,1,A.size(1)).repeat(A.size(0),1,1).to(A)
    v = torch.FloatTensor(A.size(2),1).normal_(0, 1).view(1,A.size(2),1).repeat(A.size(0),1,1).to(A)
    for _ in range(iter):
      v = _l2normalize(u.bmm(A)).transpose(1,2)
      u = _l2normalize(A.bmm(v).transpose(1,2))
    sigma = u.bmm(A).bmm(v)
    sub = sigma * u.transpose(1,2).bmm(v.transpose(1,2))
    sub = sub.view(B, C, H, W)
    return sub

def get_svd_matrix(batch_tensor, k=1):
    # if k == 1:
    #     return get_svd_matrix_fast(batch_tensor, iter=10)
    batch_size, channels, height, width = batch_tensor.shape
    Z_l_batch = torch.zeros_like(batch_tensor)  # 初始化一个与输入形状相同的张量

    for b in range(batch_size):  # 遍历每张图片
        reshaped_matrix = batch_tensor[b].view(channels, height * width)  # 将图像展平为二维矩阵
        try:
            u, s, v = torch.linalg.svd(reshaped_matrix, full_matrices=True)    # 对展平后的矩阵执行 SVD
            print(f"奇异值的数量为：{len(s)}")
        except:
            print(reshaped_matrix)
            raise
        Z_l = torch.zeros_like(reshaped_matrix)  # 初始化分解特征矩阵

        # 使用前 k 个奇异值计算分解特征
        for i in range(min(k, len(s))):  # 确保 k 不超过奇异值的数量
            Z_l += s[i] * torch.outer(u[:, i], v[i, :])  # 计算外积
        Z_l_batch[b] = Z_l.view(channels, height, width)    # 将分解特征矩阵重新调整回原始形状
    return Z_l_batch      

def get_model_output(model,inputs,mode=None):
    if model.mode == "ensemble" or model.mode == "normal" or mode == "normal" or model.feature_layer_idx == -1:
        return model.raw_forward(inputs)
    else:
        layer_outputs = get_layer_output(model,inputs)
        x = layer_outputs[model.feature_layer_idx]

        # 如果是vit模型
        if any(keyword in model.name for keyword in ['deit', 'hierarchical', 'ensemble', 'T2t', 'swin', 'vit', 'tnt']):
            x1 = model.norm(x)
            if "conv_skip" in model.mode or "features_skip" in model.mode:
                x2 = model.aux_conv(x1)
            else:
                x2 = x1
            x3 = model.forward_head(x2)
            # x2_1 = model.pool(x1)
            # x2_2 = model.fc_norm(x2_1)
            # x3 = model.head_drop(x2_2)
            # x4 = get_classifier_output(model,x3)
            outputs = x3

        else:   # 对基于block的残差网络进行特殊处理
            if any(name in model.name for name in ["resnet"]) and model.layers_type == "block":  
                layers_list = get_layers(model)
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

            x1 = model.avgpool(x0)
            x2 = torch.flatten(x1, 1)
            x3 = get_classifier_output(model,x2)
            outputs = x3
        return outputs
    
def get_model_key_layer_idx(model,inputs,true_labels):
    layers_list = get_layers(model)

    outputs = model(inputs)
    loss = torch.nn.functional.cross_entropy(outputs, true_labels)
    loss.backward()
    grad_norm_list = []

    for i,layer in enumerate(layers_list):
        grad = layer.weight.grad
        grad_norm = torch.norm(grad, p=2)
        grad_norm_list.append(grad_norm)
        # print(f"第{i}层的梯度为{grad_norm}")

    max_grad_norm = max(grad_norm_list)
    max_grad_idx = grad_norm_list.index(max_grad_norm)

    # min_grad_norm = min(grad_norm_list)
    # min_grad_idx = grad_norm_list.index(min_grad_norm)

    return (max_grad_idx,max(grad_norm_list))