import numpy as np
import torchvision
import matplotlib.pyplot as plt
import torch.nn.functional as F
import kornia as K
import torch
import os
import torch
import torch.nn as nn
import subprocess


from PIL import Image

from utils.loss_function import get_grad_mask
from dataset.artifitial_imgs import *
from model.get_layers_feature import get_model_output


class ensemble_model(nn.Module):
    def __init__(self,models_list,
                 name="ensemble",
                 mode="ensemble",
                 feature_layer_idx=-1,
                 model_weight="default",
                 classes_num=1000,
                 loss_weight=1):
        super(ensemble_model, self).__init__()
        if len(models_list) == 1:
            models_list[0].loss_weight = 1
        self.models = nn.ModuleList(models_list)
        self.name = name
        self.mode = mode
        self.feature_layer_idx = feature_layer_idx # 模型层数
        self.aux_model_weights = model_weight
        self.aux_classes_num = classes_num 
        self.loss_weight = loss_weight
        self.aux_parameters = []
        self.raw_forward = self.forward
        self.origin_name = ''.join([model.name for model in models_list])
        for model in models_list:
            if model.mode == "normal":
                self.aux_parameters.extend(model.parameters())
            else:
                self.aux_parameters.extend(model.aux_parameters)
            if hasattr(model,"get_random_features_idx"):
                model.feature_layer_idx = model.get_random_features_idx()    # 初始化模型
                # print(f"model:{model.name}: loss_weight:{model.loss_weight} layer:{model.feature_layer_idx} mode:{model.mode} ")
    
    def __getitem__(self, index):
        return self.self.models[index]
    
    def __setitem__(self, index, value):
        self.models[index] = value
    
    def __delitem__(self, index):
        del self.models[index]

    def insert(self, index, value):
        self.models.insert(index, value)

    def forward(self,inputs):    #将多个模型封装集成成一个
        logits = torch.zeros((inputs.shape[0],1000), dtype=torch.double).to(inputs.device)
        for model in self.models:  #模型集成
            logit = get_model_output(model,inputs) * model.loss_weight
            logits += logit
        return logits
    
    def eval(self):
        for model in self.models: 
            model.eval()
    
def get_gpu_memory_usage():
    """Returns a list of (used_memory, total_memory) tuples for each GPU."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,nounits,noheader'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            text=True
        )
        memory_usage = result.stdout.strip().split('\n')
        memory_usage = [tuple(map(int, x.split(', '))) for x in memory_usage]
        return memory_usage
    except subprocess.CalledProcessError as e:
        print(f"Error occurred: {e.stderr}")
        return []

def select_cuda_device(threshold=10000):
    """Selects a CUDA device with memory usage below the given threshold (in MB)."""
    memory_usage = get_gpu_memory_usage()  # 获取每个GPU的内存使用情况
    
    
    available_devices = [   # 查找内存使用小于阈值的可用设备
        i for i, (used, total) in enumerate(memory_usage) if (used < threshold)]
    
    all_devices = [    # 所有设备
        i for i, (used, total) in enumerate(memory_usage)]
    
    if available_devices:   # 选择内存使用最少的设备
        selected_device = min(available_devices, key=lambda i: memory_usage[i][0])
        print(f"Selected GPU: {selected_device}, Memory Used: {memory_usage[selected_device][0]} MB")
        return torch.device(f'cuda:{selected_device}')
    else:
        selected_device = min(all_devices, key=lambda i: memory_usage[i][0])
        print(f"No available GPU with memory usage below threshold. Using min GPU {selected_device} instead.")
        return torch.device(f'cuda:{selected_device}')

def normalize(x):
    """
    Normalizes a batch of images with size (batch_size, 3, height, width)
    by mean and std dev expected by PyTorch models
    """
    mean = torch.Tensor([0.485, 0.456, 0.406])
    std = torch.Tensor([0.229, 0.224, 0.225])
    try:
        return (x - mean.type_as(x)[None,:,None,None]) / std.type_as(x)[None,:,None,None]
    except Exception as reason:
        print(x)
        print(reason)
        raise

def load_uap(path, device):
    ext = os.path.splitext(path)[1].lower()

    if ext in [".pth", ".pt"]:  # 1. torch 保存的 .pth / .pt
        uap = torch.load(path, map_location=device)
        if isinstance(uap, np.ndarray):
            uap = torch.from_numpy(uap)
        return uap.to(device).float()

    elif ext == ".npy": # 2. numpy 保存的 .npy
        arr = np.load(path)
        return torch.tensor(arr, device=device, dtype=torch.float)

    elif ext == ".npz": # 3. numpy 打包文件 .npz
        data = np.load(path)
        if len(data.files) == 1:    # 如果只有一个 key（常见）
            arr = data[data.files[0]]
        else:   # 多个 key 时寻找常用名称
            
            for key in ["uap", "perturbation", "delta", "noise", "arr_0"]:
                if key in data:
                    arr = data[key]
                    break
            else:
                raise ValueError(
                    f"Cannot identify UAP key in npz file: {data.files}")
        return torch.tensor(arr, device=device, dtype=torch.float)
    
    else:   # 4. 其他情况：直接尝试 torch tensor 化
        arr = np.load(path)
        return torch.tensor(arr, device=device, dtype=torch.float)

def gkern(kernlen=21, nsig=3):
    """Returns a 2D Gaussian kernel array."""
    import scipy.stats as st

    x = np.linspace(-nsig, nsig, kernlen)
    kern1d = st.norm.pdf(x)
    kernel_raw = np.outer(kern1d, kern1d)
    kernel = kernel_raw / kernel_raw.sum()
    kernel = kernel.astype(np.float32)
    stack_kernel = np.stack([kernel, kernel, kernel]) # (3,kernlen,kernlen) 
    stack_kernels = np.stack([stack_kernel, stack_kernel, stack_kernel])    # (3，3,kernlen,kernlen) 
    return stack_kernels

def cutout(img,patch_num=1,length_ratio=0.1,device="cuda"):
    c = img.size(1)
    h = img.size(2)
    w = img.size(3)
    
    h_length = int(h * length_ratio / 2)  # 长度为图片的10%
    w_length = int(w * length_ratio / 2)

    mask = np.ones((1, c, h, w), np.float32)

    for n in range(patch_num):  # 生成多少个patch
        y = np.random.randint(h)    # 随机生成中心点坐标
        x = np.random.randint(w)

        y1 = np.clip(y - w_length // 2, 0, h)
        y2 = np.clip(y + w_length // 2, 0, h)
        x1 = np.clip(x - h_length // 2, 0, w)
        x2 = np.clip(x + h_length // 2, 0, w)

        mask[0, :, y1:y2, x1:x2] = 0.

    mask = torch.from_numpy(mask).to(device)
    mask = mask.expand_as(img)
    img = img * mask
    return img

def channel_shuffle(inputs, groups=3):
    channel_shuffler = torch.nn.ChannelShuffle(groups)
    aug_inputs = channel_shuffler(inputs)
    return aug_inputs

def local_shuffle(inputs, block_size=50):
    n, c, h, w = inputs.shape  # 获取图像尺寸

    # 创建打乱的索引
    h_blocks = (h + block_size - 1) // block_size  # 计算水平块数
    w_blocks = (w + block_size - 1) // block_size  # 计算垂直块数

    indices_h = torch.arange(h_blocks)  # 生成块序列
    indices_w = torch.arange(w_blocks)

    # 随机打乱块的索引
    indices_h = indices_h[torch.randperm(len(indices_h))]   # 随机重排
    indices_w = indices_w[torch.randperm(len(indices_w))]

    # 打乱图像
    shuffled_image = torch.zeros_like(inputs)

    for i, idx_h in enumerate(indices_h):
        for j, idx_w in enumerate(indices_w):

            target_start_h = i * block_size     # 获取目标块位置
            target_end_h = min(target_start_h + block_size, h)
            target_start_w = j * block_size
            target_end_w = min(target_start_w + block_size, w)

            start_h = idx_h * block_size    # 原始图像块的起点
            end_h = min(start_h + (target_end_h-target_start_h), h)    # 块的终点
            start_w = idx_w * block_size
            end_w = min(start_w + (target_end_w-target_start_w), w)

            block = inputs[:, :, start_h:end_h, start_w:end_w]  # 截取这一块,其面积小于等于目标块

            # 确保目标块尺寸等于裁剪块
            if target_end_h-target_start_h > end_h-start_h:
                target_end_h = target_start_h + (end_h-start_h)
            if target_end_w-target_start_w > end_w-start_w:
                target_end_w = target_start_w + (end_w-start_w)

            # print(f"{target_end_h-target_start_h},{target_end_w-target_start_w}")
            # print(block.shape)
            shuffled_image[:, :, target_start_h:target_end_h, target_start_w:target_end_w] = block

    return shuffled_image

def save_image(base_path,filename,images,labels=None):      #将np张量存储为图片
    if isinstance(images,torch.Tensor):
        images = images.detach().to("cpu")
        images = images.permute(0,2,3,1)
    if isinstance(labels,torch.Tensor):
        labels = labels.detach().to("cpu")
        labels = labels.numpy()
    images = np.uint8(images)   #取整，转换为图像数据
    if images.ndim == 4:
        if isinstance(labels,list): #标签以列表形式存储
            assert len(labels) == images.shape[0],f"图片数量为{images.shape[0]},与标签数量{len(labels)}不一致！"
            for idx,label in zip(range(images.shape[0]),labels):
                image = images[idx]
                if not os.path.exists(os.path.join(base_path,str(label))):
                    os.makedirs(os.path.join(base_path,str(label))) #创建标签目录
                path = os.path.join(base_path,str(label),filename)
                image = Image.fromarray(image)  #转换张量为pil图像对象
                file_name = f"{path}_{idx+1}"
                while os.path.exists(file_name):
                    # assert 0,f"文件{path}_{idx+1}.png 已存在！"
                    print(f"文件{file_name} 已存在！")
                    file_name = file_name + "_1"
                image.save(f"{file_name}.png", format="PNG")

        elif isinstance(labels,np.ndarray): #标签以np张量形式存储
            assert labels.shape[0] == images.shape[0],f"图片数量为{images.shape[0]},与标签数量{labels.shape[0]}不一致！"
            # print(f"正在保存{images.shape[0]}张图片，对应{labels[0]}个标签")
            for image_idx,label_idx in zip(range(images.shape[0]), range(labels.shape[0])):
                image = images[image_idx]
                label = labels[label_idx]
                if not os.path.exists(os.path.join(base_path,str(label))):
                    os.makedirs(os.path.join(base_path,str(label))) #创建标签目录
                path = os.path.join(base_path,str(label),filename)
                image = Image.fromarray(image)  #转换张量为pil图像对象
                file_name = f"{path}_{idx+1}"
                while os.path.exists(file_name):
                    # assert 0,f"文件{path}_{idx+1}.png 已存在！"
                    print(f"文件{file_name} 已存在！")
                    file_name = file_name + "_1"
                image.save(f"{file_name}.png", format="PNG")

        else:   #未输入可识别的标签
            for idx in range(images.shape[0]):
                image = images[idx]
                if labels:   # 如果有标签
                    if not os.path.exists(os.path.join(base_path,str(labels))):
                        os.makedirs(os.path.join(base_path,str(labels))) #创建标签目录
                    path = os.path.join(base_path,label,filename)
                    image = Image.fromarray(image)
                    file_name = f"{path}_{idx+1}"
                    while os.path.exists(file_name):
                        # assert 0,f"文件{path}_{idx+1}.png 已存在！"
                        print(f"文件{file_name} 已存在！")
                        file_name = file_name + "_1"
                    image.save(f"{file_name}.png", format="PNG")
                else:
                    if not os.path.exists(base_path):
                        os.makedirs(base_path) # 创建目录
                    path = os.path.join(base_path,filename)
                    image = Image.fromarray(image)
                    file_name = f"{path}_{idx+1}"
                    while os.path.exists(file_name):
                        # assert 0,f"文件{path}_{idx+1}.png 已存在！"
                        print(f"文件{file_name} 已存在！")
                        file_name = file_name + "_1"
                    image.save(f"{file_name}.png", format="PNG")

    elif images.ndim == 3:  #传入的是单张图片
        if labels:
            path = os.path.join(base_path,str(label),filename)
        else:
            path = os.path.join(base_path,filename)
        image = Image.fromarray(image)
        while os.path.exists(file_name):
            # assert 0,f"文件{path}_{idx+1}.png 已存在！"
            print(f"文件{file_name} 已存在！")
            file_name = file_name + "_1"
        image.save(f"{file_name}", format="PNG")
    else:
        assert 0 , f"张量形状为{images.shape}, 不符合输入要求"



        



