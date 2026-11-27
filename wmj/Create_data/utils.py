import torch
import torch.nn as nn
import subprocess

class ensemble_model(nn.Module):
    def __init__(self,models_list,
                 name="ensemble",
                 mode="ensemble",
                 feature_layer_idx=-1,
                 model_weight="default",
                 classes_num=1000,
                 loss_weight = 1):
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
            
    def __getitem__(self, index):
        return self.models[index]
    
    def __setitem__(self, index, value):
        self.models[index] = value
    
    def __delitem__(self, index):
        del self.models[index]

    def insert(self, index, value):
        self.models.insert(index, value)

    def forward(self,inputs):    #将多个模型封装集成成一个
        logits = torch.zeros((inputs.shape[0],1000), dtype=torch.double).to(inputs.device)
        for model in self.models:  #模型集成
            logit = model(inputs)
            logits += logit
        logits /= len(self.models)
        return logits
    
    def eval(self):
        for model in self.models: 
            model.eval()

class Normalizer_Model(nn.Module):
    """
    在原模型前增加一层输入归一化。

    用法：
        model = Normalizer_Model(model, std, mean)

    若 std 或 mean 为 None，则默认使用 ImageNet 统计量：
        mean = (0.485, 0.456, 0.406)
        std  = (0.229, 0.224, 0.225)

    注意：
        1. 输入张量 x 的取值范围默认应为 [0, 1]
        2. 输入形状应为 [B, C, H, W]
        3. 该包装不会改动原模型结构，只是在 forward 前做标准化
    """
    def __init__(self, model: nn.Module, std=None, mean=None):
        super().__init__()
        self.model = model

        # 默认使用 ImageNet 归一化参数
        if mean is None:
            mean = (0.485, 0.456, 0.406)
        if std is None:
            std = (0.229, 0.224, 0.225)

        # 转成 tensor，并 reshape 成可广播形式 [1, C, 1, 1]
        mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

        # 注册为 buffer，这样在 model.cuda() / model.to(device) 时会自动移动设备
        # 同时不会被当作可学习参数参与优化
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor):
        # 输入标准化
        x = (x - self.mean) / self.std

        # 送入原模型
        return self.model(x)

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

def accuracy(predictions,labels):   #准确率评估，预测结果与标签进行比对，返回准确率
    if predictions.dim() > 1:   #输入的不是处理后的一维分类结果
        result = torch.max(predictions.data,1)[1]    #返回每行最大值(概率最大)和其索引(预测分类结果)的tensor组成的列表
    else:
        result = predictions
        
    rights = result.eq(labels.data.view_as(result)).sum().item()   #判断预测结果与目标label一致的数量
    return rights/len(result)