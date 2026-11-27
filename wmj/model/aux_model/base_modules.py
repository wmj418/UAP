import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange


_DEFAULT_STATS = {
    "IMAGENET": ([0.485, 0.456, 0.406],
                 [0.229, 0.224, 0.225]),
    "CIFAR10":  ([0.4914, 0.4822, 0.4465],
                 [0.2470, 0.2435, 0.2616]),
    "CIFAR100": ([0.5071, 0.4865, 0.4409],
                 [0.2673, 0.2564, 0.2762]),
}

class NormalizeLayer(nn.Module):
    """
    使用 nn.Parameter 的标准化层
    - mean / std 可作为模型参数保存
    - 是否可学习由 requires_grad 控制
    """
    def __init__(self, mean, std, learnable=False, eps=1e-6):
        super().__init__()

        mean = torch.as_tensor(mean).view(1, -1, 1, 1)
        std = torch.as_tensor(std).view(1, -1, 1, 1)

        self.mean = nn.Parameter(mean, requires_grad=learnable)
        self.std = nn.Parameter(std, requires_grad=learnable)

        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + self.eps)
    
    def extra_repr(self) -> str:
        mean = self.mean.detach().flatten().tolist()
        std = self.std.detach().flatten().tolist()
        return (
            f"mean={mean}, "
            f"std={std}"
        )
        
class GaussRandomNormalizer(nn.Module):
    """
    Gaussian 采样随机归一化层（Random Normalizer）
    
    功能：
    - 对输入 x 进行归一化：(x - mean) / (std + eps)
    - mean / std 可固定，也可每次随机采样
    - 如果 mean/std 为 None，则每次 forward 从指定分布采样
    - 不区分训练或评估模式，每次 forward 均可随机化
    
    参数:
    ----------
    mean_mu : 均值采样中心，None 表示每次 forward 都随机生成 mean
    mean_std : 均值采样标准差，仅在 mean_mu 为 None 时使用
    std_mu : std 采样中心，None 表示每次 forward 都随机生成 std
    std_std : std 采样标准差，仅在 std_mu 为 None 时使用
    eps : 避免除零的小常数
    num_channels : 输入 x 的通道数（C），用于生成 per-channel mean/std
    """
    def __init__(
        self,
        num_channels=3,
        mean_mu=None,
        mean_std=0.08,
        std_mu=None,
        std_std=0.08,
        eps=1e-6
    ):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps

        # mean/std 固定值或 None
        if mean_mu is not None:
            mean_mu = torch.as_tensor(mean_mu).view(1, num_channels, 1, 1)
            self.register_buffer("mean_mu", mean_mu)
        else:
            self.mean_mu = None

        if std_mu is not None:
            std_mu = torch.as_tensor(std_mu).view(1, num_channels, 1, 1)
            self.register_buffer("std_mu", std_mu)
        else:
            self.std_mu = None

        # 用于随机采样
        self.mean_std = mean_std
        self.std_std = std_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 处理 mean
        if self.mean_mu is None:
            # 每次 forward 随机采样 mean ~ N(0.5, mean_std)
            mean = torch.normal(0.5, self.mean_std, size=(1, self.num_channels, 1, 1), device=x.device)
        else:
            mean = self.mean_mu

        # 处理 std
        if self.std_mu is None:
            # 每次 forward 随机采样 std ~ N(0.75, std_std)
            std = torch.normal(0.75, self.std_std, size=(1, self.num_channels, 1, 1), device=x.device)
        else:
            std = self.std_mu

        return (x - mean) / (std + self.eps)

    def extra_repr(self) -> str:
        mean_repr = "random" if self.mean_mu is None else self.mean_mu.flatten().tolist()
        std_repr = "random" if self.std_mu is None else self.std_mu.flatten().tolist()
        return (
            f"random_mean_std={self.mean_std}, "
            f"random_std_std={self.std_std}"
        )
    
class TransformerHead(nn.Module):
    expansion = 1

    def __init__(self, token_dim, num_patches=196, num_classes=1000, stride=1):
        super(TransformerHead, self).__init__()
        self.token_dim = token_dim
        self.num_patches = num_patches
        self.num_classes = num_classes

        # To process patches
        self.conv = nn.Conv2d(self.token_dim, self.token_dim, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(self.token_dim)
        self.conv = nn.Conv2d(self.token_dim, self.token_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(self.token_dim)

        self.shortcut = nn.Sequential()
        if stride != 1 or self.token_dim != self.expansion * self.token_dim:
            self.shortcut = nn.Sequential(
                nn.Conv2d(self.token_dim, self.expansion * self.token_dim, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * self.token_dim)
            )

        self.token_fc = nn.Linear(self.token_dim, self.token_dim)

    def forward(self, x):
        """
            x : (B, num_patches + 1, D) -> (B, C=num_classes)
        """
        cls_token, patch_tokens = x[:, 0], x[:, 1:]
        size = int(math.sqrt(x.shape[1]))

        patch_tokens = rearrange(patch_tokens, 'b (h w) d -> b d h w', h=size, w=size)  # B, D, H, W
        features = F.relu(self.bn(self.conv(patch_tokens)))
        features = self.bn(self.conv(features))
        features += self.shortcut(patch_tokens)
        features = F.relu(features)
        patch_tokens = F.avg_pool2d(features, 14).view(-1, self.token_dim)
        cls_token = self.token_fc(cls_token)

        out = patch_tokens + cls_token

        return out
    
class BaseAuxModel(nn.Module):
    name: str
    loss_weight: float
    feature_layer_idx: int
    layers_type: str
    mode: str
    

def build_normalizer(train_dataset: str, 
                     model_name: str,
                     mode: str) -> nn.Module:
    """
    根据指定的数据集、模型名称和归一化模式创建相应的归一化层。

    该函数根据输入的模型名称和数据集，返回适当的归一化层（如 `NormalizeLayer` 或 `GaussRandomNormalizer`）。
    根据所选的模式（`normal` 或 `random`），分别返回标准归一化层或随机高斯归一化层。

    参数：
    - train_dataset (str): 训练数据集的名称（例如 'CIFAR10', 'IMAGENET' 等）。
    - model_name (str): 模型名称，可能影响归一化的参数（例如 'TNT' 模型）。
    - mode (str): 归一化的模式，支持的值包括 "normal" 和 "random"。

    返回：
    - nn.Module: 返回对应模式的归一化层。

    异常：
    - 如果提供的 `mode` 是未知的，抛出 `ValueError` 异常。
    """
    name = model_name.lower()   # 将模型名称转换为小写字母以进行不区分大小写的匹配

    # 如果模型名称中包含 "tnt"，使用 TNT 模型特定的均值和标准差 (0.5, 0.5, 0.5)
    #if any(keyword in name for keyword in ['tnt']):
   #     mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

    if name.startswith("vit_base_patch16_224"):
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
    elif "tnt" in name:
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
    else:   # 否则根据数据集选择默认的均值和标准差
        mean, std = _DEFAULT_STATS.get(train_dataset.upper(), _DEFAULT_STATS["IMAGENET"])

    if mode in ["normal"]:  # 根据 `mode` 参数决定使用哪种归一化方式
        # 正常的标准化，使用给定的均值和标准差
        return NormalizeLayer(mean, std)
    elif mode in ["random"]:    # 随机高斯归一化，生成一个随机的归一化层
        return GaussRandomNormalizer()
    else:   # 如果传入的 mode 不是支持的值，抛出异常
        raise ValueError(f"未知的 normalizer 类型: {mode}!")