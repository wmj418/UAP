import math

import copy
import torch
import torch.nn as nn


from typing import Optional, Union
from torch.utils.data import Dataset, DataLoader


from model.scale_weight import all_prune, all_scale
from .utils.get_aux_outputs import get_model_output, get_layers, get_layers_feature
from .utils.aux_trainer.trainer import load_weight
from .base_modules import BaseAuxModel, TransformerHead, build_normalizer


class VariableForwardAuxModel(BaseAuxModel):
    """
    对任意图像分类模型的透明包装类，实现由参数决定的可变前向传播。

    功能：
    - 根据数据集自动添加 normalizer
    - 根据参数自动修改前向传播路径，无需手工定义
    - 根据 mode 构建辅助卷积层 / 通道变换 / 分类器等
    - 支持蒸馏、剪枝、权重缩放等配置
    - 尽量保持和原始模型一致的使用方式

    特性：
    - 任何属性访问（除model）会优先访问核心模型的对应属性，
        核心模型没有该属性时才会查找外部包装class的属性
    。。。。。。
    """

    def __init__(self,
                 model: nn.Module,
                 model_name: Optional[str] = None,
                 normalizer: Optional[nn.Module] = None,
                 model_mode: str = "normal",          # 模型类别：normal / 各种 aux 模式
                 train_epochs: int = 20,               # 训练轮数 
                 train_dataset: str = "IMAGENET",     # 训练数据集
                 train_dataloader: DataLoader = None,  # 训练数据加载器
                 val_dataloader: DataLoader = None,  # 验证数据加载器
                 train_mode: str = "pretrained",      # 辅助模型训练方式
                 model_teacher_mode: str = "raw",     # 教师模型类别
                 model_teacher_train_mode: Optional[str] = None,  # 教师模型训练类别
                 truncate_layer_rate: float = 1.0,    # 截断比例 alpha（只用于计算损失）
                 model_prune_rate: float = 1.0,       # 裁剪比例 beta
                 aux_classes_num: int = 1000,         # 辅助分类器类别数
                 loss_weight: float = 1.0,            # 损失权重
                 layers_type: str = "auto",           # 层类别（conv / block / transformer / CLIP / auto）
                 adv_train_epsilon: float = 0.0,      # 对抗训练扰动强度
                 distillation_alpha: float = 0.2,     # 蒸馏软标签权重
                 inputs_size: int = 224,              # 输入尺寸
                 load_aux_weights = True,             # 加载辅助模型权重
                 random_weights: bool = False,        # 是否随机权重   
                 aux_models_weight_path = None,        # 辅助模型权重路径
                 device: Optional[Union[str, torch.device]] = None,
                 ):
        super().__init__()

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.VIT_KEYWORDS = ['deit', 't2t', 'vit']

        # ========== 1. 处理基础模型与 normalizer ==========

        # 定义 _get_layers() 所需的参数
        if isinstance(model, VariableForwardAuxModel):    # 继承其内部 model / normalizer / name / layers_type
            self.model = copy.deepcopy(model.model) # 深拷贝基础模型，避免修改原模型（用于实际前向传播）
            self.name = model.name
            self.layers_type = model.layers_type
            if normalizer is None:
                normalizer = model.normalizer
        else:
            assert model_name is not None, "未初始化的原始模型名称不能为空"
            self.model = copy.deepcopy(model)  # 仅包装普通模型（用于实际前向传播）
            self.name = model_name
            self.layers_type = self._infer_layers_type(layers_type, self.name)

        # 根据输入参数自动或手动绑定normalizer，无需对输入做额外的预处理
        if isinstance(normalizer, nn.Module):
            self.normalizer = normalizer
        elif isinstance(normalizer, str):
            self.normalizer = self._build_normalizer(train_dataset, self.name, mode=normalizer)
        elif normalizer is None:
            self.normalizer = self._build_normalizer(train_dataset, self.name, mode="normal")
        else:
            raise TypeError(f"Unsupported normalizer type: {type(normalizer)}")

        self.to(self.device)    # 把当前包装器整体搬到指定设备

        # ========== 2. 基础属性记录 ==========
        self.train_dataset = train_dataset
        self.mode = model_mode
        self.train_mode = train_mode
        self.loss_weight = loss_weight
        self.random_weights = random_weights
        self.inputs_size = inputs_size
        self.train_epochs = train_epochs

        # 统一获取模型层列表，用于后续裁剪与参数选择
        self._layers = self._get_layers()
        self.all_features_num = len(self._layers)
        self.feature_layer_idx = self.all_features_num - 1  # 默认使用所有层

        if self.mode == "normal":   # normal 模式：只当作普通模型加个 normalizer
            self.truncate_layer_rate = truncate_layer_rate
            self.forward = self._normal_forward   # 设置前向传播为正常前向传播（归一化+获取核心模型输出）
            self.aux_parameters = list(self.model.parameters()) # 默认辅助参数就是整个模型参数

        else:   # aux 模式：构建辅助模型相关属性
            if self.mode == "shuffle":  # 针对shuff模型独立处理
                self.__dict__["raw_model"] = model.raw_model   # 保存原始辅助模型作为教师模型
            else:
                self.__dict__["raw_model"] = copy.deepcopy(model)   # 保存原始辅助模型作为教师模型
            model_prune_rate = float(model_prune_rate)
            if not 0.0 <= model_prune_rate <= 1.0:
                raise ValueError(f"无效的辅助模型裁剪率: {model_prune_rate}")
            self.prune_rate = model_prune_rate#具体剪枝
            self.feature_layer_idx = math.floor(float(self.prune_rate) * (self.all_features_num - 1))
            
            self.name = f"{self.name}_{self.mode}_aux({self.feature_layer_idx})"
            self.classes_num = aux_classes_num
            self.teacher_mode = model_teacher_mode
            self.teacher_train_mode = model_teacher_train_mode

            self.adv_train_epsilon = adv_train_epsilon
            self.distillation_alpha = distillation_alpha

            self.forward = self._aux_forward   # 设置前向传播为辅助模型前向传播（归一化+获取层特征+计算后续层前向传播）   

            # 构建辅助模块并加载权重
            self.get_aux_module()
            if load_aux_weights:
                self.get_aux_weight(self.random_weights,
                                    train_dataloader,
                                    val_dataloader,
                                    aux_models_weight_path
                                    )

    # =========================================================
    # 内部工具函数
    # =========================================================

    def _build_normalizer(self, 
                          train_dataset: str, 
                          model_name: str,
                          mode: str
                          ) -> nn.Module:
        return build_normalizer(train_dataset,model_name,mode)

    def _infer_layers_type(self, layers_type: str, name: str) -> str:
        if layers_type != "auto":
            if layers_type in ("conv", "block", "transformer", "CLIP"):
                return layers_type
            raise ValueError(f"未知的层类别: {layers_type}")

        lname = name.lower()
        if any(k in lname for k in ("vgg", "alexnet")):
            return "conv"
        if any(k in lname for k in ("resnet", "googlenet", "inception")):
            return "block"
        if any(k in lname for k in self.VIT_KEYWORDS):
            return "transformer"
        if "clip" in lname:
            return "CLIP"

        print(f"未知的模型类别 {name}，默认使用 conv 类型")
        return "conv"

    def _get_layers(self):
        """统一封装 get_layers 调用，避免各处参数不一致。"""
        return get_layers(self.model, self.name, self.layers_type)

    def _normal_forward(self, x: torch.Tensor) -> torch.Tensor:
        """归一化 + 正常模型前向。"""
        x = self.normalizer(x)
        x = self.model(x)
        return x
    
    def _aux_forward(self, x: torch.Tensor) -> torch.Tensor:
        """归一化 + 辅助模型前向传播。"""
        x = self.normalizer(x)
        x = get_model_output(self, x, self.mode)  # 获取核心模型归一化后的输出
        return x

    def _get_backbone_type(self) -> str:
        """根据 name 解析骨干网络类型。"""
        name = self.name.lower()
        if 'alexnet' in name:
            return 'alexnet'
        if 'vgg' in name:
            return 'vgg'
        if 'resnet' in name:
            return 'resnet'
        if 'googlenet' in name:
            return 'googlenet'
        if 'inception' in name:
            return 'inception'
        if 'densenet' in name:
            return 'densenet'
        if any(k in name for k in self.VIT_KEYWORDS):
            return 'vit_like'
        raise ValueError(f"无效的模型类型 {self.name}")

    def _test_layer_output(self, input_size: int | None = None):
        """
        测试目标层的输出特征：
        1. 构造随机输入
        2. 调用 get_layer_output
        3. 返回 feature_layer_idx 对应的特征
        """
        size = input_size or getattr(self, "inputs_size", 224)
        inputs = torch.randn(1, 3, size, size, device=self.device)
        test_layer_outputs = get_layers_feature(self.model, self.name, inputs, 
                                                layers_type=self.layers_type,)
        return test_layer_outputs[self.feature_layer_idx]

    def _get_fc_in_features(self):
        """
        统一从模型中拿分类层输入维度，按需要扩展。
        优先从 self.model 上取；如果没有 self.model，就直接从 self 取。
        """
        model = getattr(self, "model", self)

        if hasattr(model, "fc"):
            return model.fc.in_features
        if hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
            return model.classifier.in_features

        raise ValueError(f"无法从 {self.name} 解析分类层输入维度")

    # =========================================================
    # 辅助模块与权重相关
    # =========================================================
    
    def build_skip_conv(self):
        """
        原 create_skip_conv(aux_model) 的类方法版本。
        返回一个 nn.Sequential，你可以在外部：
            self.aux_conv = self.build_skip_conv()
        同时内部也实现了self.aux_conv属性的添加。
        """
        backbone = self._get_backbone_type()
        x_test = self._test_layer_output()
        in_ch = x_test.shape[1]

        if backbone == "alexnet":
            out_ch = 256
            pool = nn.MaxPool2d(kernel_size=3, stride=2)
        elif backbone == "vgg":
            out_ch = 512
            pool = nn.MaxPool2d(kernel_size=2, stride=2)
        elif backbone in {"resnet", "googlenet", "inception"}:
            out_ch = self._get_fc_in_features()
            pool = nn.MaxPool2d(kernel_size=2, stride=2)
        else:
            raise ValueError(f"{self.name} 的 skip_conv 尚未实现")

        aux_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=3,
            padding=1,
            bias=True
        ).to(self.device)

        seq = nn.Sequential(
            aux_conv,
            nn.ReLU(inplace=True),
            pool
        )
        aux_conv = seq 
        return aux_conv
    
    def build_under_feature(self):
        """
        用于根据不同的 backbone 类型以及模型的feature_layer_idx属性，返回截断后的卷积层序列。

        该方法根据模型类型（backbone）构建相应的卷积层序列并返回。
        目前支持的模型有：
        - alexnet
        - vgg
        - 暂不支持 resnet 和 googlenet

        返回：
            torch.nn.Module：根据模型类型截断后的卷积层模块。
        """

        # 获取当前模型的backbone类型
        backbone = self._get_backbone_type()
        if backbone == "alexnet":
            model_conv_list = [1, 3, 3, 2, 2, 2]    # 模型中每个block内卷积层的数量。
            feature_layers = self.model.features    # 模型的特征提取器sequences

        elif backbone == "vgg":
            model_conv_list = [1, 2, 3, 2, 3, 2, 2, 2,
                            3, 2, 2, 2, 3, 2, 2, 2]
            feature_layers = self.model.features

        elif backbone in {"resnet", "googlenet"}:   # 对于ResNet和GoogLeNet，暂不支持，直接抛出异常
            raise ValueError(f"{self.name} 相关功能暂未实现")
        
        else:   # 如果遇到其他未知的模型类型，抛出异常
            raise ValueError(f"无效的模型类型 {self.name}")
        
        layer_num = sum(model_conv_list[:self.feature_layer_idx + 1])   # 计算特定卷积层前的层总数
        return feature_layers[layer_num:]  # 从模型特征提取器sequences中取出后续的层

    def build_insert_conv(self):
        """
        创建并返回一个插入式卷积层（`aux_conv`），用于在指定位置插入卷积操作。
        返回一个 nn.Sequential（包含卷积层、激活函数和池化层）。

        该方法根据不同的 backbone 模型（如 alexnet, vgg, resnet, googlenet 等）自动调整
        插入卷积层的输入通道数和输出通道数，以及池化层的配置。
        该方法似乎存在问题,已废弃.

        返回：
            nn.Sequential：包含插入卷积层、ReLU 激活函数和池化层的序列模块。
        """

        backbone = self._get_backbone_type()    # 获取当前模型的backbone类型

        # 根据不同的backbone，获取一个测试输入的形状(还不支持其他形状,待完善)
        if backbone in {"alexnet", "vgg", "resnet", "googlenet"}:
            x_test = self._test_layer_output(input_size=224)
        else:
            x_test = self._test_layer_output()

        in_ch = x_test.shape[1] # 获取输入的通道数

        # 根据不同的模型设置输出通道数（out_ch）和池化层配置
        if backbone == "alexnet":
            model_conv_shape_list = [64, 192, 384, 256, 256]    # AlexNet的卷积层输出通道数
            out_ch = model_conv_shape_list[self.feature_layer_idx]
            # 使用3x3的池化层，步幅为2
            pool = nn.MaxPool2d(kernel_size=3, stride=2)

        elif backbone == "vgg":
            out_ch = 512    # VGG模型的输出通道数固定为512
            pool = nn.MaxPool2d(kernel_size=2, stride=2)    # 使用2x2的池化层，步幅为2

        elif backbone in {"resnet", "googlenet", "inception"}:
            out_ch = self._get_fc_in_features() # 对于ResNet、GoogLeNet、Inception等模型，使用FC层的输入特征数作为输出通道数
            pool = nn.MaxPool2d(kernel_size=2, stride=2)    # 使用2x2的池化层，步幅为2

        else:
            # 如果backbone不在已支持的列表中，抛出异常
            raise ValueError(f"{self.name} 的 insert_conv 尚未实现")

        # 定义插入的卷积层
        aux_conv = nn.Conv2d(
            in_channels=in_ch,  # 输入通道数（从x_test中得到）
            out_channels=out_ch,  # 输出通道数（根据backbone和配置确定）
            kernel_size=3,  # 卷积核大小为3x3
            padding=1,  # 保持输出大小不变
            bias=True  # 卷积层是否包含偏置
        ).to(self.device)  # 将卷积层移到指定设备（如GPU）

        # 创建一个包含卷积层、ReLU激活函数和池化层的序列模块
        aux_conv_seq = nn.Sequential(
            aux_conv,  # 插入的卷积层
            nn.ReLU(inplace=True),  # ReLU激活函数，inplace=True表示原地修改
            pool  # 池化层
        )

        # 返回构建的卷积序列模块
        return aux_conv_seq

    def build_channel_conv(self):
        """
        原 create_channel_conv(aux_model) 的类方法版本。
        创建残差连接用的 1x1 卷积或者 TransformerHead。
        """
        x_test = self._test_layer_output()
        in_ch = x_test.shape[1]
        backbone = self._get_backbone_type()

        if backbone == "alexnet":
            out_ch = 256
        elif backbone == "vgg":
            out_ch = 512
        elif backbone in {"resnet", "googlenet", "inception"}:
            out_ch = self._get_fc_in_features()
        elif backbone == "densenet":
            out_ch = self.classifier.in_features
        elif backbone == "vit_like":
            # 这里沿用你原来的设计
            channel_conv = TransformerHead(self.embed_dim).to(self.device)
            self.channel_conv = channel_conv
            return channel_conv
        else:
            raise ValueError(f"模型 {self.name} 未知")

        channel_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1).to(self.device)
        self.channel_conv = channel_conv
        return channel_conv
    
    def build_classifier(self):
        """
        原 create_classifier(aux_model) 的类方法版本。
        根据当前配置构造新的分类器并返回。
        """
        backbone = self._get_backbone_type()

        if backbone == "vit_like":
            in_features = self.model.head.in_features
            new_classifier = nn.Linear(in_features, self.classes_num).to(self.device)
            self.new_classifier = new_classifier
            return new_classifier
        else:
            # 模拟辅助前向传播获取实际输入尺寸
            x_test = self._test_layer_output()    # 获取目标层测试输出
            mode = (getattr(self, "mode", "") or "")
            if "conv_skip" in mode or "features_skip" in mode:
                x_test = self.aux_conv(x_test)
            elif "conv_insert" in mode:
                x_test = self.under_features(self.aux_conv(x_test))
            elif "svd_insert" in mode:
                from .utils.get_aux_outputs import get_svd_matrix
                x_test = self.under_features(get_svd_matrix(x_test, k=1))
            x_test = self.avgpool(x_test)
            x_test = torch.flatten(x_test, 1)   # [B, C]
            in_features = x_test.shape[1]   # 获取实际输入尺寸

            if backbone == "alexnet":
                new_classifier = copy.deepcopy(self.classifier)
                new_classifier[1] = nn.Linear(in_features, 4096).to(self.device)
                if hasattr(new_classifier[-1], "in_features"):
                    new_classifier[-1] = nn.Linear(new_classifier[-1].in_features, self.classes_num).to(self.device)
            elif backbone == "vgg":
                new_classifier = copy.deepcopy(self.classifier)
                new_classifier[0] = nn.Linear(in_features, 4096).to(self.device)
                if hasattr(new_classifier[-1], "in_features"):
                    new_classifier[-1] = nn.Linear(new_classifier[-1].in_features, self.classes_num).to(self.device)
            else:   # ResNet / GoogLeNet 等
                new_classifier = nn.Linear(in_features, self.classes_num).to(self.device)
            
            self.new_classifier = new_classifier
            return new_classifier
    
    def get_aux_module(self):
        """根据 mode 构建辅助卷积 / 通道变换 / 分类器等模块。"""
        mode = self.mode

        if "conv_skip" in mode: # 跳跃卷积：使用一个简单卷积层替代以跳过后续的多个层
            self.aux_conv = self.build_skip_conv()
        if "conv_insert" in mode:   # 插入卷积：改写后续卷积结构
            self.aux_conv = self.build_insert_conv()
            self.under_features = self.build_under_feature()
        if "svd_insert" in mode:    # 2. 在特定层插入一个SVD分解操作
            self.under_features = self.build_under_feature()    # 返回的是后半段卷积层序列
        if "features_skip" in mode: # 3. 在特定层裁剪掉后续特征层,直接插入一个channel对齐并连接到分类层
            self.aux_conv = self.build_channel_conv()
        if "classifier" in mode:    # 构建辅助模型的分类器
            self.aux_classifier = self.build_classifier()
        self.aux_parameters = self.get_model_parameters()    # 重新整理辅助参数表

    def get_aux_weight(self, 
                       random_weights: bool,
                       train_dataloader: DataLoader = None,
                       val_dataloader:  DataLoader = None,
                       aux_models_weight_path = "aux_models_weight"
                       ):
        """加载辅助权重、剪枝与权重缩放等。"""
        # 是否需要教师模型
        if any(k in self.train_mode for k in ("distillation", "diff")) or ("SASD" in self.mode):
            if "SASD" in self.mode: # SASD 情况下，教师模型类型与学生一致（一般不用）
                self.teacher_mode = self.mode.replace("SASD", "all")
        else:
            self.teacher_train_mode = None

        if random_weights is True:
            print("随机生成权重")
        else:
            load_weight(self, 
                        self.mode,
                        train_dataloader,
                        val_dataloader,
                        aux_models_weight_path
                        )
        if "ws" in self.mode:   # 权重缩放（SASD）
            print("进行权重缩放操作")
            self.model = all_scale(self.model, 0.93)
        if "wp" in self.mode:   # 剪枝
            print("进行剪枝操作")
            self.model = all_prune(self.model, 0.07)

    def get_model_parameters(self):
        """
        手动整理辅助训练需要的参数：
        - 指定层之前的 feature 参数
        - 辅助卷积、通道变换等模块参数
        - 分类器或原始 fc/classifier 参数
        """
        
        if self.mode == "normal":   # normal 模式下，直接正常返回参数
            return list(self.model.parameters())

        aux_parameters = []
        layers_list = self._layers

        # feature 部分参数
        if not hasattr(self, "get_random_features_idx"):
            if self.feature_layer_idx >= 0:
                idx_range = range(self.feature_layer_idx + 1)
            else:
                idx_range = range(len(layers_list) + self.feature_layer_idx + 1)
            for i in idx_range:
                aux_parameters.extend(layers_list[i].parameters())
        else:
            print("随机层数下无法精确获取 feature 参数")

        # 辅助模块参数
        if "conv_insert" in self.mode:
            aux_parameters.extend(self.aux_conv.parameters())
            aux_parameters.extend(self.under_features.parameters())
        elif "conv_skip" in self.mode or "features_skip" in self.mode:
            aux_parameters.extend(self.aux_conv.parameters())

        # 分类器部分
        lname = self.name.lower()
        if "classifier" in self.mode:
            aux_parameters.extend(self.new_classifier.parameters())
        else:
            if ("vgg" in lname) or ("alexnet" in lname) or ("densenet" in lname):
                aux_parameters.extend(self.model.classifier.parameters())
            elif any(k in lname for k in ("inception-v3", "inception_v3", "resnet", "googlenet")):
                aux_parameters.extend(self.model.fc.parameters())
            elif any(k in lname for k in self.VIT_KEYWORDS):
                aux_parameters.extend(self.model.head.parameters())
            else:
                raise ValueError(f"输入的模型参数 {self.name} 无法定位分类器层")

        return aux_parameters

    # =========================================================
    # 前向、模式切换与属性获取
    # =========================================================
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        normal 模式下使用的默认前向：
        - 归一化
        - 调用基础模型
        aux 模式会在 __init__ 中把 forward 换成 get_model_output。
        """
        return self._normal_forward(x)

    def __getattr__(self, name: str):
        """
        当本类没有该属性时，优先尝试从内部 self.model 代理，
        如果底层也没有，再交给 nn.Module 的默认逻辑（会查 _modules/_parameters/...）。
        """

        if name == "model": # 避免递归调用
            return self._modules.get("model", None)
    
        model = self._modules.get("model", None)    # 在 _modules 里拿到底层模型，拿不到就 None

        if model is not None and hasattr(model, name):  # 比如 vit 的 norm、blocks、head，resnet 的 layer1 等
            return getattr(model, name)

        return super().__getattr__(name)    # 交给 nn.Module 的 __getattr__（super 会去查其他子模块、参数、缓冲等）

    def train(self, mode: bool = True):
        """同时切换包装器与基础模型到 train/eval 状态。"""
        super().train(mode)
        self.model.train(mode)
        return self

    def eval(self):
        """同时切换包装器与基础模型到 eval 状态。"""
        super().eval()
        self.model.eval()
        return self

    def aux_params(self):
        """
        建议优化器使用的「辅助训练参数集合」，相当于你原来的 self.parameters() 行为。
        例如：
            optimizer = torch.optim.SGD(model.aux_params(), lr=0.1)
        """
        return self.aux_parameters

    def get_layer_num(self) -> int:
        return len(self._layers)


