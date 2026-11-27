import torch
import sys, os
import torch.nn.utils.prune as prune
import math


class PartRandomMethod(prune.BasePruningMethod):
    """
    修剪小于阈值的边缘权重
    """
    PRUNING_TYPE = 'unstructured'
    
    def __init__(self, amount: float, p: float):
        prune._validate_pruning_amount_init(amount)
        self.amount = amount    # 剪枝比例
        self.p = p  # 随机选取的比例

    def compute_mask(self, t: torch.Tensor, default_mask):
        tensor_size = t.nelement()
        nparams_toprune = prune._compute_nparams_toprune(self.amount, tensor_size)
        prune._validate_pruning_amount(nparams_toprune, tensor_size)

        mask = default_mask.clone(memory_format=torch.contiguous_format)

        if nparams_toprune != 0:
            # largest=False -> 选择最小的 k 个元素
            topk = torch.topk(torch.abs(t).view(-1), k=nparams_toprune, largest=False)

            # 从 topk 中以概率 p 随机选择
            selected = torch.multinomial(input=topk.indices.to(dtype=torch.float32), num_samples=math.floor(nparams_toprune*self.p), replacement=False)
            index = topk.indices[selected]
            mask.view(-1)[index] = 0
        
        return mask
    
    @classmethod
    def apply(cls, module, name, amount, p, importance_scores=None):
        return super(PartRandomMethod, cls).apply(
            module, name, amount=amount, p=p, importance_scores=importance_scores
        )

class PartScaleMethod(prune.BasePruningMethod):
    """
    缩放小于阈值的参数
    """
    PRUNING_TYPE = 'unstructured'

    def __init__(self, amount: float, p: float):
        """
        Args: 
            p: scale the parameters with a ratio of p
        """
        prune._validate_pruning_amount_init(amount)
        self.amount = amount
        self.p = p
    
    def compute_mask(self, t: torch.Tensor, default_mask):
        tensor_size = t.nelement()
        nparams_toprune = prune._compute_nparams_toprune(self.amount, tensor_size)
        prune._validate_pruning_amount(nparams_toprune, tensor_size)

        mask = default_mask.clone(memory_format=torch.contiguous_format)

        if tensor_size != 0:
            # larget=False -> bottom k
            topk = torch.topk(torch.abs(t).view(-1), k=nparams_toprune, largest=False)
            index = topk.indices
            mask.view(-1)[index] *= self.p

        return mask

    @classmethod
    def apply(cls, module, name, amount, p, importance_scores=None):
        return super(PartScaleMethod, cls).apply(
            module, name, amount=amount, p=p, importance_scores=importance_scores
        )

class AllScaleMethod(prune.BasePruningMethod):
    """
    随机缩放参数
    """
    PRUNING_TYPE = 'unstructured'

    def __init__(self, p: float):
        self.p = p
    
    def compute_mask(self, t: torch.Tensor, default_mask):
        tensor_size = t.nelement()

        mask = default_mask.clone(memory_format=torch.contiguous_format)

        if tensor_size != 0:
            mask *= self.p

        return mask

    @classmethod
    def apply(cls, module, name, p, importance_scores=None):
        return super(AllScaleMethod, cls).apply(
            module, name, p=p, importance_scores=importance_scores
        )

def PartRandomUnstructured(module, name, amount, p):    # 根据权重大小剪枝
    """
    ### Args:
        module: 要剪枝的模型模块（如卷积层或全连接层）。
        name: 要剪枝的参数名称，例如 "weight"。
        amount: 剪枝的阈值，控制需要剪去的权重数量（即最不重要的参数比例）。
        p: 从 `topk` 最小权重中随机选择的比例。
    """
    PartRandomMethod.apply(module, name, amount, p)

def AllRandomUnstructured(module, name, amount):    # 在所有权重中随机选择进行剪枝
    """
    ### Args:
        module: 要剪枝的模型模块。
        name: 要剪枝的参数名称，例如 "weight"。
        amount: 决定剪枝的比例。
    """
    prune.RandomUnstructured.apply(module, name, amount)

def PartScaleUnstructured(module, name, amount, p):
    """
    ### 参数：
        module: 要进行剪枝的模块。
        name: `module` 中要执行剪枝的参数名称。
        amount: 决定剪枝阈值。
        p: 以比例 p 缩放参数。
    """
    PartScaleMethod.apply(module, name, amount, p)

def AllScaleUnstructured(module, name, p):
    """
    ### 参数：
        module: 要进行剪枝的模块。
        name: `module` 中要执行剪枝的参数名称。
        amount: 决定剪枝的参数数量。
        p: 以比例 p 缩放参数。
    """
    AllScaleMethod.apply(module, name, p)

def auto_file_name(path, file_name):
    basename, ext = os.path.splitext(file_name)
    i = 1
    new_name = file_name
    while os.path.exists(os.path.join(path, new_name)):
        new_name = f"{basename}({i}){ext}"
        i += 1
    return os.path.join(path, new_name)

save_path = "../results/test_torch_prune/"

def part_prune(model, prune_rate, p) -> torch.nn.Module:
    """
    随机剪枝模型。

    通过权重的大小对输入模型的卷积层参数进行剪枝。

    ### 参数：
        model: 要剪枝的模型。
        prune_rate: 决定剪枝比例。
        p: 决定从参数中随机选择的比例，应用于掩码。
    
    ### 返回：
        剪枝后的模型。
    """
    list1 = [
        module for module in filter(lambda m: type(m) == torch.nn.Conv2d, model.modules())
    ]
    parameters_to_prune = list1
    for module in parameters_to_prune:
        PartRandomUnstructured(
            module=module,
            name="weight",
            amount=prune_rate,
            p=p
        )
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.remove(module, 'weight')
    return model

def all_prune(model, prune_rate) -> torch.nn.Module:
    """
    随机剪枝模型。

    以随机方式剪枝输入模型的卷积层参数。

    ### 参数：
        model: 要剪枝的模型。
        prune_rate: 决定剪枝比例。
    
    ### 返回：
        剪枝后的模型。
    """
    list1 = [
        module for module in filter(lambda m: type(m) == torch.nn.Conv2d, model.modules())
    ]
    parameters_to_prune = list1
    for module in parameters_to_prune:
        AllRandomUnstructured(
            module=module,
            name="weight",
            amount=prune_rate
        )
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.remove(module, 'weight')
    return model

def part_scale(model, scale_rate, p) -> torch.nn.Module:
    """
    缩放模型参数。

    通过权重的大小对输入模型的卷积层参数进行缩放。

    ### 参数：
        model: 要缩放的模型。
        scale_rate: 决定缩放比例。
        p: 决定从参数中随机选择的比例，应用于掩码。
    
    ### 返回：
        缩放后的模型。
    """
    list1 = [
        module for module in filter(lambda m: type(m) == torch.nn.Conv2d, model.modules())
    ]
    parameters_to_prune = list1
    for module in parameters_to_prune:
        PartScaleUnstructured(
            module=module,
            name="weight",
            amount=scale_rate,
            p=p
        )
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.remove(module, 'weight')
    return model

def all_scale(model, p) -> torch.nn.Module:
    """
    缩放模型参数。

    以随机方式对输入模型的卷积层参数进行缩放。

    ### 参数：
        model: 要缩放的模型。
        p: 决定应用于掩码的缩放比例。
    
    ### 返回：
        缩放后的模型。
    """
    list1 = [
        module for module in filter(lambda m: type(m) == torch.nn.Conv2d, model.modules())
    ]
    parameters_to_prune = list1
    for module in parameters_to_prune:
        AllScaleUnstructured(
            module=module,
            name="weight",
            p=p
        )
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.remove(module, 'weight')
    return model