"""Low-rank weight parametrizations for ``nn.Conv2d``.

The implementation keeps each target module as an ``nn.Conv2d``. This is
important for HPSR because its activation loss discovers layers with
``isinstance(module, nn.Conv2d)`` and must continue to see the original 155
ResNet-152 convolutions rather than extra LoRA A/B convolution modules.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class ConvLoRAParametrization(nn.Module):
    """Add a flattened low-rank update to one convolution weight tensor."""

    def __init__(self, weight: torch.Tensor, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        if weight.ndim != 4:
            raise ValueError(f"ConvLoRA expects a 4-D weight, got {tuple(weight.shape)}")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        out_channels = weight.shape[0]
        flattened_input = weight[0].numel()
        if rank > min(out_channels, flattened_input):
            raise ValueError(
                f"rank={rank} exceeds the matrix dimensions "
                f"({out_channels}, {flattened_input})"
            )

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.enabled = True

        self.lora_A = nn.Parameter(weight.new_empty(self.rank, flattened_input))
        self.lora_B = nn.Parameter(weight.new_zeros(out_channels, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))#随机化初始A
        nn.init.zeros_(self.lora_B)#把B全部初始化为0

    def forward(self, base_weight: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return base_weight
        update = (self.lora_B @ self.lora_A).view_as(base_weight)
        return base_weight + self.scaling * update

#从某一个指定卷积层里，取出它对应的 LoRA 对象。
def _get_lora_parametrization(module: nn.Module) -> ConvLoRAParametrization:
    if not parametrize.is_parametrized(module, "weight"):
        raise ValueError(f"Module {module!r} has no weight parametrization")
    parametrizations = module.parametrizations.weight#取出参数
    matches = [item for item in parametrizations if isinstance(item, ConvLoRAParametrization)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one ConvLoRA parametrization, found {len(matches)}")
    return matches[0]


def register_conv_lora(#把lora注册到指定的卷积层上
    model: nn.Module,
    target_names: Iterable[str],
    rank: int = 4,
    alpha: float = 8.0,
) -> list[str]:
    """Register ConvLoRA on exact module names and return the registered names."""

    requested = list(target_names)
    if len(requested) != len(set(requested)):
        raise ValueError("target_names contains duplicates")

    registered: list[str] = []
    for name in requested:
        try:
            module = model.get_submodule(name)#访问对应的层
        except AttributeError as exc:
            raise ValueError(f"Unknown target module: {name}") from exc
        if not isinstance(module, nn.Conv2d):
            raise TypeError(f"ConvLoRA target {name} is {type(module).__name__}, not Conv2d")
        if module.groups != 1:
            raise ValueError(f"Grouped convolution {name} is not supported in this first version")
        if parametrize.is_parametrized(module, "weight"):
            raise ValueError(f"Target module is already parametrized: {name}")
#真正把 LoRA 挂到卷积上
        parametrize.register_parametrization(
            module,
            "weight",
            ConvLoRAParametrization(module.weight, rank=rank, alpha=alpha),
        )
        module.parametrizations.weight.original.requires_grad_(False)#冻结原始权重
        registered.append(name)

    if registered != requested:
        raise RuntimeError("Not all requested ConvLoRA modules were registered")
    return registered
#取得所有lora参数，给优化器生成参数列表

def get_lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return only trainable LoRA A/B parameters."""

    parameters: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, ConvLoRAParametrization):#只处理lora模块
            parameters.extend([module.lora_A, module.lora_B])
    return parameters


def count_lora_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in get_lora_parameters(model))


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Enable or disable all ConvLoRA updates without removing adapters."""

    for module in model.modules():
        if isinstance(module, ConvLoRAParametrization):
            module.enabled = bool(enabled)


def get_named_lora_modules(
    model: nn.Module,
    target_names: Iterable[str],
) -> dict[str, ConvLoRAParametrization]:
    result: dict[str, ConvLoRAParametrization] = {}
    for name in target_names:
        result[name] = _get_lora_parametrization(model.get_submodule(name))
    return result
