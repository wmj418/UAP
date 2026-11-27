from typing import Final, Optional, Type

import torch
from torch import nn as nn
from torch.nn import functional as F

from ._fx import register_notrace_function
from .config import use_fused_attn
from .pos_embed_sincos import apply_rot_embed_cat

from timm.models.vision_transformer import vit_base_patch16_224

@torch.fx.wrap
@register_notrace_function
def maybe_add_mask(scores: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
    return scores if attn_mask is None else scores + attn_mask


class Attention(nn.Module):
    """
    标准多头自注意力（Multi-Head Self-Attention）模块，基于 QKV 投影。

    本模块实现了 Transformer 中常见的多头注意力机制。
    当 PyTorch 支持时，优先使用 fused 版本的 scaled_dot_product_attention 以提升效率；
    否则回退到手写的注意力计算流程。

    支持的功能包括：
    - Q / K 向量归一化（QK Norm）
    - 注意力权重 Dropout
    - 输出投影 Dropout
    - 注意力输出的缩放归一化（Scale Norm）
    """
    fused_attn: Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            scale_norm: bool = False,
            proj_bias: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: Optional[Type[nn.Module]] = None,
            device=None,
            dtype=None
    ) -> None:
        """
        初始化 Attention 模块。

        参数说明：
            dim: 输入 token 的特征维度（embedding 维度）
            num_heads: 注意力头的数量
            qkv_bias: Q/K/V 线性投影中是否使用 bias
            qk_norm: 是否对 Q 和 K 向量进行归一化
            scale_norm: 是否对注意力输出进行归一化
            proj_bias: 输出投影层是否使用 bias
            attn_drop: 注意力权重上的 Dropout 概率
            proj_drop: 输出投影后的 Dropout 概率
            norm_layer: 用于 QK / scale 归一化的归一化层构造器
        """
        super().__init__()

        # device / dtype 统一传递给 Linear / Norm 层
        dd = {'device': device, 'dtype': dtype}

        # 要求 dim 必须能被 num_heads 整除
        assert dim % num_heads == 0, 'dim 必须能被 num_heads 整除'

        # 若启用 QK Norm 或 Scale Norm，则必须提供 norm_layer
        if qk_norm or scale_norm:
            assert norm_layer is not None, '当 qk_norm 或 scale_norm=True 时，必须提供 norm_layer'

        self.num_heads = num_heads

        # 每个注意力头的维度
        self.head_dim = dim // num_heads

        # 缩放因子：1 / sqrt(d_k)，用于稳定 softmax
        self.scale = self.head_dim ** -0.5

        # 是否使用 PyTorch fused attention
        self.fused_attn = use_fused_attn()

        # 一次性生成 Q、K、V： (B, N, C) → (B, N, 3C)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias, **dd)

        # Q / K 的归一化层（若未启用则为 Identity）
        self.q_norm = norm_layer(self.head_dim, **dd) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, **dd) if qk_norm else nn.Identity()

        # 注意力权重 Dropout
        self.attn_drop = nn.Dropout(attn_drop)

        # 注意力输出后的归一化（Scale Norm）
        self.norm = norm_layer(dim, **dd) if scale_norm else nn.Identity()

        # 输出投影，将多头结果映射回 dim
        self.proj = nn.Linear(dim, dim, bias=proj_bias, **dd)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
            self,
            x: torch.Tensor,
            attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播过程。

        输入：
            x: (B, N, C)，B=批大小，N=token 数，C=embedding 维度
            attn_mask: 可选注意力掩码（如 padding mask / causal mask）

        输出：
            (B, N, C)
        """
        B, N, C = x.shape

        # 线性投影得到 QKV，并 reshape 成多头形式
        # (B, N, 3C) → (3, B, num_heads, N, head_dim)
        qkv = self.qkv(x) \
            .reshape(B, N, 3, self.num_heads, self.head_dim) \
            .permute(2, 0, 3, 1, 4)

        # 拆分得到 Q, K, V
        q, k, v = qkv.unbind(0)

        # 对 Q 和 K 进行归一化（可选）
        q, k = self.q_norm(q), self.k_norm(k)

        if self.fused_attn:
            # 使用 PyTorch 内置的 fused scaled dot-product attention
            x = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:   # 手写注意力计算流程
            q = q * self.scale  # Q 缩放：Q / sqrt(d_k)

            # 计算注意力打分矩阵：QK^T
            attn = q @ k.transpose(-2, -1)  # (B, h, N, d) × (B, h, d, N) → (B, h, N, N)
            attn = maybe_add_mask(attn, attn_mask)  # 加入注意力掩码（如 padding / causal）
            attn = attn.softmax(dim=-1) # Softmax，得到注意力权重
            attn = self.attn_drop(attn) # 对注意力权重进行 Dropout
            x = attn @ v    # 加权求和得到输出

        x = x.transpose(1, 2).reshape(B, N, C)  # 合并多头：(B, h, N, d) → (B, N, C)
        x = self.norm(x)    # 输出归一化（可选）
        x = self.proj(x)    # 输出线性投影
        x = self.proj_drop(x)   # 输出 Dropout
        return x


class AttentionRope(nn.Module):
    """
    支持 Rotary Position Embedding（RoPE）的自注意力模块。

    额外支持：
    - QK 向量归一化
    - 注意力输出归一化
    - QKV fused / unfused 两种投影方式
    - prefix token（如 cls / reg token）不参与 RoPE
    """
    fused_attn: torch.jit.Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = True,
            qkv_fused: bool = True,
            num_prefix_tokens: int = 1,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            attn_head_dim: Optional[int] = None,
            norm_layer: Type[nn.Module] = None,
            qk_norm: bool = False,
            scale_norm: bool = False,
            proj_bias: bool = True,
            rotate_half: bool = False,
            device=None,
            dtype=None,
    ):
        """
        初始化带 RoPE 的 Attention 模块。

        参数说明：
            dim: 输入 embedding 维度
            num_heads: 注意力头数
            qkv_bias: Q/K/V 投影是否使用 bias
            qkv_fused: 是否使用 fused 的 QKV 投影
            num_prefix_tokens: 前缀 token 数（不应用 RoPE）
            attn_drop: 注意力权重 Dropout
            proj_drop: 输出投影 Dropout
            attn_head_dim: 每个 head 的维度（可覆盖 dim // num_heads）
            norm_layer: 用于 QK / scale 归一化的归一化层
            qk_norm: 是否启用 Q/K 归一化
            scale_norm: 是否启用输出归一化
            rotate_half: 是否使用 half-layout 的 RoPE
        """
        super().__init__()
        dd = {'device': device, 'dtype': dtype}

        if scale_norm or qk_norm:
            assert norm_layer is not None, '启用 qk_norm 或 scale_norm 时必须提供 norm_layer'

        self.num_heads = num_heads

        # 每个 head 的维度
        head_dim = dim // num_heads
        if attn_head_dim is not None:
            head_dim = attn_head_dim

        attn_dim = head_dim * self.num_heads

        # 注意力缩放因子
        self.scale = head_dim ** -0.5

        # 前缀 token 数（如 cls token）
        self.num_prefix_tokens = num_prefix_tokens

        self.fused_attn = use_fused_attn()
        self.rotate_half = rotate_half

        # 是否使用 fused QKV
        if qkv_fused:
            self.qkv = nn.Linear(dim, attn_dim * 3, bias=qkv_bias, **dd)
            self.q_proj = self.k_proj = self.v_proj = None
        else:
            self.qkv = None
            self.q_proj = nn.Linear(dim, attn_dim, bias=qkv_bias, **dd)
            self.k_proj = nn.Linear(dim, attn_dim, bias=qkv_bias, **dd)
            self.v_proj = nn.Linear(dim, attn_dim, bias=qkv_bias, **dd)

        # Q / K 归一化
        self.q_norm = norm_layer(head_dim, **dd) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(head_dim, **dd) if qk_norm else nn.Identity()

        self.attn_drop = nn.Dropout(attn_drop)

        # 注意力输出归一化
        self.norm = norm_layer(attn_dim, **dd) if scale_norm else nn.Identity()

        self.proj = nn.Linear(attn_dim, dim, bias=proj_bias, **dd)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
            self,
            x,
            rope: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        """
        前向传播。

        输入：
            x: (B, N, C)
            rope: Rotary Position Embedding
            attn_mask: 注意力掩码

        输出：
            (B, N, C)
        """
        B, N, C = x.shape

        # 生成 Q, K, V
        if self.qkv is not None:
            qkv = self.qkv(x)
            qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        else:
            q = self.q_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
            k = self.k_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
            v = self.v_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)

        # QK 归一化
        q, k = self.q_norm(q), self.k_norm(k)

        # 应用 RoPE（仅对非 prefix token）
        if rope is not None:
            npt = self.num_prefix_tokens
            half = getattr(self, 'rotate_half', False)

            q = torch.cat(
                [q[:, :, :npt, :],
                 apply_rot_embed_cat(q[:, :, npt:, :], rope, half=half)],
                dim=2
            ).type_as(v)

            k = torch.cat(
                [k[:, :, :npt, :],
                 apply_rot_embed_cat(k[:, :, npt:, :], rope, half=half)],
                dim=2
            ).type_as(v)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = maybe_add_mask(attn, attn_mask)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
