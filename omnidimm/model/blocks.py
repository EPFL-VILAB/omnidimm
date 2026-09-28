# Copyright 2026 EPFL VILAB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Modelling utils

Code adapted from https://github.com/apple/ml-4m/blob/main/fourm/models/fm_utils.py
Some functions are based on the timm code base
https://github.com/huggingface/pytorch-image-models
"""

from typing import Any, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, ListConfig
from torch.nn.parameter import Parameter

# GQA for torch sdp is available from 2.5 onwards
# Disable by default for now
GQA_AVAILABLE = False  # float(torch.__version__[:3]) >= 2.5
logger.info(f"GQA available: {GQA_AVAILABLE}")


def pair(t: Union[Any, Tuple[Any, Any]]) -> Tuple[Any, Any]:
    if isinstance(t, tuple):
        return t
    elif isinstance(t, (list, ListConfig)):
        if len(t) == 1:
            return (t[0], t[0])
        elif len(t) == 2:
            return tuple(t)
        else:
            raise ValueError(f"Expected a tuple of length 1 or 2, got {len(t)}")
    else:
        return (t, t)


def softmax1(tensor):
    # See https://www.evanmiller.org/attention-is-off-by-one.html
    return F.pad(tensor, (0, 1)).softmax(dim=-1)[..., :-1]


def build_1d_sincos_posemb(max_len, embed_dim=1024, temperature=10000.0):
    """Sine-cosine positional embeddings from MoCo-v3, adapted back to 1d

    Returns positional embedding of shape (1, N, D)
    """
    arange = torch.arange(max_len, dtype=torch.float32)  # Shape (N,)
    assert (
        embed_dim % 2 == 0
    ), "Embed dimension must be divisible by 2 for 1D sin-cos position embedding"
    pos_dim = embed_dim // 2
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim  # Shape (D/2,)
    omega = 1.0 / (temperature**omega)
    out = torch.einsum("n,d->nd", [arange, omega])  # Outer product, shape (N, D/2)
    pos_emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1).unsqueeze(0)  # Shape (1, N, D)
    return pos_emb


def build_2d_sincos_posemb(h, w, embed_dim=1024, temperature=10000.0):
    """Sine-cosine positional embeddings as used in MoCo-v3

    Returns positional embedding of shape (1, N, D) where N = W*H
    """
    grid_w = torch.arange(w, dtype=torch.float32)  # Shape (W,)
    grid_h = torch.arange(h, dtype=torch.float32)  # Shape (H, )
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")  # Shapes (W, H)
    assert (
        embed_dim % 4 == 0
    ), "Embed dimension must be divisible by 4 for 2D sin-cos position embedding"
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim  # Shape (D/4,)
    omega = 1.0 / (temperature**omega)
    out_w = torch.einsum("n,d->nd", [grid_w.reshape(-1), omega])  # Outer product, shape (W*H, D/4)
    out_h = torch.einsum("n,d->nd", [grid_h.reshape(-1), omega])  # Outer product, shape (W*H, D/4)
    pos_emb = torch.cat(
        [torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], dim=1
    ).unsqueeze(
        0
    )  # Shape (1, W*H, D)
    return pos_emb


def build_nd_sincos_posemb(dims, embed_dim=1024, temperature=10000.0):
    """N-dimensional generalization of the sine-cosine positional embeddings used in MoCo-v3

    Returns positional embedding of shape (1, F, D) where F = prod(dims) and D=embed_dim
    Also returns grid of shape (F, N)
    """
    grids = torch.meshgrid(*[torch.arange(dim, dtype=torch.float32) for dim in dims], indexing="ij")
    N = len(dims)

    # To make this work always with 2D embedding dims, we can compute the offset here from proper
    # divisibility by 2*N
    offset = embed_dim % (N * 2)

    # The pos_dim is then the integer division
    pos_dim = embed_dim // (N * 2)
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim  # Shape (D // (N * 2),)
    omega = 1.0 / (temperature**omega)

    # List of len N, each element of shape (F, D // (N * 2))
    outs = [torch.einsum("f,d->fd", [grid.reshape(-1), omega]) for grid in grids]
    sincos = []
    for out in outs:
        sincos.extend([torch.sin(out), torch.cos(out)])  # List of len 2*N
    pos_emb = torch.cat(sincos, dim=1).unsqueeze(0)

    # Now account for the offset if needed
    if offset > 0:
        pad = torch.zeros(1, pos_emb.shape[1], offset, dtype=pos_emb.dtype)
        pos_emb = torch.cat([pos_emb, pad], dim=-1)

    pos_emb_grid = torch.stack(grids, dim=-1).reshape(-1, N)
    return pos_emb, pos_emb_grid


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    Implementation from timm:
    https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py
    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self) -> str:
        return "p={}".format(self.drop_prob)


class LayerNorm(nn.Module):
    """Custom implementation of LayerNorm with the option to disable the bias term"""

    def __init__(self, normalized_shape: int, eps=1e-5, bias=True):
        super().__init__()
        self.eps = eps
        self.weight = Parameter(torch.ones(normalized_shape))
        if bias:
            self.bias = Parameter(torch.zeros(normalized_shape))
        else:
            self.register_buffer("bias", torch.zeros(normalized_shape))

        # Normalized shape must be a tuple for F.layer_norm
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        return nn.functional.layer_norm(
            x, self.normalized_shape, self.weight, self.bias, eps=self.eps
        )


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        act_layer: DictConfig,
        drop: float,
        bias: bool = True,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = instantiate(act_layer)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GatedMlp(nn.Module):
    """Implements SwiGLU and other gated feed-forward layers from Noam Shazeer's paper:
    https://arxiv.org/abs/2002.05202"""

    def __init__(
        self,
        in_features: int,
        act_layer: DictConfig,
        bias: bool = True,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
    ):
        super().__init__()
        out_features = out_features or in_features
        # If gated, multiply hidden_dim by 2/3 to account for extra matmul
        hidden_features = int(2 * (hidden_features or in_features) / 3)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = instantiate(act_layer)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.fc3 = nn.Linear(in_features, hidden_features, bias=bias)

    def forward(self, x):
        x = self.fc2(self.act(self.fc1(x)) * self.fc3(x))
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        allow_zero_attn=False,
        attn_rescale: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.allow_zero_attn = allow_zero_attn  # legacy, currently unused
        self.attn_rescale = attn_rescale

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop_p = attn_drop  # store prob, SDPA uses float
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sdp_kwargs = {}
        if GQA_AVAILABLE:
            self.sdp_kwargs["enable_gqa"] = True

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, H, N, d)

        if self.attn_rescale:
            # Scale attention by dim_head instead of sqrt(dim_head)
            attn_scale = 1 / (C // self.num_heads)
        else:
            attn_scale = 1 / (C // self.num_heads) ** 0.5

        # SDPA expects mask shape broadcastable to (B, H, N, M); bool True = masked
        attn_mask = None
        if mask is not None:
            attn_mask = torch.zeros_like(mask, dtype=x.dtype)  # (B, N, M)
            attn_mask = attn_mask.masked_fill(mask, -torch.finfo(attn_mask.dtype).max)

            # Torch sdp can give all nans for rows that are fully masked
            # See https://github.com/pytorch/pytorch/pull/133882
            # To preserve gradient here we add a large negative value instead of -inf
            fully_masked_rows = mask.all(dim=-1)  # (B, N)
            attn_mask = attn_mask.masked_fill(fully_masked_rows.unsqueeze(-1), -1e9)
            attn_mask = attn_mask.unsqueeze(1)  # (B, 1, N, M)

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            is_causal=False,
            scale=attn_scale,
            **self.sdp_kwargs,
        )  # -> (B, H, N, d)

        x = x.transpose(1, 2).reshape(B, N, C)

        # But setting a full row to uniform attention will give non-zero outputs
        # because of the softmax. So we manually zero these out here.
        if mask is not None:
            x = x.masked_fill(fully_masked_rows.unsqueeze(-1), 0.0)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        allow_zero_attn=False,
        attn_rescale: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.allow_zero_attn = allow_zero_attn
        self.attn_rescale = attn_rescale

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop_p = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sdp_kwargs = {}
        if GQA_AVAILABLE:
            self.sdp_kwargs["enable_gqa"] = True

    def forward(self, x, context, mask=None):
        B, N, C = x.shape
        _, M, _ = context.shape

        q = self.q(x).view(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(context).view(B, M, 2, self.num_heads, C // self.num_heads)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (B, H, M, d)

        if self.attn_rescale:
            # Scale attention by dim_head instead of sqrt(dim_head)
            attn_scale = 1 / (C // self.num_heads)
        else:
            attn_scale = 1 / (C // self.num_heads) ** 0.5

        attn_mask = None
        if mask is not None:
            attn_mask = torch.zeros_like(mask, dtype=x.dtype)  # (B, N, M)
            attn_mask = attn_mask.masked_fill(mask, -torch.finfo(attn_mask.dtype).max)

            # Torch sdp can give all nans for rows that are fully masked
            # See https://github.com/pytorch/pytorch/pull/133882
            # To preserve gradient here we add a large negative value instead of -inf
            fully_masked_rows = mask.all(dim=-1)  # (B, N)
            attn_mask = attn_mask.masked_fill(fully_masked_rows.unsqueeze(-1), -1e9)
            attn_mask = attn_mask.unsqueeze(1)  # (B, 1, N, M)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            is_causal=False,
            scale=attn_scale,
            **self.sdp_kwargs,
        )  # (B, H, N, d)

        out = out.transpose(1, 2).reshape(B, N, C)

        # But setting a full row to uniform attention will give non-zero outputs
        # because of the softmax. So we manually zero these out here.
        if mask is not None:
            out = out.masked_fill(fully_masked_rows.unsqueeze(-1), 0.0)

        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class NormAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool,
        proj_bias: bool,
        norm_layer,
        attn_drop: float,
        proj_drop: float,
        allow_zero_attn: bool,
        attn_rescale: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.allow_zero_attn = allow_zero_attn
        self.attn_rescale = attn_rescale

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop_p = float(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

        head_dim = dim // num_heads
        self.q_norm = instantiate(norm_layer, normalized_shape=head_dim)
        self.k_norm = instantiate(norm_layer, normalized_shape=head_dim)

        self.sdp_kwargs = {}
        if GQA_AVAILABLE:
            self.sdp_kwargs["enable_gqa"] = True

    def forward(self, x, mask=None):
        B, N, C = x.shape
        H = self.num_heads
        D = C // H

        # (B, N, 3C) -> (3, B, H, N, D)
        qkv = self.qkv(x).view(B, N, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, H, N, D)

        if self.attn_rescale:
            # Scale attention by dim_head instead of sqrt(dim_head)
            attn_scale = 1 / (C // self.num_heads)
        else:
            attn_scale = 1 / (C // self.num_heads) ** 0.5

        # Per-head norm on the last dim (D)
        q = self.q_norm(q)
        k = self.k_norm(k)

        attn_mask = None
        if mask is not None:
            attn_mask = torch.zeros_like(mask, dtype=x.dtype)  # (B, N, M)
            attn_mask = attn_mask.masked_fill(mask, -torch.finfo(attn_mask.dtype).max)

            # Torch sdp can give all nans for rows that are fully masked
            # See https://github.com/pytorch/pytorch/pull/133882
            # To preserve gradient here we add a large negative value instead of -inf
            fully_masked_rows = mask.all(dim=-1)  # (B, N)
            attn_mask = attn_mask.masked_fill(fully_masked_rows.unsqueeze(-1), -1e9)
            attn_mask = attn_mask.unsqueeze(1)  # (B, 1, N, M)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            is_causal=False,
            scale=attn_scale,
            **self.sdp_kwargs,
        )  # (B, H, N, D)

        out = out.transpose(1, 2).contiguous().view(B, N, C)  # (B, N, C)

        # But setting a full row to uniform attention will give non-zero outputs
        # because of the softmax. So we manually zero these out here.
        if mask is not None:
            out = out.masked_fill(fully_masked_rows.unsqueeze(-1), 0.0)

        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class NormCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool,
        proj_bias: bool,
        norm_layer,
        attn_drop: float,
        proj_drop: float,
        allow_zero_attn: bool,
        attn_rescale: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.allow_zero_attn = allow_zero_attn
        self.attn_rescale = attn_rescale

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop_p = float(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

        head_dim = dim // num_heads
        self.q_norm = instantiate(norm_layer, normalized_shape=head_dim)
        self.k_norm = instantiate(norm_layer, normalized_shape=head_dim)

        self.sdp_kwargs = {}
        if GQA_AVAILABLE:
            self.sdp_kwargs["enable_gqa"] = True

    def forward(self, x, context, mask=None):
        B, N, C = x.shape
        _, M, _ = context.shape
        H = self.num_heads
        D = C // H

        # (B, N, C) -> (B, H, N, D)
        q = self.q(x).view(B, N, H, D).permute(0, 2, 1, 3)
        # (B, M, 2C) -> (2, B, H, M, D)
        kv = self.kv(context).view(B, M, 2, H, D).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (B, H, M, D)

        if self.attn_rescale:
            # Scale attention by dim_head instead of sqrt(dim_head)
            attn_scale = 1 / (C // self.num_heads)
        else:
            attn_scale = 1 / (C // self.num_heads) ** 0.5

        # Per-head norms
        q = self.q_norm(q)
        k = self.k_norm(k)

        attn_mask = None
        if mask is not None:
            attn_mask = torch.zeros_like(mask, dtype=x.dtype)  # (B, N, M)
            attn_mask = attn_mask.masked_fill(mask, -torch.finfo(attn_mask.dtype).max)

            # Torch sdp can give all nans for rows that are fully masked
            # See https://github.com/pytorch/pytorch/pull/133882
            # To preserve gradient here we add a large negative value instead of -inf
            fully_masked_rows = mask.all(dim=-1)  # (B, N)
            attn_mask = attn_mask.masked_fill(fully_masked_rows.unsqueeze(-1), -1e9)
            attn_mask = attn_mask.unsqueeze(1)  # (B, 1, N, M)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            is_causal=False,
            scale=attn_scale,
            **self.sdp_kwargs,
        )  # (B, H, N, D)

        out = out.transpose(1, 2).contiguous().view(B, N, C)

        # But setting a full row to uniform attention will give non-zero outputs
        # because of the softmax. So we manually zero these out here.
        if mask is not None:
            out = out.masked_fill(fully_masked_rows.unsqueeze(-1), 0.0)

        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class Block(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        block_depth: int,
        qkv_bias: bool,
        proj_bias: bool,
        mlp_bias: bool,
        drop: float,
        attn_drop: float,
        drop_path: float,
        act_layer: DictConfig,
        norm_layer: DictConfig,
        gated_mlp,
        qk_norm,
        allow_zero_attn,
        depth_scale_layernorm: bool = False,
        depth_scale_attn_mlp: bool = False,
        mup_settings: Optional[DictConfig] = None,
    ):
        """A standard Transformer block.

        Args:
            dim: int: The number of input channels.
            num_heads: int: The number of attention heads.
            mlp_ratio: float: The ratio of mlp hidden dim to `dim`.
            block_depth: int: The depth of the block (1-indexed).
            qkv_bias: bool: If True, add a learnable bias to query, key, value.
            proj_bias: bool: If True, add a learnable bias to output projection.
            mlp_bias: bool: If True, add a learnable bias to MLP layers.
            drop: float: Dropout rate after attention and MLP.
            attn_drop: float: Dropout rate for attention weights.
            drop_path: float: Stochastic depth rate.
            act_layer: DictConfig: Config for activation layer.
            norm_layer: DictConfig: Config for normalization layer.
            gated_mlp: bool: If True, use a gated MLP (e.g. SwiGLU).
            qk_norm: bool: If True, apply normalization to Q and K in attention.
            allow_zero_attn: bool: If True, allow rows with all-zero attention mask.
            depth_scale_layernorm: bool: If True, apply depth scaling to LayerNorm.
            depth_scale_attn_mlp: bool: If True, apply depth scaling to Attention and MLP.
        """
        super().__init__()

        self.attn_rescale = bool(
            mup_settings is not None
            and mup_settings.get("use_mup", False)
            and mup_settings.get("attn_rescale", False)
        )

        self.norm1 = instantiate(norm_layer, normalized_shape=dim)

        # Stored as Python floats rather than 0-d tensor buffers: torch 2.4
        # inductor's joint-graph constant-folding pass crashes on FSDP2-sharded
        # scalar buffers, and these values never change after construction.
        self.postnorm_scale: float = (
            1.0 / (block_depth**0.5) if depth_scale_layernorm else 1.0
        )
        self.postattnmlp_scale: float = (
            1.0 / (block_depth**0.5) if depth_scale_attn_mlp else 1.0
        )

        if not qk_norm:
            self.attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                attn_rescale=self.attn_rescale,
            )
        else:
            self.attn = NormAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                norm_layer=norm_layer,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                attn_rescale=self.attn_rescale,
            )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = instantiate(norm_layer, normalized_shape=dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        if not gated_mlp:
            self.mlp = Mlp(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                bias=mlp_bias,
                drop=drop,
            )
        else:
            self.mlp = GatedMlp(
                in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, bias=mlp_bias
            )

    def forward(self, x, mask=None):
        x = x + self.drop_path(
            self.postattnmlp_scale * self.attn(self.postnorm_scale * self.norm1(x), mask)
        )
        x = x + self.drop_path(
            self.postattnmlp_scale * self.mlp(self.postnorm_scale * self.norm2(x))
        )
        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        block_depth: int,
        qkv_bias: bool,
        proj_bias: bool,
        mlp_bias: bool,
        drop: float,
        attn_drop: float,
        drop_path: float,
        act_layer: DictConfig,
        norm_layer: DictConfig,
        gated_mlp: bool,
        qk_norm: bool,
        allow_zero_attn: bool,
        depth_scale_layernorm: bool = False,
        depth_scale_attn_mlp: bool = False,
        mup_settings: Optional[DictConfig] = None,
    ):
        super().__init__()

        self.attn_rescale = bool(
            mup_settings is not None
            and mup_settings.get("use_mup", False)
            and mup_settings.get("attn_rescale", False)
        )

        self.norm1 = instantiate(norm_layer, normalized_shape=dim)

        self.postnorm_scale: float = (
            1.0 / (block_depth**0.5) if depth_scale_layernorm else 1.0
        )
        self.postattnmlp_scale: float = (
            1.0 / (block_depth**0.5) if depth_scale_attn_mlp else 1.0
        )

        if not qk_norm:
            self.self_attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                attn_rescale=self.attn_rescale,
            )
            self.cross_attn = CrossAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                attn_rescale=self.attn_rescale,
            )
        else:
            self.self_attn = NormAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                norm_layer=norm_layer,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                attn_rescale=self.attn_rescale,
            )
            self.cross_attn = NormCrossAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                norm_layer=norm_layer,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                attn_rescale=self.attn_rescale,
            )

        self.query_norm = instantiate(norm_layer, normalized_shape=dim)
        self.context_norm = instantiate(norm_layer, normalized_shape=dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = instantiate(norm_layer, normalized_shape=dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        if not gated_mlp:
            self.mlp = Mlp(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                bias=mlp_bias,
                drop=drop,
            )
        else:
            self.mlp = GatedMlp(
                in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, bias=mlp_bias
            )

    def forward(self, x, context, sa_mask=None, xa_mask=None):
        x = x + self.drop_path(
            self.postattnmlp_scale * self.self_attn(self.postnorm_scale * self.norm1(x), sa_mask)
        )
        x = x + self.drop_path(
            self.postattnmlp_scale
            * self.cross_attn(
                self.postnorm_scale * self.query_norm(x),
                self.postnorm_scale * self.context_norm(context),
                xa_mask,
            )
        )
        x = x + self.drop_path(
            self.postattnmlp_scale * self.mlp(self.postnorm_scale * self.norm2(x))
        )
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        block_depth: int,
        qkv_bias: bool,
        drop: float,
        attn_drop: float,
        drop_path: float,
        act_layer: DictConfig,
        norm_layer: DictConfig,
        gated_mlp: bool,
        allow_zero_attn: bool,
        depth_scale_layernorm: bool = False,
        depth_scale_attn_mlp: bool = False,
        mup_settings: Optional[DictConfig] = None,
    ):
        super().__init__()

        self.attn_rescale = bool(
            mup_settings is not None
            and mup_settings.get("use_mup", False)
            and mup_settings.get("attn_rescale", False)
        )

        scale = 1.0 / (block_depth**0.5) if depth_scale_layernorm else 1.0
        self.postnorm_scale: float = scale

        scale = 1.0 / (block_depth**0.5) if depth_scale_attn_mlp else 1.0
        self.postattnmlp_scale: float = scale

        self.cross_attn = CrossAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            allow_zero_attn=allow_zero_attn,
            attn_rescale=self.attn_rescale,
        )
        self.query_norm = instantiate(norm_layer, normalized_shape=dim)
        self.context_norm = instantiate(norm_layer, normalized_shape=dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = instantiate(norm_layer, normalized_shape=dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        if not gated_mlp:
            self.mlp = Mlp(
                in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop
            )
        else:
            self.mlp = GatedMlp(
                in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer
            )

    def forward(self, x, context, xa_mask=None, **kwargs):
        x = x + self.drop_path(
            self.postattnmlp_scale
            * self.cross_attn(
                self.postnorm_scale * self.query_norm(x),
                self.postnorm_scale * self.context_norm(context),
                xa_mask,
            )
        )
        x = x + self.drop_path(
            self.postattnmlp_scale * self.mlp(self.postnorm_scale * self.norm2(x))
        )
        return x
