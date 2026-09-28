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
"""DINOv2 features and prediction heads for image alignment and camera pose."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ImageNet normalization used by DINOv2.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Transform parameters: rotation, log scale, and XY translation.
UNNORM_COLS = ("rot_deg", "log_inv_scale", "dx", "dy")


class DinoEncoder:
    """Encode images with frozen DINOv2 and return CLS and pooled patch features."""

    def __init__(self, model_name: str, grid: int, device: str, input_size: int) -> None:
        from transformers import AutoConfig, AutoModel

        patch = int(getattr(AutoConfig.from_pretrained(model_name), "patch_size", 14) or 14)
        if input_size % patch:
            raise ValueError(
                f"{model_name} has patch_size {patch}, which does not divide input_size "
                f"{input_size} — the token grid would not be square"
            )
        self.model = AutoModel.from_pretrained(model_name).eval().to(device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.grid, self.device, self.input_size = grid, str(device), input_size
        self.mean, self.std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
        # Infer feature dimensions from the loaded backbone.
        cls, patches = self(torch.zeros(1, input_size, input_size, 3, dtype=torch.uint8))
        self.feat_dim, self.grid_len = cls.shape[1], patches.shape[1]

    @torch.no_grad()
    def __call__(self, images_uint8: torch.Tensor):
        """Encode uint8 NHWC images as CPU float features."""
        size = self.input_size
        x = images_uint8.to(self.device).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != size or x.shape[-2] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            out = self.model(pixel_values=x).last_hidden_state          # (N, 1 + P, D)
        patches = out[:, 1:]
        side = int(round(patches.shape[1] ** 0.5))
        if side * side != patches.shape[1]:
            raise ValueError(
                f"{patches.shape[1]} patch tokens are not a square grid. DINOv3 puts 4 register "
                f"tokens after the CLS token, which this slice would fold into the grid; pipeline "
                f"A is DINOv2 only."
            )
        grid = patches.transpose(1, 2).reshape(patches.shape[0], -1, side, side)
        grid = F.adaptive_avg_pool2d(grid, self.grid).flatten(2).transpose(1, 2)
        return out[:, 0].float().cpu(), grid.float().cpu()


class AttnPool(nn.Module):
    """A single learned query attending over a sequence -> `(B, d)`."""

    def __init__(self, d_model: int, nheads: int = 8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, nheads, batch_first=True)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(self.q.expand(seq.shape[0], -1, -1), seq, seq, need_weights=False)
        return out[:, 0]


class DinoConditioner(nn.Module):
    """Project DINOv2 features into sequence and pooled conditioning vectors."""

    def __init__(self, feat_dim: int, d_model: int, nheads: int, depth: int, num_patches: int):
        super().__init__()
        self.proj_cls = nn.Linear(feat_dim, d_model)
        self.proj_grid = nn.Linear(feat_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.randn(1, 1 + num_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, nheads, dim_feedforward=4 * d_model, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.pool = AttnPool(d_model, nheads)

    def forward(self, batch: dict):
        cls = self.proj_cls(batch["dino_cls"])[:, None]                 # (B,1,d)
        grid = self.proj_grid(batch["dino_grid"])                       # (B,G,d)
        seq = self.encoder(self.norm(torch.cat([cls, grid], dim=1)) + self.pos)
        return seq, self.pool(seq)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 1000.0) -> torch.Tensor:
    """Sinusoidal embedding of a continuous t in [0,1]. `(B,)` -> `(B, dim)`."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None] * max_period
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class FiLMBlock(nn.Module):
    """A residual block whose norm is scaled and shifted by the conditioning."""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.lin = nn.Linear(dim, dim)
        self.film = nn.Linear(cond_dim, 2 * dim)
        self.act = nn.GELU()

    def forward(self, h, c):
        scale, shift = self.film(c).chunk(2, dim=-1)
        return h + self.act(self.lin(self.norm(h) * (1 + scale) + shift))


class MLPVelocity(nn.Module):
    """Predict the velocity for a compact flow target."""

    def __init__(self, target_dim: int, d_model: int, hidden: int, depth: int, t_dim: int = 128):
        super().__init__()
        self.t_dim = t_dim
        self.in_proj = nn.Linear(target_dim, hidden)
        self.blocks = nn.ModuleList([FiLMBlock(hidden, d_model + t_dim) for _ in range(depth)])
        self.out = nn.Linear(hidden, target_dim)

    def forward(self, x, t, seq, pooled):
        c = torch.cat([pooled, timestep_embedding(t, self.t_dim).to(pooled.dtype)], dim=-1)
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h, c)
        return self.out(h)


class PoseFlowModel(nn.Module):
    """Flow model for the position and roll stages."""

    def __init__(self, target_dim: int, feat_dim: int, grid_len: int, *, d_model: int,
                 cond_depth: int, net_depth: int, nheads: int):
        super().__init__()
        self.conditioner = DinoConditioner(feat_dim, d_model, nheads, cond_depth, grid_len)
        self.net = MLPVelocity(target_dim, d_model, 2 * d_model, net_depth)

    def encode_cond(self, batch: dict):
        return self.conditioner(batch)

    def velocity(self, x, t, cond):
        seq, pooled = cond
        return self.net(x, t, seq, pooled)


def resolve_cols(cols) -> tuple:
    """Resolve a column specification to sorted indices into `UNNORM_COLS`."""
    if cols is None:
        return tuple(range(len(UNNORM_COLS)))
    out = []
    for col in cols:
        if isinstance(col, str):
            if col not in UNNORM_COLS:
                raise ValueError(f"unknown un-normalisation column {col!r}; expected {UNNORM_COLS}")
            out.append(UNNORM_COLS.index(col))
        else:
            out.append(int(col))
    if not out or len(set(out)) != len(out) or any(i < 0 or i >= len(UNNORM_COLS) for i in out):
        raise ValueError(f"bad un-normalisation column spec {cols!r}")
    return tuple(sorted(out))


class UnNormRegressor(nn.Module):
    """Predict the scale and translation that restore the render framing."""

    def __init__(self, feat_dim: int, grid_len: int, *, d_model: int, cond_depth: int,
                 nheads: int, head_hidden: int, cols=None):
        super().__init__()
        self.cols = resolve_cols(cols)
        self.conditioner = DinoConditioner(feat_dim, d_model, nheads, cond_depth, grid_len)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, head_hidden),
            nn.GELU(), nn.Linear(head_hidden, head_hidden), nn.GELU(),
            nn.Linear(head_hidden, len(self.cols)),
        )
        self.register_buffer("tgt_mean", torch.zeros(len(self.cols)))
        self.register_buffer("tgt_std", torch.ones(len(self.cols)))

    def predict(self, batch: dict) -> torch.Tensor:
        """Return four transform parameters, with zeros for unpredicted components."""
        _seq, pooled = self.conditioner(batch)
        predicted = self.head(pooled) * self.tgt_std + self.tgt_mean
        full = predicted.new_zeros(predicted.shape[0], len(UNNORM_COLS))
        full[:, list(self.cols)] = predicted
        return full
