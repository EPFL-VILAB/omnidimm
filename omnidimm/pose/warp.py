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
"""Compose image alignment transforms and apply them to RGB or RGBA images."""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import torch

# Fraction of the frame occupied by the normalized object bbox.
SCALE_PERCENT = 0.95
ALPHA_THRESHOLD = 5 / 255.0
RENDER_BACKGROUND_TILE = Path(__file__).with_name("render_background_tile.png")


@functools.lru_cache(maxsize=1)
def _background_tile() -> np.ndarray:
    from PIL import Image

    if not RENDER_BACKGROUND_TILE.is_file():
        raise FileNotFoundError(f"missing pose background tile: {RENDER_BACKGROUND_TILE}")
    return np.asarray(Image.open(RENDER_BACKGROUND_TILE).convert("RGB"))


def render_background(height: int, width: int) -> np.ndarray:
    """Return the tiled Blender render background at `(height, width)`."""
    tile = _background_tile()
    repeats = (height // tile.shape[0] + 1, width // tile.shape[1] + 1, 1)
    return np.tile(tile, repeats)[:height, :width]


def roll_renorm_affine(alpha: torch.Tensor, roll_deg: float, *,
                       scale_percent: float = SCALE_PERCENT,
                       alpha_threshold: float = ALPHA_THRESHOLD):
    """Return forward and inverse parameters for roll normalization."""
    height, width = alpha.shape[-2:]
    yx = (alpha >= alpha_threshold).nonzero(as_tuple=False).float()
    if yx.numel() == 0:                                     # no silhouette to normalize
        return (dict(angle=0.0, translate=[0.0, 0.0], scale=1.0, shear=[0.0, 0.0]),
                [0.0, 0.0, 0.0, 0.0])
    cos, sin = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    # Rotate around the image centre.
    x, y = yx[:, 1] - (width - 1) / 2, yx[:, 0] - (height - 1) / 2
    rx, ry = x * cos - y * sin, x * sin + y * cos
    x1, x2 = rx.min().item(), rx.max().item()
    y1, y2 = ry.min().item(), ry.max().item()
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2                   # centre of the rotated bbox
    scale = scale_percent * min(width / max(1.0, x2 - x1), height / max(1.0, y2 - y1))
    fwd = dict(angle=roll_deg, translate=[-scale * cx, -scale * cy], scale=scale,
               shear=[0.0, 0.0])
    inv = [-roll_deg, -math.log(scale), (cx * cos + cy * sin) / width,
           (-cx * sin + cy * cos) / height]
    return fwd, inv


def unroll_renormalize(image_rgba: np.ndarray, roll_deg: float):
    """Rotate an RGBA image upright and return it with its forward transform."""
    import torchvision.transforms.functional as TF

    x = torch.from_numpy(np.ascontiguousarray(image_rgba)).permute(2, 0, 1).float() / 255.0
    if x.shape[0] != 4:
        raise ValueError(f"unroll_renormalize needs RGBA (real alpha), got {x.shape[0]} channels")
    fwd, _inv = roll_renorm_affine(x[3], float(roll_deg))
    out = TF.affine(x, fill=[0.0] * 4, **fwd)
    return (out.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy(), fwd


def unnorm_params_to_affine(params, width: int, height: int) -> dict:
    """Convert predicted alignment parameters to pixel-space affine settings."""
    rot, log_inv_scale, dx, dy = (float(v) for v in params)
    return dict(angle=rot, translate=[dx * width, dy * height],
                scale=math.exp(log_inv_scale), shear=[0.0, 0.0])


def compose_affine(first: dict, second: dict) -> dict:
    """Compose two `TF.affine` transforms in order."""
    a1, s1, t1 = float(first["angle"]), float(first["scale"]), list(first["translate"])
    a2, s2, t2 = float(second["angle"]), float(second["scale"]), list(second["translate"])
    cos, sin = math.cos(math.radians(a2)), math.sin(math.radians(a2))
    return dict(angle=a1 + a2, scale=s1 * s2, shear=[0.0, 0.0],
                translate=[t2[0] + s2 * (cos * t1[0] - sin * t1[1]),
                           t2[1] + s2 * (sin * t1[0] + cos * t1[1])])


def apply_affine(image_uint8: np.ndarray, kwargs: dict, bg: str = "render",
                 return_coverage: bool = False):
    """Warp an RGB or RGBA image and composite it onto the requested background."""
    import torchvision.transforms.functional as TF

    x = torch.from_numpy(np.ascontiguousarray(image_uint8)).permute(2, 0, 1).float() / 255.0
    channels = x.shape[0]

    def warp(v: torch.Tensor) -> torch.Tensor:
        # Keep interpolation nearest and translations on whole pixels.
        return TF.affine(
            v, angle=float(kwargs["angle"]), scale=float(kwargs["scale"]),
            translate=[int(kwargs["translate"][0]), int(kwargs["translate"][1])],
            shear=[0.0, 0.0], interpolation=TF.InterpolationMode.NEAREST,
            fill=[0.0] * v.shape[0],
        ).clamp(0, 1)

    if channels == 4:
        out = warp(x)
        rgb, alpha = out[:3], out[3:4]
    else:                                       # key non-white pixels as the object
        rgb = warp(x)
        alpha = warp((x.max(0, keepdim=True).values < 0.985).float())
    if bg == "render":
        plate = torch.from_numpy(
            render_background(rgb.shape[1], rgb.shape[2]).copy()
        ).permute(2, 0, 1).float() / 255.0
        out = (rgb * alpha + plate * (1 - alpha)).clamp(0, 1)
    else:
        base = 0.0 if bg == "black" else 1.0
        out = (rgb * alpha + base * (1 - alpha)).clamp(0, 1)
    picture = (out * 255).round().byte().permute(1, 2, 0).numpy()
    if return_coverage:
        return picture, (alpha[0] > 0).numpy()
    return picture
