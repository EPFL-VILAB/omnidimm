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
"""Per-modality ray grids: the kwargs `tf_matrix_to_rays` must be called with."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

# Modalities whose training-time rays came from cosmos's `_transform_image_and_get_rays`, i.e.
COSMOS_PIPELINE_MODALITIES = frozenset({
    "image_cosmos",
    "image_cosmos_448",
    "depth_cosmos",
    "depth_cosmos_224_8",
    "unposed_image_cosmos",
})

# The Objaverse render pipeline emits square 512x512 images.
COSMOS_SOURCE_RENDER_SIZE = 512

# Fallback patch size when a modality declares no `image_size`.
_FALLBACK_PATCH_SIZE = 16


def patches_per_dim(modality: str, modality_info: Mapping[str, Any]) -> Optional[int]:
    """Patch-grid side length, from `max_tokens`. `None` when the modality has no square grid."""
    info = modality_info.get(modality)
    # Only valid for multiview modalities
    if info is None or info.get("type") not in ("multi_non_seq", "multi_img"):
        return None

    # We're assuming square patch grids
    max_tokens = int(info["max_tokens"])
    side = int(round(max_tokens**0.5))

    return side if side * side == max_tokens else None


def image_size(modality: str, modality_info: Mapping[str, Any], side: int) -> int:
    """The modality's image size, falling back to `side * 16`"""
    info = modality_info.get(modality) or {}
    declared = info.get("image_size")
    return int(declared) if declared is not None else side * _FALLBACK_PATCH_SIZE


def crop_width(size: int, source_render: int = COSMOS_SOURCE_RENDER_SIZE) -> float:
    """`2 * source_render / image_size` — the cosmos pipeline's training crop width"""
    if size <= 0:
        raise ValueError(f"image size must be positive, got {size}")
    return 2.0 * float(source_render) / float(size)


def ray_kwargs(
    modality: str,
    modality_info: Mapping[str, Any],
    *,
    camera_angle_x: Optional[float] = None,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """The kwargs for `dataset.tf_matrix_to_rays(transform_matrix, **kwargs)`."""
    import torch

    fov: Dict[str, Any] = (
        {} if camera_angle_x is None else {"camera_angle_x": float(camera_angle_x)}
    )

    # Raw rgb is processed differently
    if modality in ("raw_rgb", "raw_rgb_448"):
        info = modality_info[modality]
        return {
            "image_sizes": [int(info["image_size"])],
            "patch_sizes": [int(info["patch_size"])],
            **fov,
        }

    side = patches_per_dim(modality, modality_info)
    if side is None:
        return dict(fov)

    out: Dict[str, Any] = {"num_patches_x": side, "num_patches_y": side, **fov}
    if modality in COSMOS_PIPELINE_MODALITIES:
        width = crop_width(image_size(modality, modality_info, side))
        out["crop_params"] = torch.tensor([0.0, 0.0, width, 1.0], device=device)

    return out


def make_rays(
    modality: str,
    transform_matrix: Any,
    modality_info: Mapping[str, Any],
    dataset: Any,
    device: Any,
    camera_angle_x: Optional[float] = None,
    flat: bool = True,
) -> Any:
    """This modality's Plücker ray grid for one camera."""
    import torch
    from einops import rearrange

    rays = dataset.tf_matrix_to_rays(
        torch.tensor(transform_matrix).float(),
        **ray_kwargs(modality, modality_info, camera_angle_x=camera_angle_x),
    )
    # Raw RGB rays need to be unpacked like this
    if isinstance(rays, dict):
        if len(rays) != 1:
            raise RuntimeError(f"expected one rays entry for {modality!r}, got keys {list(rays)}")
        rays = next(iter(rays.values()))

    # Correct the ray shape for the model: (dim, h, w) -> (1, dim, h, w) -> (1, tokens, dim)
    rays = rays.unsqueeze(0).to(device)
    if flat and rays.ndim == 4:
        rays = rearrange(rays, "b dim h w -> b (h w) dim")

    return rays


def dino_global_centers(
    transform_matrix: Any,
    num_tokens: int,
    device: Any,
    num_patches: int = 16,
) -> Any:
    """`DINOv2-B14-global`'s centres: one mean ray origin, tiled to `num_tokens`"""
    import torch

    from ...tokenizers.image.data import BlenderImageDataset

    matrix = torch.tensor(transform_matrix, dtype=torch.float32)
    rays = BlenderImageDataset.tf_matrix_to_rays(
        matrix,
        num_patches_x=num_patches,
        num_patches_y=num_patches,
    )
    centre = rays[:3].mean(dim=(-2, -1))  # (3,)

    return centre.view(1, 1, 3).repeat(1, num_tokens, 1).to(device)
