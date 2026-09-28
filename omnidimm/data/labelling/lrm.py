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
"""The LRM path: an image -> triplane planes, and the multi-view inputs it takes."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import torch

from ...utils.tensors import unwrap as _unwrap
from .runner import MeshLabeller
from .sources import _batch, _maybe_npz


def _planes_from_image(source: Mapping[str, Any], ctx: MeshLabeller) -> np.ndarray:
    """Posed images -> the LRM triplane, through the `triplane` tokenizer's own LRM."""
    tokenizer = _unwrap(ctx.pool.tokenizers["triplane"])
    if getattr(tokenizer, "lrm", None) is None or not getattr(tokenizer, "loaded_lrm", False):
        raise NotImplementedError(
            "regressing a triplane from an image needs the LRM weights. They live at "
            "the configured tokenizer asset source — stage them under "
            "${root}/tokenizer_checkpoints/lrm_model/checkpoint/. "
            "OMNIDIMM_TRIPLANE_IMAGE_ONLY=1 also disables loading them."
        )
    image, camera = _lrm_inputs(source, ctx.device, ctx)
    lrm = tokenizer.lrm.to(image.device)
    with torch.no_grad():
        planes = lrm.forward_planes(image=image, camera=camera)
    return planes.detach().cpu().numpy()


def _lrm_inputs(source: Mapping[str, Any], device: torch.device, ctx: Any = None) -> tuple:
    """Build the same `(source_image, source_camera)` tensors as ``MVObjaverseDataset``."""
    from omnidimm.tokenizers.lrm.datasets.cam_utils import (
        build_camera_standard,
        camera_normalization_objaverse,
    )

    dataset = _mv_dataset(ctx)
    resolution = int(getattr(dataset, "source_image_res", 448) or 448)
    images = _view_images(source, resolution)
    poses = _view_poses(source, len(images))

    wanted = int(getattr(dataset, "num_source_views", 0) or 0)
    if wanted and len(images) != wanted:
        from loguru import logger

        logger.warning(
            f"triplane: the LRM was configured for num_source_views={wanted} at {resolution}px and "
            f"got {len(images)}. It will run, but the planes are conditioned on "
            f"{len(images)}/{wanted} of the views the weights were fitted on."
        )

    if getattr(dataset, "normalize_camera", False):
        poses = camera_normalization_objaverse(
            getattr(dataset, "normed_dist_to_center", "auto"), poses,
        )

    angle = source.get("camera_angle_x", source.get("fov"))
    if angle is None and source.get("focal") is None:
        raise ValueError(
            "triplane LRM inputs need camera_angle_x (or fov/focal); refusing the old silent "
            "39.6-degree fallback because it does not describe the rendered cameras"
        )
    angle_x = float(angle) if angle is not None else None
    focal = (
        float(source["focal"])
        if source.get("focal") is not None
        else float(resolution * 0.5 / np.tan(0.5 * angle_x))
    )
    centre = resolution * 0.5
    intrinsics = torch.tensor(
        [[focal, focal], [centre, centre], [float(resolution), float(resolution)]],
        dtype=torch.float32,
    )
    camera = build_camera_standard(poses, intrinsics.repeat(poses.shape[0], 1, 1))
    return images.unsqueeze(0).to(device), camera.unsqueeze(0).to(device)


def _mv_dataset(ctx: Any) -> Any:
    """The `MVObjaverseDataset` the triplane tokenizer holds, for its view count and resolution."""
    if ctx is None:
        return None
    try:
        tokenizer = _unwrap(ctx.pool.tokenizers["triplane"])
    except Exception:  # noqa: BLE001 — the caller may be labelling without a triplane tokenizer
        return None
    return getattr(tokenizer, "mv_dataset", None) or getattr(
        getattr(tokenizer, "dataset", None), "mv_dataset", None,
    )


def _view_images(source: Mapping[str, Any], resolution: int) -> torch.Tensor:
    """`(V, 3, res, res)` in [0, 1], matching MVObjaverseDataset's white RGBA path."""
    from PIL import Image
    import torch.nn.functional as F

    given = source.get("images", source.get("image"))
    entries = list(given) if isinstance(given, (list, tuple)) else [given]
    views = []
    for entry in entries:
        image = Image.open(entry) if isinstance(entry, (str, Path)) else entry
        if isinstance(image, Image.Image):
            rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
            rgba = torch.from_numpy(rgba.copy()).permute(2, 0, 1)
            tensor = rgba[:3] * rgba[3:4] + (1.0 - rgba[3:4])
        else:
            array = np.asarray(image, dtype=np.float32)
            if array.ndim == 3 and array.shape[-1] in (3, 4):
                tensor = torch.from_numpy(array.copy())
                tensor = tensor.permute(2, 0, 1)
            else:
                tensor = torch.as_tensor(array)
                if tensor.dim() != 3 or tensor.shape[0] not in (3, 4):
                    raise ValueError(f"expected an RGB/RGBA image, got shape {tuple(tensor.shape)}")
            if float(tensor.max()) > 1.5:
                tensor = tensor / 255.0
            if tensor.shape[0] == 4:
                tensor = tensor[:3] * tensor[3:4] + (1.0 - tensor[3:4])
            else:
                tensor = tensor[:3]
        views.append(tensor)

    # Match MVObjaverseDataset's resize mode and alignment settings.
    images = torch.stack(views)
    images = F.interpolate(images, size=(resolution, resolution), mode="bicubic", align_corners=True)
    return torch.clamp(images, 0.0, 1.0)


def _view_poses(source: Mapping[str, Any], count: int) -> torch.Tensor:
    """`(V, 3, 4)` camera-to-world poses, one per image."""
    given = source.get("poses", source.get("pose"))
    if given is None:
        raise ValueError("triplane from images needs a 'pose' (or 'poses') per view")
    array = np.asarray(given, dtype=np.float32)
    if array.ndim == 2:
        array = array[None]
    if array.shape[0] != count:
        raise ValueError(
            f"got {count} image(s) and {array.shape[0]} pose(s); the LRM needs one pose per view"
        )
    if array.shape[1:] not in ((4, 4), (3, 4)):
        raise ValueError(f"each camera pose must be 4x4 (or 3x4); got {array.shape[1:]}")
    return torch.from_numpy(array[:, :3])
