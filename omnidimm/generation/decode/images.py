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
"""The image family: `image_cosmos`, depth, normals, canny, mask, CLIP/DINO features."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ...utils.images import to_pil as _to_pil
from .base import Context, Decoded, _register, decode_tokens


def decode_images(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """One PIL image per view."""
    tokens_per_view = int(ctx.modality_info[modality].max_tokens)
    out = Decoded(modality=modality)
    raw_per_view = []

    for view in range(max(1, ctx.n_views)):
        view_entry = _slice_view(entry, view, tokens_per_view)
        decoded = decode_tokens(view_entry, ctx)
        raw_per_view.append(decoded)
        # `decode_tokens` returns the pixels under "pred" for every image tokenizer.
        pixels = decoded["pred"]
        for tensor in pixels:
            # `tensor_to_image` wants (1, C, H, W) and returns (H, W, C) uint8.
            array = ctx.image_dataset.tensor_to_image(tensor.unsqueeze(0))[0]
            out.images.append(_to_pil(np.asarray(array)))
    out.raw = raw_per_view if len(raw_per_view) > 1 else raw_per_view[0]
    return out


def _slice_view(entry: Mapping[str, Any], view: int, tokens_per_view: int) -> dict:
    """One view's slice of a multi-view entry, tensors only."""
    import torch

    start, stop = tokens_per_view * view, tokens_per_view * (view + 1)
    return {
        key: (value[:, start:stop] if isinstance(value, torch.Tensor) else value)
        for key, value in entry.items()
    }


_register(
    [
        "image_cosmos",
        "image_cosmos_448",
        "depth_cosmos",
        "depth_cosmos_224_8",
        "canny_edges",
        "mask",
        "normals_v2@224",
        "normals_v2",
        "CLIP-B16",
        "CLIP-B16-224",
        "DINOv2-B14",
        "DINOv2-B14-224",
        "unposed_image_cosmos",
    ],
    decode_images,
)
