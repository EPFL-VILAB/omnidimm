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
"""Learned-feature modalities: `partfield` and `triplane`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch

from .runner import MeshLabeller, labels
from ...utils.tensors import unwrap as _unwrap
from .lrm import _lrm_inputs, _planes_from_image
from .sources import _as_trimesh, _batch, _maybe_npz


@labels("partfield")
def _prepare_partfield(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """(1, 3, C, H, W) PartField triplane features from a mesh."""
    planes = _maybe_npz(source, keys=("planes", "partfield_planes"))
    if planes is None:
        dataset = partfield_dataset(load_model=True)
        mesh = _partfield_mesh(source, dataset)
        points = type(dataset).sample_points_for_planes(mesh, dataset.pc_num_pts)
        cache = os.path.join(ctx.pool.temp_folder, "partfield_planes.npz")
        planes = np.asarray(dataset.gen_partfield_planes(points, cache)["partfield_planes"])
    tensor = torch.as_tensor(np.asarray(planes, dtype=np.float32))
    if tensor.dim() == 4:  # (3, C, H, W) -> add the batch axis
        tensor = tensor.unsqueeze(0)
    return {"images": tensor.to(ctx.device)}


def _partfield_mesh(source: Any, dataset: Any) -> Any:
    if isinstance(source, (str, Path)):
        return type(dataset).load_mesh(str(source))
    return _as_trimesh(source)


def partfield_dataset(load_model: bool = False) -> Any:
    """`ObjaversePartFieldDataset` with only the attributes its mesh/feature methods read."""
    from accelerate import Accelerator
    from omnidimm.tokenizers.partfield.data import ObjaversePartFieldDataset

    dataset = ObjaversePartFieldDataset.__new__(ObjaversePartFieldDataset)
    dataset.cache = os.environ.get("OMNIDIMM_TOKENIZER_CKPT_ROOT", os.getcwd())
    dataset.partfield_checkpoint = None
    dataset.load_partfield_model = load_model
    dataset.partfield_cfg = dataset.get_config()
    dataset.pc_num_pts = 100_000
    dataset.accelerator = Accelerator()
    dataset.accel_device = dataset.accelerator.device
    if load_model:
        dataset.init_partfield_models()
    return dataset


@labels("triplane")
def _prepare_triplane(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """Prepare a triplane tensor from supplied data or posed images."""
    planes = _maybe_npz(source, keys=("plane", "planes", "triplane"))
    tokenizer = _unwrap(ctx.pool.tokenizers[modality])
    # Read the checkpoint width before interpreting 4-D inputs.
    width = _plane_width(tokenizer)
    if planes is not None:
        return {"plane": _plane_payload(planes, width).to(ctx.device)}
    if not isinstance(source, Mapping) or not (source.keys() & {"image", "images"}):
        raise NotImplementedError(
            "triplane needs either precomputed planes (an array, or a .npz holding 'plane') or "
            "`{'images': [<PIL/array>, ...], 'poses': [<4x4>, ...]}` to run through the LRM "
            "(12 views at 448px is what it was configured for). The LRM weights ship separately "
            "from OmniDiMM; OMNIDIMM_TRIPLANE_IMAGE_ONLY=1 disables loading them, and this path needs "
            "them loaded."
        )
    if getattr(tokenizer, "triplane_inputs", True):
        return {"plane": _plane_payload(_planes_from_image(source, ctx), width).to(ctx.device)}
    image, camera = _lrm_inputs(source, ctx.device, ctx)
    return {"source_image": image, "source_camera": camera}


def _plane_width(tokenizer: Any) -> Optional[int]:
    """The image-like channel width a `plane` payload must have, off the checkpoint."""
    quantizer = getattr(tokenizer, "quantizer", None)
    channels = getattr(quantizer, "n_channels", None)
    if channels is None:
        return None
    folded = getattr(quantizer, "concat_batch_axis", False) or getattr(
        quantizer, "concat_horizontal_axis", False
    )
    return int(channels) * 3 if folded else int(channels)


def _plane_payload(planes: Any, width: Optional[int] = None) -> torch.Tensor:
    """Anything plane-shaped -> the `(B, 3 * C, H, W)` **image-like** tensor `plane` means."""
    tensor = torch.as_tensor(np.asarray(planes, dtype=np.float32))
    side = tensor.shape[-2:]
    if tensor.dim() == 5:                       # (B, 3, C, H, W) — the LRM's own output
        payload = tensor.flatten(1, 2)
    elif tensor.dim() == 4:
        if width is not None:
            if tensor.shape[1] == width:        # (B, 3C, H, W) — already image-like
                payload = tensor
            elif tensor.shape[0] * tensor.shape[1] == width:
                payload = tensor.reshape(1, -1, *side)
            else:
                raise ValueError(
                    f"a 4-D triplane must be either (B, {width}, H, W) or (3, {width // 3}, H, W); "
                    f"got {tuple(tensor.shape)}, which is neither"
                )
        else:
            payload = tensor.reshape(1, -1, *side) if tensor.shape[0] == 3 else tensor
    elif tensor.dim() == 3:                     # ((3 C), H, W) — one sample, the dataset's form
        payload = tensor.unsqueeze(0)
    else:
        raise ValueError(
            f"a triplane must be (3, C, H, W) or (B, 3, C, H, W) — or already image-like "
            f"(B, 3*C, H, W) — got {tuple(tensor.shape)}"
        )
    if width is not None and payload.shape[1] != width:
        raise ValueError(
            f"the triplane quantizer takes {width} image-like channels; {tuple(tensor.shape)} "
            f"collapses to {tuple(payload.shape)}. A plane count or channel width that disagrees "
            f"with the checkpoint tokenizes to something the model never saw."
        )
    return payload


