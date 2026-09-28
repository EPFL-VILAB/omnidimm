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
"""Point-sampled modalities: `mesh_cube3d` and `ulip`."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

from .runner import MeshLabeller, labels
from .sources import _as_trimesh, _batch, _maybe_array, _sample_points

#: Surface samples for the point-based modalities.
SURFACE_SAMPLES = 8192

#: ULIP-2's backbone is the *coloured* variant and wants (N, 6) = xyz + rgb.
ULIP_BLANK_GREY = 0.8


@labels("mesh_cube3d")
def _prepare_mesh_cube3d(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """(1, N, 6) surface samples: xyz + the sampled face's normal."""
    array = _maybe_array(source, want_columns=6)
    if array is None:
        import trimesh

        mesh = _as_trimesh(source)
        positions, face_indices = trimesh.sample.sample_surface(mesh, SURFACE_SAMPLES)
        array = np.concatenate(
            [np.asarray(positions, dtype=np.float32),
             np.asarray(mesh.face_normals[face_indices], dtype=np.float32)],
            axis=1,
        )
    return {"data": _batch(array).to(ctx.device)}


@labels("ulip")
def _prepare_ulip(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """(1, N, 6) point cloud: xyz + rgb, uniformly sampled."""
    array = _maybe_array(source, want_columns=(3, 6))
    if array is None:
        mesh = _as_trimesh(source)
        points, _ = _sample_points(mesh, SURFACE_SAMPLES)
        array = np.asarray(points, dtype=np.float32)
    if array.shape[-1] == 3:
        grey = np.full((array.shape[0], 3), ULIP_BLANK_GREY, dtype=np.float32)
        array = np.concatenate([array, grey], axis=-1)
    return {"data": _batch(array).to(ctx.device)}
