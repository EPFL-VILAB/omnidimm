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
"""Reading an asset the caller handed in, whatever form it took."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch

from ...utils.tensors import unwrap as _unwrap

#: Mesh containers a source path may name.
MESH_SUFFIXES = frozenset({".glb", ".gltf", ".obj", ".ply", ".fbx", ".blend"})

#: Marker for meshes already normalized before reuse.
_PREPARED = "_omnidimm_prepared"


def _prepared(mesh: Any) -> bool:
    return bool(getattr(mesh, _PREPARED, False))


def _mark(mesh: Any) -> Any:
    try:
        setattr(mesh, _PREPARED, True)
    except AttributeError:      # open3d geometry rejects new attributes on some builds
        pass
    return mesh


def prepare_mesh(mesh: Any, *, kind: str = "trimesh") -> Any:
    """Clean, rotate and normalise a mesh the way the training pipeline did."""
    if _prepared(mesh):
        return mesh
    if kind == "open3d":
        from ..geometry import prepare_open3d_mesh

        return _mark(prepare_open3d_mesh(mesh))
    from ..geometry import prepare_trimesh_mesh

    return _mark(prepare_trimesh_mesh(mesh))


def _as_pair(result: Any) -> tuple:
    """`tokenize` returns `(tokens, centers)` for most modalities and bare tokens for a few."""
    if isinstance(result, (tuple, list)):
        return (result[0], result[1] if len(result) > 1 else None)
    return (result, None)


def _batch(array: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))
    return tensor if tensor.dim() == 3 else tensor.unsqueeze(0)


def _sample_points(mesh: Any, count: int) -> tuple:
    import trimesh

    return trimesh.sample.sample_surface(mesh, count)


def _as_trimesh(source: Any, *, prepare: bool = True) -> Any:
    """A `trimesh.Trimesh`, cleaned/rotated/normalised the way training loaded meshes."""
    import trimesh

    if isinstance(source, trimesh.Trimesh):
        mesh = source
    elif isinstance(source, trimesh.Scene):
        mesh = source.to_mesh() if hasattr(source, "to_mesh") else source.dump(concatenate=True)
    elif isinstance(source, (str, Path)):
        # Try both mesh loaders because Objaverse GLB files vary.
        from ..geometry import load_mesh

        mesh = _trimesh_from_o3d(load_mesh(str(source)))
    else:
        raise TypeError(
            f"cannot read a mesh from {type(source).__name__}; pass a path, a trimesh, or the "
            f"modality's own array"
        )
    return prepare_mesh(mesh) if prepare else mesh


def _trimesh_from_o3d(mesh: Any) -> Any:
    """open3d `TriangleMesh` -> `trimesh.Trimesh`, keeping vertex normals if present."""
    import trimesh

    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.triangles, dtype=np.int64),
        process=False,
    )


def _as_o3d_mesh(source: Any, *, prepare: bool = True) -> Any:
    """An open3d `TriangleMesh`, which the SDF and voxel handlers are written against."""
    import open3d as o3d

    if isinstance(source, o3d.geometry.TriangleMesh):
        mesh = source
    elif isinstance(source, (str, Path)):
        from ..geometry import load_mesh

        mesh = load_mesh(str(source))
        if len(mesh.triangles) == 0:
            raise ValueError(f"open3d read no triangles from {source}")
    else:
        inner = _as_trimesh(source, prepare=False)
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(inner.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(inner.faces, dtype=np.int32)),
        )
        if _prepared(inner):
            _mark(mesh)
        mesh.compute_vertex_normals()
    mesh = prepare_mesh(mesh, kind="open3d") if prepare else mesh
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


def _maybe_array(source: Any, want_columns: Any) -> Optional[np.ndarray]:
    """`source` as an (N, C) point array when it already is one, else None."""
    wanted = (want_columns,) if isinstance(want_columns, int) else tuple(want_columns)
    array = _maybe_npz(source, keys=("points", "data"))
    if array is None:
        return None
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or array.shape[-1] not in wanted:
        raise ValueError(
            f"expected an (N, {'/'.join(str(c) for c in wanted)}) array, got shape {array.shape}"
        )
    return array


def _maybe_grid(source: Any, side: int, keys: tuple) -> Optional[np.ndarray]:
    """`source` as an (S, S, S) grid when it already is one, else None."""
    grid = _maybe_npz(source, keys=keys)
    if grid is None:
        return None
    grid = np.asarray(grid, dtype=np.float32).squeeze()
    if grid.shape != (side, side, side):
        raise ValueError(f"expected a ({side}, {side}, {side}) grid, got {grid.shape}")
    return grid


def _maybe_npz(source: Any, keys: tuple, whole: bool = False) -> Any:
    """The array `source` already is, or the first of `keys` inside its `.npz`. None if neither."""
    if isinstance(source, np.ndarray):
        return None if whole else source
    if isinstance(source, torch.Tensor):
        return None if whole else source.detach().cpu().numpy()
    if isinstance(source, Mapping):
        for key in keys:
            if key in source:
                return dict(source) if whole else source[key]
        return None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in MESH_SUFFIXES or not path.is_file():
            return None
        if path.suffix.lower() == ".npy":
            return None if whole else np.load(path)
        if path.suffix.lower() == ".npz":
            with np.load(path) as data:
                if whole:
                    return {key: data[key] for key in data.files} if keys[0] in data.files else None
                for key in keys:
                    if key in data.files:
                        return data[key]
                return data[data.files[0]] if len(data.files) == 1 else None
    return None
