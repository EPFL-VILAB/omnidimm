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
"""The grid family: SDF, NeRF and voxel occupancy — dense volumes that become surfaces or points."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from .base import Context, Decoded, _register, decode_tokens, unique_path


def decode_sdf(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """SDF grid -> a marching-cubes mesh per sample."""
    import trimesh
    from ...data.labelling.volumes import SDFHandler

    decoded = decode_tokens(entry, ctx)
    grids = decoded["data"].detach().cpu().numpy()
    out = Decoded(modality=modality, raw=decoded)

    for index, grid in enumerate(grids):
        volume = grid[0]                     # drop the single channel
        side = volume.shape[-1]
        try:
            surface = SDFHandler.remesh(volume, side, level=2.5 / side)
            mesh = trimesh.Trimesh(
                vertices=np.asarray(surface.vertices), faces=np.asarray(surface.triangles),
            )
        except Exception as exc:  # noqa: BLE001 — an empty SDF is a real outcome, not a crash
            out.degraded = f"surface extraction failed on sample {index}: {type(exc).__name__}: {exc}"
            mesh = trimesh.Trimesh()
        out.meshes.append(mesh)
        out.add_file("obj", _export(mesh, ctx.temp_folder, "sdf", index))
    return out


def decode_nerf(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """NeRF RGBA grid -> a coloured marching-cubes mesh, plus the coloured point cloud."""
    import torch

    decoded = decode_tokens(entry, ctx)
    grids = decoded["grid"].detach().cpu()
    out = Decoded(modality=modality, raw=decoded)

    for index, grid in enumerate(grids):
        rgb, alpha = grid[:3], grid[3]
        # Alpha -> density, using the training-time depth step. Epsilon guards log(0) at alpha=1.
        depth_delta = 1.0 / ((128 // 2) - 1)
        density = -torch.log(1.0 - alpha + 1e-8) / depth_delta

        coords = _grid_coords(alpha.shape)
        colours = (rgb.permute(1, 2, 3, 0) * 255).clamp(0, 255)
        out.points.append(
            torch.cat([coords, colours, alpha.clamp(0, 1)[..., None]], dim=-1).view(-1, 7).numpy()
        )

        mesh, problem = _marching_cubes(density.numpy(), rgb)
        if problem:
            out.degraded = problem
        out.meshes.append(mesh)
        out.add_file("obj", _export(mesh, ctx.temp_folder, "nerf", index))
    return out


def decode_voxel(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """Voxel grid -> the occupied cell coordinates, thresholded at 0.5."""
    from einops import rearrange

    decoded = decode_tokens(entry, ctx)
    grids = decoded["voxels"].detach().cpu().squeeze(1)     # (N, H, W, D)
    out = Decoded(modality=modality, raw=decoded)

    _n, height, width, depth = grids.shape
    coords = _grid_coords((height, width, depth)).reshape(-1, 3)
    occupied = rearrange(grids >= 0.5, "n h w d -> n (h w d)")
    for mask in occupied:
        out.points.append(coords[mask].numpy())
    return out


# --------------------------------------------------------------------------- helpers

def _grid_coords(shape) -> "Any":
    """`linspace(-1, 1, steps=side)` per axis, meshed to `(*shape, 3)`."""
    import torch

    axes = [torch.linspace(-1.0, 1.0, steps=int(size)) for size in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def _marching_cubes(density: np.ndarray, rgb) -> Any:
    """Extract a surface at density 3.0 and interpolate its vertex colors."""
    import trimesh

    try:
        import mcubes
    except ImportError as exc:  # noqa: BLE001
        raise RuntimeError("nerf_outputs decoding needs `mcubes` (PyMCubes)") from exc

    try:
        vertices, faces = mcubes.marching_cubes(density, 3.0)
    except Exception as exc:  # noqa: BLE001 — an empty grid is a real outcome
        return trimesh.Trimesh(), f"marching cubes failed: {type(exc).__name__}: {exc}"

    colours = _vertex_colours(rgb, vertices)
    return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colours), ""


def _vertex_colours(rgb, vertices) -> Optional[np.ndarray]:
    """Trilinear RGB at each vertex, or None so the mesh is written uncoloured."""
    import torch
    import torch.nn.functional as F

    try:
        grid = rgb[None, ...].float().permute(0, 1, 4, 3, 2)      # (1, 3, D, W, H)
        points = torch.tensor(np.asarray(vertices)).float()
        for axis, size_index in enumerate((4, 3, 2)):
            points[:, axis] = (points[:, axis] / (grid.shape[size_index] - 1)) * 2 - 1
        sampled = F.grid_sample(grid, points[None, :, None, None, :], align_corners=True)
        return (sampled.clamp(0, 1).squeeze().T.cpu().numpy() * 255).astype(np.uint8)
    except Exception as exc:  # noqa: BLE001 — an uncoloured mesh beats no mesh
        print(f"warning: NeRF vertex colour sampling failed: {type(exc).__name__}: {exc}")
        return None


def _export(mesh: Any, temp_folder: str, stem: str, index: int) -> str:
    path = unique_path(f"{temp_folder}/{stem}_meshes", f"mesh_{index}", ".obj")
    mesh.export(path)
    return path


_register(["sdf", "sdf_64"], decode_sdf)
_register("nerf_outputs", decode_nerf)
_register("voxel_grid_3dvqvae", decode_voxel)
