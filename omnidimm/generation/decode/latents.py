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
"""The learned-latent family: mesh_cube3d, TRELLIS splats, triplane, partfield."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ...utils.images import to_pil as _to_pil
from .base import Context, Decoded, _register, decode_tokens, env_flag, unique_path, unwrap


def decode_mesh_cube3d(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """Cube3D latents -> trimesh objects. `infer_mesh` handles the batch itself."""
    decoded = decode_tokens(entry, ctx)
    meshes = unwrap(ctx.tokenizer).infer_mesh(decoded["data"].detach())
    out = Decoded(modality=modality, raw=decoded, meshes=list(meshes))
    for index, mesh in enumerate(out.meshes):
        path = unique_path(f"{ctx.temp_folder}/cube3d_meshes", f"mesh_{index}", ".obj")
        mesh.export(path)
        out.add_file("obj", path)
    return out


def decode_trellis(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """TRELLIS latents -> Gaussians, written as `.ply`, and optionally a turntable video."""
    decoded = decode_tokens(entry, ctx)
    grid = decoded["grid"]
    if hasattr(grid, "detach"):
        grid = grid.detach()

    tokenizer = unwrap(ctx.tokenizer)
    gaussians = tokenizer.decode_to_gs(grid)
    out = Decoded(modality=modality, raw=gaussians)

    for index, splat in enumerate(gaussians):
        path = unique_path(f"{ctx.temp_folder}/trellis_gs", f"gs_{index}", ".ply")
        splat.save_ply(path)
        out.add_file("ply", path)

    if env_flag("OMNIDIMM_TRELLIS_PLY_ONLY"):
        out.degraded = "OMNIDIMM_TRELLIS_PLY_ONLY is set — no turntable video rendered"
        return out

    try:
        videos = tokenizer.get_rotating_video_from_gs(gaussians)
    except Exception as exc:  # noqa: BLE001 — the splat renderer needs CUDA kernels that may be absent
        out.degraded = f"turntable render failed: {type(exc).__name__}: {exc}; .ply written"
        return out

    import imageio

    for index, frames in enumerate(videos):
        path = unique_path(f"{ctx.temp_folder}/trellis_vids", f"vid_{index}", ".mp4")
        imageio.mimsave(path, frames, fps=30)
        out.add_file("video", path)
    return out


def decode_triplane(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """Triplane features -> the PCA plane composite, and (with LRM) a mesh and video."""
    from einops import rearrange
    from omnidimm.tokenizers.triplane.dataset import TriplaneDataset

    decoded = decode_tokens(entry, ctx)
    planes = decoded["plane"].detach()
    if planes.ndim == 4:
        # (batch, 3*channels, h, w) -> (batch, 3, channels, h, w)
        planes = rearrange(planes, "b (d c) h w -> b d c h w", d=3)

    out = Decoded(modality=modality, raw=decoded)
    for sample in planes:
        composite = np.concatenate(
            [TriplaneDataset.get_pca_plane_image(plane.cpu().numpy()) for plane in sample], axis=1,
        )
        out.images.append(_to_pil(composite))

    if env_flag("OMNIDIMM_TRIPLANE_IMAGE_ONLY"):
        out.degraded = (
            "OMNIDIMM_TRIPLANE_IMAGE_ONLY is set — plane composites only. The mesh and video paths "
            "need the LRM checkpoint, which is not staged."
        )
        return out
    try:
        # One mesh, not a list — this tokenizer squeezes the batch dimension.
        mesh = unwrap(ctx.tokenizer).infer_mesh(planes)
        out.meshes = list(mesh) if isinstance(mesh, (list, tuple)) else [mesh]
    except Exception as exc:  # noqa: BLE001
        # Only report a missing checkpoint when that is the error we actually got.
        missing = isinstance(exc, ValueError) and "not loaded" in str(exc)
        out.degraded = (
            f"triplane mesh extraction failed: {type(exc).__name__}: {exc}"
            + (
                " — the LRM checkpoint is not loaded; set OMNIDIMM_TRIPLANE_IMAGE_ONLY=1 to ask for "
                "plane composites only."
                if missing
                else ". The plane composites above are unaffected."
            )
        )
    return out


def decode_partfield(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """Partfield features -> the PCA plane composite."""
    from omnidimm.tokenizers.partfield.data import ObjaversePartFieldDataset

    decoded = decode_tokens(entry, ctx)
    features = decoded["images"].detach()
    out = Decoded(modality=modality, raw=decoded)
    for sample in features:
        composite = np.concatenate(
            [ObjaversePartFieldDataset.get_pca_plane_image(plane.cpu().numpy()) for plane in sample], axis=1,
        )
        out.images.append(_to_pil(composite))
    return out


_register("mesh_cube3d", decode_mesh_cube3d)
_register("trellis", decode_trellis)
_register("triplane", decode_triplane)
_register("partfield", decode_partfield)
