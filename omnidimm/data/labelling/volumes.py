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
"""Prepare dense-grid inputs for SDF, voxel, and NeRF modalities.

Grid side lengths follow the modality token configuration.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import numpy as np
import open3d as o3d
import torch
from pydantic import BaseModel

from .runner import TRELLIS_GRID, MeshLabeller, labels
from ...utils.tensors import unwrap as _unwrap
from ..geometry import get_extrinsic, normalize_mesh, prepare_open3d_mesh
from .lrm import _lrm_inputs, _planes_from_image
from .modality_base import ModalityBase
from .sources import _as_o3d_mesh, _batch, _maybe_grid, _maybe_npz


@labels("sdf_64")
def _prepare_sdf(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """Prepare an ``(1, 1, S, S, S)`` SDF grid at the declared side length.

    The handler spans a two-metre cube, so it uses ``S / 2`` points per metre.
    """
    grid = _maybe_grid(source, ctx.side(modality), keys=("sdf", "data"))
    if grid is None:
        side = ctx.side(modality)
        handler = SDFHandler(SDFConfig(gen_points_per_meter=side // 2, normalize=True))
        # Let the handler normalize the mesh exactly once.
        grid = np.asarray(handler.generate(_as_o3d_mesh(source, prepare=False)), dtype=np.float32)
    return {"data": torch.from_numpy(grid).unsqueeze(0).unsqueeze(0).to(ctx.device)}


@labels("voxel_grid_3dvqvae")
def _prepare_voxel(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """Prepare an ``(1, 1, S, S, S)`` occupancy grid by voxelizing at ``2S`` and pooling to ``S``."""
    side = ctx.side(modality)
    grid = _maybe_grid(source, side, keys=("voxels", "grid", "data"))
    if grid is None:
        fine = 2 * side
        handler = VoxelGridHandler(
            VoxelGridConfig(
                grid_type=VoxelGridType.surface,
                gen_points_per_meter=fine // 2,
                normalize=True,
            )
        )
        # Let the handler normalize the mesh exactly once.
        voxels = handler.generate(_as_o3d_mesh(source, prepare=False))
        indices = np.asarray([v.grid_index for v in voxels.get_voxels()], dtype=np.int64)
        if indices.size == 0:
            raise ValueError(
                "voxelisation produced no occupied cells — the mesh is empty or degenerate"
            )
        indices = np.clip(indices * side // fine, 0, side - 1)
        grid = np.zeros((side, side, side), dtype=np.float32)
        grid[indices[:, 0], indices[:, 1], indices[:, 2]] = 1.0
    return {"voxels": torch.from_numpy(grid).unsqueeze(0).unsqueeze(0).to(ctx.device)}


# --------------------------------------------------------------------------- prepare: learned


@labels("nerf_outputs")
def _prepare_nerf(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """Prepare a density-and-colour grid from a saved grid, triplane, or posed images.

    Posed-image inputs use ``image``/``images`` with matching ``pose``/``poses`` keys.
    """
    grid = _maybe_npz(source, keys=("grid", "data", "nerf"))
    if grid is not None:
        tensor = torch.as_tensor(np.asarray(grid, dtype=np.float32))
        return {"grid": (tensor if tensor.dim() == 5 else tensor.unsqueeze(0)).to(ctx.device)}

    planes = _maybe_npz(source, keys=("plane", "planes", "triplane"))
    if planes is None and isinstance(source, Mapping) and (source.keys() & {"image", "images"}):
        # Accept singular and plural image keys, matching the triplane route.
        planes = _planes_from_image(source, ctx)
    if planes is None:
        raise NotImplementedError(
            f"nerf_outputs needs one of: a precomputed ({ctx.side(modality)}^3) grid (array or a "
            f".npz holding 'grid'); a triplane (a .npz holding 'plane'), which is sampled into a "
            f"grid by the LRM synthesizer; or {{'images': [<PIL/array>, ...], 'poses': [<4x4>, ...]}} "
            f"(singular keys accepted too) to regress the triplane first. The last two need the LRM "
            f"checkpoint at {{root}}/tokenizer_checkpoints/lrm_model/checkpoint/model.safetensors."
        )
    tensor = torch.as_tensor(np.asarray(planes, dtype=np.float32))
    if tensor.dim() == 4:
        tensor = tensor.unsqueeze(0)
    # Keep the 5-D plane layout required by the synthesizer.
    return {"grid": nerf_grid_from_planes(tensor.to(ctx.device), ctx, modality)}


def nerf_grid_from_planes(planes: torch.Tensor, ctx: MeshLabeller, modality: str) -> torch.Tensor:
    """Sample a triplane into the grid format expected by the NeRF tokenizer.

    The output uses the configured RGB/alpha channels and tokenizer resolution.
    """
    dataset_cfg = ctx.pool.modality_cfg(modality).test_dataset
    renderer = _nerf_renderer(ctx, modality)
    kwargs = renderer.rendering_kwargs
    aabb = float(kwargs["sampler_bbox_max"]) - float(kwargs["sampler_bbox_min"])
    n_points = int(aabb * int(dataset_cfg.gen_points_per_meter))

    with torch.no_grad():
        features = renderer.forward_grid(planes.to(ctx.device), n_points)
    rgb = features["rgb"][0].permute(3, 0, 1, 2)
    sigma = features["sigma"][0].permute(3, 0, 1, 2)
    depth_delta = 1 / (int(kwargs["depth_resolution"]) - 1)
    alpha = 1 - torch.exp(-sigma * depth_delta)

    data_type = str(dataset_cfg.data_type)
    if data_type == "rgb":
        grid = rgb
    elif data_type == "sigma":
        grid = alpha
    elif data_type == "both":
        grid = torch.cat([rgb, alpha], dim=0)
    else:
        raise ValueError(f"unknown nerf data_type {data_type!r}")

    want = 2 * int(dataset_cfg.points_per_meter)
    if want != ctx.side(modality):
        raise ValueError(
            f"the nerf config generates a {want}^3 grid but modality_info declares "
            f"{ctx.side(modality)}^3 (max_tokens={int(ctx.modality_info[modality].max_tokens)}). "
            f"One of the two is wrong; a mismatched grid tokenizes fine and conditions at the "
            f"wrong scale."
        )
    if grid.shape[-1] != want:
        grid = torch.nn.functional.interpolate(
            grid.unsqueeze(0), size=want, mode="trilinear", align_corners=False,
        ).squeeze(0)
    return grid.unsqueeze(0).to(ctx.device)


def _nerf_renderer(ctx: MeshLabeller, modality: str) -> Any:
    """Build and cache the configured triplane synthesizer with its checkpoint."""
    cached = getattr(ctx, "_nerf_renderer", None)
    if cached is not None:
        return cached

    from hydra.utils import instantiate
    from omnidimm.tokenizers.nerf_outputs_grid.data import NerfOutputsDataset

    dataset_cfg = ctx.pool.modality_cfg(modality).test_dataset
    checkpoint = str(dataset_cfg.lrm_ckpt)
    if not Path(checkpoint).is_file():
        raise NotImplementedError(
            f"the LRM checkpoint is not at {checkpoint}. The synthesizer weights that turn a "
            f"triplane into a nerf grid are inside it (the `synthesizer.*` keys), so this path "
            "needs it too. Stage it from the configured tokenizer asset source under "
            "tokenizer_checkpoints/lrm_model/checkpoint/."
        )
    renderer = instantiate(dataset_cfg.renderer)
    NerfOutputsDataset.load_renderer_ckpt(
        SimpleNamespace(renderer=renderer, lrm_ckpt=checkpoint)
    )
    renderer = renderer.eval().to(ctx.device)
    ctx._nerf_renderer = renderer
    return renderer


# --------------------------------------------------------------------------- the SDF handler


class SDFConfig(BaseModel):
    """Configuration for generating a SDF from a mesh.

    Args:

    """

    gen_points_per_meter: int = 128
    points_per_meter: int = 32
    normalize: bool = True
    signed: bool = False
    truncate: bool = True
    truncation_distance: float = 0.5


class SDFHandler(ModalityBase):
    """Handler for dealing with sdfs from meshes."""

    def __init__(self, config: SDFConfig) -> None:
        self.config = config

        self.cubic_size = 2.0  # 2.0 == unit cube

    def generate(
        self, geom_in: o3d.geometry.TriangleMesh, force_no_normalization: bool = False
    ) -> np.ndarray:
        """Generate a sdf from a mesh.

        Args:
            geom_in: Mesh to generate sdf from.

        Returns:
            SDF generated from the mesh.
        """

        if self.config.normalize and not force_no_normalization:
            geom_in = prepare_open3d_mesh(geom_in)

        # We do this for now because we need to input unnormalized meshes for cmit but still get full sdfs
        min_bound = np.array([-self.cubic_size / 2, -self.cubic_size / 2, -self.cubic_size / 2])
        max_bound = np.array([self.cubic_size / 2, self.cubic_size / 2, self.cubic_size / 2])

        h, w, d = np.round(((max_bound - min_bound) * self.config.gen_points_per_meter)).astype(int)

        # Doesn't work with regular mesh
        mesh = o3d.t.geometry.TriangleMesh.from_legacy(geom_in)

        scene = o3d.t.geometry.RaycastingScene()
        _ = scene.add_triangles(mesh)

        # Make the grid of points to query over
        hs = np.linspace(min_bound[0], max_bound[0], num=h)
        ws = np.linspace(min_bound[1], max_bound[1], num=w)
        ds = np.linspace(min_bound[2], max_bound[2], num=d)
        locs_grid = np.stack(np.meshgrid(hs, ws, ds, indexing="ij"), axis=-1).astype(np.float32)

        if self.config.signed:
            sdf = scene.compute_signed_distance(locs_grid).numpy()
        else:
            sdf = scene.compute_distance(locs_grid).numpy()

        return sdf

    def save(self, geometry: np.ndarray, path: str) -> None:
        """Save the sdf to a file.

        Args:
            geometry: SDF to save.
            path: Path to save the sdf to.
        """
        np.savez(path, sdf=geometry)

    def load(self, path: str) -> np.ndarray:
        """Load the sdf from a file.

        Args:
            path: Path to load the sdf from.

        Returns:
            SDF loaded from the file.
        """
        return np.load(path, allow_pickle=True)["sdf"]

    @staticmethod
    def remesh(
        sdf: np.ndarray, points_per_meter, level=None, normalize: bool = True
    ) -> o3d.geometry.TriangleMesh:
        from skimage import measure

        verts, faces, norms, vals = measure.marching_cubes(
            sdf,
            level=level if level is not None else 1 / points_per_meter,
            spacing=[1 / points_per_meter] * 3,
        )

        mesh = o3d.geometry.TriangleMesh(
            vertices=o3d.utility.Vector3dVector(verts), triangles=o3d.utility.Vector3iVector(faces)
        )

        if normalize:
            mesh = normalize_mesh(mesh)

        mesh.vertex_normals = o3d.utility.Vector3dVector(norms)

        return mesh


# --------------------------------------------------------------------------- the voxel handler
#
# voxel_carving function is adapted from the Open3D tutorial:
# https://www.open3d.org/docs/latest/tutorial/Advanced/voxelization.html


class VoxelGridType(str, Enum):
    """Type of voxel grid to generate"""

    surface = "surface"
    dense = "dense"


class VoxelGridConfig(BaseModel):
    """Configuration for generating a voxel grid from a mesh.

    Args:
        grid_type: Type of voxel grid to generate.
        voxel_resolution: Resolution of the voxel grid.
    """

    grid_type: VoxelGridType
    gen_points_per_meter: int = 128  # Number of points per meter to generate the voxel grid
    points_per_meter: int = (
        256  # 1024 (now 512) takes ~1 hour to generate dense grid, 512 (now 256) takes ~2 min
    )
    normalize: bool = True


def voxel_carving(
    mesh,
    camera_sphere,
    cubic_size,
    voxel_resolution,
    w=512,
    h=512,
    use_depth=True,
):
    mesh.compute_vertex_normals()

    # setup dense voxel grid
    voxel_carving = o3d.geometry.VoxelGrid.create_dense(
        width=cubic_size,
        height=cubic_size,
        depth=cubic_size,
        voxel_size=cubic_size / voxel_resolution,
        origin=[-cubic_size / 2.0, -cubic_size / 2.0, -cubic_size / 2.0],
        color=[0, 0, 0],
    )

    # setup visualizer to render depthmaps
    vis = o3d.visualization.Visualizer()  # type: ignore
    vis.create_window(width=w, height=h, visible=False)
    vis.add_geometry(mesh)
    # By default meshes are single-sided in the open3d viz. This turns on showing the back face.
    vis.get_render_option().mesh_show_back_face = True
    ctr = vis.get_view_control()
    param = ctr.convert_to_pinhole_camera_parameters()

    # carve voxel grid
    pcd_agg = o3d.geometry.PointCloud()
    centers_pts = np.zeros((len(camera_sphere.vertices), 3))
    for cid, xyz in enumerate(camera_sphere.vertices):
        # get new camera pose
        trans = get_extrinsic(xyz)
        param.extrinsic = trans
        c = np.linalg.inv(trans).dot(np.asarray([0, 0, 0, 1]).transpose())
        centers_pts[cid, :] = c[:3]
        ctr.convert_from_pinhole_camera_parameters(param, True)

        # capture depth image and make a point cloud
        vis.poll_events()
        vis.update_renderer()
        depth = vis.capture_depth_float_buffer(False)
        pcd_agg += o3d.geometry.PointCloud.create_from_depth_image(
            o3d.geometry.Image(depth), param.intrinsic, param.extrinsic, depth_scale=1
        )

        # depth map carving method
        if use_depth:
            voxel_carving.carve_depth_map(o3d.geometry.Image(depth), param)
        else:
            voxel_carving.carve_silhouette(o3d.geometry.Image(depth), param)
    vis.destroy_window()

    return voxel_carving


class VoxelGridHandler(ModalityBase):
    """Handler for dealing with voxel grids from meshes."""

    def __init__(self, config: VoxelGridConfig) -> None:
        self.config = config

        self.cubic_size = 2.0  # 2.0 == unit cube

    def generate(self, geom_in: o3d.geometry.TriangleMesh) -> o3d.geometry.VoxelGrid:
        """Generate a voxel grid from a mesh.

        Args:
            geom_in: Mesh to generate voxel grid from.

        Returns:
            Voxel grid generated from the mesh.
        """

        if self.config.normalize:
            geom_in = prepare_open3d_mesh(geom_in)
            min_bound = (-self.cubic_size / 2, -self.cubic_size / 2, -self.cubic_size / 2)
            max_bound = (self.cubic_size / 2, self.cubic_size / 2, self.cubic_size / 2)
        else:
            min_bound = geom_in.get_min_bound()
            max_bound = geom_in.get_max_bound()

        # This creates a voxel grid that starts at the min_bound and ends just past the max_bound
        # of the mesh such that the max_bound of the voxel grid is an integer multiple of the
        # voxel size away from the min_bound of the voxel grid.
        voxel_surface = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
            geom_in,
            voxel_size=(1 / self.config.gen_points_per_meter),
            min_bound=min_bound,
            max_bound=max_bound,
        )

        if self.config.grid_type == VoxelGridType.surface:
            return voxel_surface
        elif self.config.grid_type == VoxelGridType.dense:
            # Get camera locations for voxel carving, resolution controls the number of cameras
            mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(
                radius=(3**0.5) * self.cubic_size / 2, resolution=8
            )

            voxel_dense = voxel_carving(
                geom_in,
                mesh_sphere,
                self.cubic_size,
                self.config.gen_points_per_meter,
                w=256,
                h=256,
            )

            # TODO: Is the surface voxel grid needed here?
            return voxel_surface + voxel_dense
        else:
            raise ValueError(f"Invalid voxel grid type {self.config.grid_type}")

    def save(self, geometry: o3d.geometry.VoxelGrid, path: str) -> None:
        """Save the voxel grid to a file.

        Args:
            geometry: Voxel grid to save.
            path: Path to save the voxel grid to.
        """
        o3d.io.write_voxel_grid(path, geometry, compressed=True)

    def load(self, path: str) -> o3d.geometry.VoxelGrid:
        """Load the voxel grid from a file.

        Args:
            path: Path to load the voxel grid from.

        Returns:
            Voxel grid loaded from the file.
        """
        return o3d.io.read_voxel_grid(path)
