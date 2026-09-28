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
"""Functions to generate a point cloud from a mesh."""

import os
from enum import Enum
from multiprocessing import Process
from typing import List, Optional, Union

import numpy as np
import open3d as o3d
import trimesh
from loguru import logger
from pydantic import BaseModel
from scipy.interpolate import interpn

from omnidimm.data.geometry import get_extrinsic, prepare_open3d_mesh
from omnidimm.data.labelling.modality_base import ModalityBase


class PointCloudType(str, Enum):
    """Type of voxel grid to generate"""

    surface = "surface"
    cam_view = "dense"


class PointCloudConfig(BaseModel):
    """Configuration for generating a point cloud from a mesh.

    Args:
        cloud_type: Type of point cloud to generate.
        keep_color: Whether to keep the color of the mesh in the point cloud.
        n_points: Number of points to make output point cloud.
        init_factor: Factor to multiply the number of points by for Poisson disk sampling.
        sampling_timeout: Time in seconds to wait for Poisson disk sampling to complete.
    """

    cloud_type: PointCloudType
    keep_color: bool = True
    n_points: int = 10000
    init_factor: int = 1
    sampling_timeout: int = 90


def get_point_cloud_from_view(
    mesh: o3d.geometry.TriangleMesh,
    camera_pose: np.ndarray,
    width: int = 512,
    height: int = 512,
    keep_color: bool = True,
    **kwargs,
) -> o3d.geometry.PointCloud:
    """Get a point cloud from a mesh from a given camera location.
    The camera is assumed to be looking at the origin.

    Args:
        mesh: Mesh to sample points from.
        camera_pose: Camera pose in the form of an xyz point. Has shape (3,).
        width: Width of the assumed camera image in pixels.
        height: Height of the assumed camera image in pixels.

    Returns:
        Point cloud sampled from the mesh.
    """
    mesh.compute_vertex_normals()

    # setup visualizer to render depthmaps
    vis = o3d.visualization.Visualizer()  # type: ignore
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(mesh)
    # By default meshes are single-sided in the open3d viz. This turns on showing the back face.
    vis.get_render_option().mesh_show_back_face = True
    ctr = vis.get_view_control()
    param = ctr.convert_to_pinhole_camera_parameters()

    # Get the camera pose in a usable format
    trans = get_extrinsic(camera_pose)
    param.extrinsic = trans
    ctr.convert_from_pinhole_camera_parameters(param, True)

    # capture depth image and make a point cloud
    vis.poll_events()
    vis.update_renderer()
    depth = vis.capture_depth_float_buffer(False)
    if keep_color:
        # https://github.com/isl-org/Open3D/issues/544 for rgb image formatting issue
        rgb = (np.array(vis.capture_screen_float_buffer(True)) * 255).astype(np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=1000.0,
            convert_rgb_to_intensity=False,
        )
        pcl = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, param.intrinsic, param.extrinsic)
    else:
        pcl = o3d.geometry.PointCloud.create_from_depth_image(
            o3d.geometry.Image(depth), param.intrinsic, param.extrinsic, depth_scale=1
        )

    return pcl


def paint_uniform_color(
    pcd: o3d.geometry.PointCloud,
    default_color,
) -> None:
    logger.warning("Colors are not available. Coloring with default color")
    pcd.paint_uniform_color(default_color)


def set_point_colors(
    geom_in: o3d.geometry.TriangleMesh,
    pcd: o3d.geometry.PointCloud,
    default_color: np.ndarray = np.array([[0.8], [0.8], [0.8]]),
    large_mesh_mode: bool = False,
    **kwargs,
):
    """Compute colors of a point cloud from the original mesh and the point coordinates.

    Args:
        geom_in: Input mesh geometry.
        pcd: Point cloud where the colors will be added.
        default_color: RGB values to use for point clouds without color.
            Defaults to [0.8, 0.8, 0.8], which is the value used by Blender to represent
            uncolored geometries.
    """
    if not geom_in.has_vertex_colors() and not geom_in.has_triangle_material_ids():
        paint_uniform_color(pcd, default_color=default_color)
        return

    geom_in_pymeshlab = None
    if geom_in.has_triangle_material_ids() and not (
        geom_in.has_triangle_uvs() and geom_in.has_textures()
    ):
        if "file_path" in kwargs:
            import pymeshlab

            # Load the mesh in pymeshlab to account for different processing during load
            geom_in_pymeshlab = pymeshlab.MeshSet()  # type: ignore
            geom_in_pymeshlab.load_new_mesh(
                file_name=kwargs["file_path"], load_in_a_single_layer=True
            )

            # Convert the mesh to open3d format to use prepare_open3d_mesh method
            geom_in_pymeshlab_to_o3d = prepare_open3d_mesh(
                o3d.geometry.TriangleMesh(
                    vertices=o3d.utility.Vector3dVector(
                        geom_in_pymeshlab.current_mesh().vertex_matrix()
                    ),
                    triangles=o3d.utility.Vector3iVector(
                        geom_in_pymeshlab.current_mesh().face_matrix()
                    ),
                )
            )

            vertices = np.asarray(geom_in_pymeshlab_to_o3d.vertices)
            faces = np.asarray(geom_in_pymeshlab_to_o3d.triangles)
        else:
            paint_uniform_color(pcd, default_color=default_color)
            return
    else:
        vertices = np.asarray(geom_in.vertices)
        faces = np.asarray(geom_in.triangles)

    points = np.asarray(pcd.points)

    if large_mesh_mode:
        # Use open3d's raycasting to get the closest point on the mesh
        # This is faster and more memory efficient than using trimesh's closest_point method
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(geom_in))

        query_points = o3d.core.Tensor.from_numpy(points.astype(np.float32))
        ret_dict = scene.compute_closest_points(query_points)
        triangle_id = ret_dict["primitive_ids"].numpy()
    else:
        # Use trimesh to get point cloud colors
        geom_in_trimesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        # Compute index of the triangle where the sampled point falls
        _, distance, triangle_id = trimesh.proximity.closest_point(
            mesh=geom_in_trimesh, points=points
        )

        if not np.allclose(distance, 0):
            logger.warning(
                f"Sampled points do not fall on the surface (max distance: {distance.max()})"
            )

    # Compute barycentric coordinate using the vertices of the triangle where point falls
    barycentric = trimesh.triangles.points_to_barycentric(
        triangles=vertices[faces[triangle_id]], points=points
    )
    if np.any(np.isnan(barycentric)):
        logger.warning("NaN values found in barycentric coordinates. Replacing with [1, 0, 0]")
        nan_rows = np.isnan(barycentric).any(axis=1)
        barycentric[nan_rows] = 0
        barycentric[nan_rows, 0] = 1

    if not (np.all(barycentric >= 0) and np.allclose(barycentric.sum(axis=-1), 1)):
        logger.warning(
            f"Barycentric coordinates are invalid: Minimum is {barycentric.min()} and sum "
            f"has values {np.unique(barycentric.sum(axis=-1))}"
        )
        barycentric = barycentric.clip(0, 1)
        barycentric /= barycentric.sum(axis=1)[:, None]

    if geom_in.has_triangle_material_ids():
        if geom_in.has_triangle_uvs() and geom_in.has_textures():
            # triangle_uvs has shape (3 * num_triangles, 2) and expresses
            # [[u coord vertex 1 face 1, v coord vertex 1 face 1],
            #  [u coord vertex 2 face 1, v coord vertex 2 face 1],
            #  [u coord vertex 3 face 1, v coord vertex 3 face 1],
            #  [u coord vertex 1 face 2, v coord vertex 1 face 2], ...]
            triangle_uv_id = np.array([[3 * idx + i for i in range(3)] for idx in triangle_id])
            uvs = (
                barycentric[..., np.newaxis] * np.asarray(geom_in.triangle_uvs)[triangle_uv_id]
            ).sum(axis=1)
            if np.any(uvs < 0) or np.any(uvs > 1):
                logger.warning("UV coordinates out of bounds found in the mesh. Clipping to [0, 1]")
                uvs = uvs.clip(0, 1)

            materials = np.asarray(geom_in.triangle_material_ids)[triangle_id]

            textures = [
                (
                    texture
                    if not texture.is_empty()
                    else (np.ones((1, 1, 3)) * default_color * 255).astype(np.uint8)
                )
                for texture in geom_in.textures
            ]

            try:
                textures = np.asarray(textures)
                colors = fast_color_interpolation(textures=textures, materials=materials, uvs=uvs)
            except ValueError:
                colors = slow_color_interpolation(textures=textures, materials=materials, uvs=uvs)

        else:
            assert geom_in_pymeshlab is not None, "geom_in_pymeshlab must be set"
            if geom_in_pymeshlab.current_mesh().has_vertex_color():
                colors = (
                    barycentric[..., np.newaxis]
                    * geom_in_pymeshlab.current_mesh().vertex_color_matrix()[:, :3][
                        faces[triangle_id]
                    ]
                ).sum(axis=1)
            else:
                paint_uniform_color(pcd, default_color=default_color)
                return

    elif geom_in.has_vertex_colors():
        # Use barycentric interpolation on the vertex colors
        colors = (
            barycentric[..., np.newaxis] * np.asarray(geom_in.vertex_colors)[faces[triangle_id]]
        ).sum(axis=1)
    else:
        raise ValueError("This case is not considered")

    if not (np.all(colors >= 0) and np.all(colors <= 1)):
        logger.warning(
            f"Clipping invalid colors. Maximum {colors.max()} and minimum {colors.min()}"
        )
        colors = colors.clip(0, 1)

    assert colors.shape[-1] == 3, f"Colors do not have 3 channels, they have shape {colors.shape}"
    pcd.colors = o3d.utility.Vector3dVector(colors)


def texture_images_as_rgb(textures: np.ndarray, single_texture=False) -> np.ndarray:
    channel_dim = 2 if single_texture else 3
    first_dim = 0 if single_texture else 1

    if len(textures.shape) == channel_dim:
        # Colors only have one channel. Do grayscale -> RGB
        textures = np.repeat(textures[..., None], 3, axis=-1)
    elif textures.shape[channel_dim] == 2:
        # Treat as LA and ignore alpha channel
        textures = np.repeat(textures[..., 0][..., None], 3, axis=-1)
    elif textures.shape[channel_dim] == 3:
        # Treat as RGB image and do nothing
        pass
    elif textures.shape[channel_dim] == 4:
        # Treat as RGB and ignore alpha channel
        textures = textures[..., :3]
    else:
        raise ValueError(f"Case not considered for texture with shape {textures.shape}")

    # Deal with images with a width or height of one pixel
    # Not doing so would give an error when interpolating
    if textures.shape[first_dim] == 1:
        textures = np.repeat(textures, 2, axis=first_dim)
    if textures.shape[first_dim + 1] == 1:
        textures = np.repeat(textures, 2, axis=first_dim + 1)

    return textures


def fast_color_interpolation(
    textures: np.ndarray,
    materials: np.ndarray,
    uvs: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Fast color interpolation. This function should be used to perform color interpolation
    when possible but requires that every material has a texture image of the same shape.
    If that's not the case, consider using slow_color_interpolation.

    Args:
        textures: NumPy array containing all the textures stacked. The shape of this array can be
            (num_materials, height, width, channels) for RGB/RGBA images and
            (num_materials, height, width) for grayscale images. Color values are integers in
            [0, 255].
        materials: NumPy array with shape (num_points,) and integers indicating which material
            should be used.
        uvs: NumPy array with shape (num_points, 2) and floats in [0, 1].

    Returns:
        Colors in a NumPy array with shape (num_points, 3)
    """
    # Ensure UV coordinates are within valid bounds
    if np.any(uvs < 0) or np.any(uvs > 1):
        logger.warning("UV coordinates out of bounds found in the mesh. Clipping to [0, 1]")
        uvs = np.clip(uvs, 0, 1)

    # Indices of the grid: [0, 1, ..., N] for material indices and equally spaced points in
    # the [0, 1] interval determined by width and height.
    texture_points = (
        np.arange(textures.shape[0]),
        np.linspace(0, 1, textures.shape[1]),
        np.linspace(0, 1, textures.shape[2]),
    )

    textures = texture_images_as_rgb(textures=textures)

    try:
        # Note that first dimension is not really interpolation as we always use integers
        # However, doing so avoids running a slow for loop for each uv and texture pair
        # Open3D point clouds require float64 array in the range [0, 1], so normalize
        colors = interpn(texture_points, textures, np.c_[materials, uvs], bounds_error=False) / 255
    except ValueError as e:
        logger.warning(f"Interpolation failed: {e}. Using wrapped UV coordinates.")
        # Wrap UV coordinates to [0, 1]
        uvs_wrapped = uvs % 1
        # Clip UV coordinates to [epsilon, 1 - epsilon] range as exact boundary values can cause issues
        uvs_wrapped = np.clip(uvs_wrapped, epsilon, 1 - epsilon)
        colors = (
            interpn(
                texture_points,
                textures,
                np.c_[materials, uvs_wrapped],
                bounds_error=False,
            )
            / 255
        )

    return colors


def slow_color_interpolation(
    textures: Union[List, np.ndarray], materials: np.ndarray, uvs: np.ndarray
) -> np.ndarray:
    """Slow color interpolation. This function should be used to perform color interpolation
    only when textures cannot be stacked. Consider using fast_color_interpolation otherwise.

    Args:
        textures: List of all the textures. Color values are integers in [0, 255].
        materials: NumPy array with shape (num_points,) and integers indicating which material
            should be used.
        uvs: NumPy array with shape (num_points, 2) and floats in [0, 1].

    Returns:
        Colors in a NumPy array with shape (num_points, 3)
    """
    # Ensure UV coordinates are within valid bounds
    if np.any(uvs < 0) or np.any(uvs > 1):
        logger.warning("UV coordinates out of bounds found in the mesh. Clipping to [0, 1]")
        uvs = np.clip(uvs, 0, 1)

    rgb_textures = [
        texture_images_as_rgb(np.asarray(texture), single_texture=True) for texture in textures
    ]

    texture_points = [
        (
            np.linspace(0, 1, texture.shape[0]),
            np.linspace(0, 1, texture.shape[1]),
        )
        for texture in rgb_textures
    ]

    colors = []
    for material, uv in zip(materials, uvs, strict=True):
        colors.append(
            safe_interpolation(
                points=texture_points[material],
                values=rgb_textures[material],
                xi=uv,
            )
        )
    colors = np.array(colors).squeeze() / 255
    return colors


def safe_interpolation(points, values, xi, epsilon=1e-8):
    try:
        colors = interpn(points, values, xi, bounds_error=False)
    except ValueError as e:
        logger.warning(f"{e}. Coloring with wrapped UV texture")
        # The % 1 wraps the xi values to [0, 1]
        xi_wrapped = xi % 1
        xi_wrapped = np.clip(xi_wrapped, epsilon, 1 - epsilon)
        colors = interpn(points, values, xi_wrapped, bounds_error=False)
    return colors


def poisson_sample_mesh(
    mesh: o3d.geometry.TriangleMesh,
    n_points: int,
    init_factor: int,
    write_path: Optional[str] = None,
) -> o3d.geometry.PointCloud:
    """Sample a mesh using Poisson disk sampling."""
    pcd = mesh.sample_points_poisson_disk(number_of_points=n_points, init_factor=init_factor)
    if write_path is not None:
        o3d.io.write_point_cloud(write_path, pcd)
    return pcd


class PointCloudHandler(ModalityBase):
    """Handler for dealing with point clouds from meshes."""

    def __init__(self, config: PointCloudConfig) -> None:
        self.config = config

    def generate(
        self,
        geom_in: o3d.geometry.TriangleMesh,
        view: np.ndarray | None = None,
        launch_process: bool = True,
        use_uniform_sampling: bool = False,
        **kwargs,
    ) -> o3d.geometry.PointCloud:
        """Generate a point cloud from a mesh.

        Args:
            geom_in: Mesh to sample points from.
            view: Camera view to generate point cloud from. Only used if `cloud_type` is `cam_view`.
            Defaults to None.

        Returns:
            Point cloud sampled from the mesh.
        """

        if self.config.cloud_type == PointCloudType.cam_view:
            assert view is not None, "View must be provided for camera view point cloud"
            pcd = get_point_cloud_from_view(geom_in, view, keep_color=self.config.keep_color)
        elif self.config.cloud_type == PointCloudType.surface:
            write_path = "/tmp/sampled_pcd.ply"

            if launch_process:
                p = Process(
                    target=poisson_sample_mesh,
                    name="Sample",
                    args=(geom_in, self.config.n_points, self.config.init_factor, write_path),
                )
                p.start()
                p.join(self.config.sampling_timeout)

                if p.is_alive():
                    print("Poisson disk sampling is taking too long. Terminating process.")
                    p.terminate()
                    p.join()

                    pcd = geom_in.sample_points_uniformly(number_of_points=self.config.n_points)
                    print("Using uniform sampling instead succeeded.")
                else:
                    pcd = o3d.io.read_point_cloud(write_path)
                    os.remove(write_path)
                    p.join()
            else:
                if use_uniform_sampling:
                    pcd = geom_in.sample_points_uniformly(number_of_points=self.config.n_points)
                else:
                    pcd = poisson_sample_mesh(
                        geom_in, self.config.n_points, self.config.init_factor
                    )

            if self.config.keep_color:
                set_point_colors(geom_in=geom_in, pcd=pcd, **kwargs)
        else:
            raise ValueError(f"Invalid point cloud type: {self.config.cloud_type}")

        return pcd

    def save(self, geometry: o3d.geometry.PointCloud, path: str) -> None:
        """Save the point cloud to a file.

        Args:
            geometry: Point cloud to save.
            path: Path to save the point cloud to.
        """
        o3d.io.write_point_cloud(path, geometry)

    def load(self, path: str) -> o3d.geometry.PointCloud:
        """Load the point cloud from a file.

        Args:
            path: Path to load the point cloud from.

        Returns:
            Point cloud loaded from the file.
        """
        return o3d.io.read_point_cloud(path)
