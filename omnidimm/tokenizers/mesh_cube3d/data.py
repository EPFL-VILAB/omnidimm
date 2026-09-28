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
import os
from pathlib import Path
from typing import Dict

import numpy as np
import open3d as o3d
import torch
import trimesh
from hydra.utils import instantiate
from tqdm import tqdm
from trimesh.transformations import rotation_matrix

from omnidimm.data.geometry import load_mesh, prepare_open3d_mesh
from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.utils.distributed import pprint

Cube3d_pointcloud = Dict[str, torch.Tensor]

### CODE FROM CUBE_3D REPOSITORY (https://github.com/Roblox/cube)
MESH_SCALE = 0.96


def _bad_glbs_log() -> str:
    """Append-only log of meshes that fail cleanup. Path is configurable via the
    ``OMNIDIMM_BAD_GLBS_LOG`` env var; defaults to ``${SCRATCH}/bad_glbs.txt`` so it
    lands in the user's writable scratch space rather than a hardcoded one.
    """
    override = os.environ.get("OMNIDIMM_BAD_GLBS_LOG")
    if override:
        return override
    scratch = os.environ.get("SCRATCH") or os.path.expanduser("~")
    return os.path.join(scratch, "bad_glbs.txt")


def trimesh_from_o3dmesh(o3d_mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    verts = np.asarray(o3d_mesh.vertices)
    faces = np.asarray(o3d_mesh.triangles)
    normals = np.asarray(o3d_mesh.vertex_normals)
    if o3d_mesh.has_vertex_colors():
        colors = np.asarray(o3d_mesh.vertex_colors)
    else:
        colors = None

    tri_mesh = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        vertex_normals=normals,
        vertex_colors=colors,
        process=False,  # disable trimesh’s built‐in cleaning/merging if you want full control
    )

    return tri_mesh


def normalize_trimesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Uniformly scale & center so the mesh's bounding-box half-diagonal = 1
    and its centroid is at the origin—i.e. fits in a unit sphere.
    """
    # 1) compute half-diagonal of bbox
    bb_min, bb_max = mesh.bounds  # (2,3) array
    half_diag = np.linalg.norm(bb_max - bb_min) / 2.0
    if half_diag == 0:
        raise ValueError("Degenerate bounding box")

    # 2) scale vertices
    mesh.vertices *= 1.0 / half_diag

    # 3) re‐compute center and translate to origin
    bb_min, bb_max = mesh.bounds
    center = (bb_min + bb_max) * 0.5
    mesh.vertices -= center

    return mesh


def load_scaled_mesh(file_path: str) -> trimesh.Trimesh:
    """
    Load a mesh and scale it to a unit cube, and clean the mesh.
    Parameters:
        file_obj: str | IO
        file_type: str
    Returns:
        mesh: trimesh.Trimesh
    """
    o3d_mesh = load_mesh(file_path)
    mesh = trimesh_from_o3dmesh(o3d_mesh)

    mesh.remove_infinite_values()

    if np.sum(mesh.nondegenerate_faces()) > 0:
        mesh.update_faces(mesh.nondegenerate_faces())
    else:
        with open(_bad_glbs_log(), mode="a") as f:
            f.write(file_path + "\n")

    if np.sum(mesh.unique_faces()) > 0:
        mesh.update_faces(mesh.unique_faces())
    else:
        with open(_bad_glbs_log(), mode="a") as f:
            f.write(file_path + "\n")

    mesh.remove_unreferenced_vertices()

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Mesh has no vertices or faces after cleaning: {file_path}")

    """Rotate and normalize a mesh to be used in open3d rendering pipeline.
    This ensures that blender and open3d rendering is aligned."""

    rot_x = rotation_matrix(
        angle=np.pi / 2,  # 90 degrees
        direction=[1, 0, 0],  # rotate about X axis
        point=[0, 0, 0],  # about origin
    )
    mesh.apply_transform(rot_x)

    mesh = normalize_trimesh(mesh)
    return mesh


def load_and_process_mesh(file_path: str, n_samples: int = 8192):
    """
    Loads a 3D mesh from the specified file path, samples points from its surface,
    and processes the sampled points into a point cloud with normals.
    Args:
        file_path (str): The file path to the 3D mesh file.
        n_samples (int, optional): The number of points to sample from the mesh surface. Defaults to 8192.
    Returns:
        torch.Tensor: A tensor of shape (1, n_samples, 6) containing the processed point cloud.
                        Each point consists of its 3D position (x, y, z) and its normal vector (nx, ny, nz).
    """

    mesh = load_scaled_mesh(file_path)
    positions, face_indices = trimesh.sample.sample_surface(mesh, n_samples)
    normals = mesh.face_normals[face_indices]
    point_cloud = np.concatenate([positions, normals], axis=1)  # Shape: (num_samples, 6)
    point_cloud = torch.from_numpy(point_cloud.reshape(1, -1, 6)).float()
    return torch.squeeze(point_cloud)


class ObjaverseMeshCube3DDataset(ObjaverseDataset):
    def __init__(
        self,
        tokens_root: str = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        path_to_tokens = Path(
            os.path.join(tokens_root, self.dataset_name, self.partition, "mesh_cube3d")
        )
        self.filtered_paths = []
        if tokens_root is not None:
            for path in self.paths:
                tokens_path = path_to_tokens / self.path_to_folder_uid[Path(path)]
                tokens_path = tokens_path.with_suffix(".npz")
                if not os.path.isfile(tokens_path):
                    self.filtered_paths.append(path)

        pprint(f"{len(self.filtered_paths):_} samples remaining for the {self.partition} partition")

    def __len__(self):
        return len(self.filtered_paths)

    def __getitem__(self, idx: int) -> Cube3d_pointcloud:
        mesh_path = self.filtered_paths[idx]

        try:
            point_cloud = load_and_process_mesh(str(mesh_path))
        except Exception as e:
            warnings.warn(f"Skipping {mesh_path}: {e}")
            assert False, f"{mesh_path} failed to load correctly!"
        output = {
            "data": point_cloud,
            "path": str(mesh_path),  # path should be to the object, not the point cloud
        }

        return output
