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
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
import trimesh
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from trimesh import Trimesh

from omnidimm.tokenizers.partfield.adapted_partfield.partfield.dataloader import quad_to_triangle_mesh
from omnidimm.tokenizers.partfield.adapted_partfield.partfield.model.PVCNN.encoder_pc import (
    sample_triplane_feat,
)


def partfield_mesh_preprocessing(mesh: Trimesh) -> Trimesh:
    ##### Preprocessing from partfield #####
    vertices = mesh.vertices
    faces = mesh.faces

    # TODO: this will shift the mesh location and scale a bit, needs to be accounted for in downstream processing
    bbmin = vertices.min(0)
    bbmax = vertices.max(0)
    center = (bbmin + bbmax) * 0.5
    scale = 2.0 * 0.9 / (bbmax - bbmin).max()
    vertices = (vertices - center) * scale
    mesh.vertices = vertices

    # Make sure it is a triangle mesh -- just convert the quad
    mesh.faces = quad_to_triangle_mesh(faces)

    return mesh


def sample_points(vertices, faces, n_point_per_face):
    # Generate random barycentric coordinates
    # borrowed from Kaolin https://github.com/NVIDIAGameWorks/kaolin/blob/master/kaolin/ops/mesh/trianglemesh.py#L43
    n_f = faces.shape[0]
    u = torch.sqrt(
        torch.rand(
            (n_f, n_point_per_face, 1),
            device=vertices.device,
            dtype=vertices.dtype,
        )
    )
    v = torch.rand(
        (n_f, n_point_per_face, 1),
        device=vertices.device,
        dtype=vertices.dtype,
    )
    w0 = 1 - u
    w1 = u * (1 - v)
    w2 = u * v

    face_v_0 = torch.index_select(vertices, 0, faces[:, 0].reshape(-1))
    face_v_1 = torch.index_select(vertices, 0, faces[:, 1].reshape(-1))
    face_v_2 = torch.index_select(vertices, 0, faces[:, 2].reshape(-1))
    points = (
        w0 * face_v_0.unsqueeze(dim=1)
        + w1 * face_v_1.unsqueeze(dim=1)
        + w2 * face_v_2.unsqueeze(dim=1)
    )
    return points


def sample_and_mean_memory_save_version(
    part_planes, tensor_vertices, n_point_per_face, n_sample_each=10000
):
    n_v = tensor_vertices.shape[1]
    n_sample = n_v // n_sample_each + 1
    all_sample = []
    for i_sample in range(n_sample):
        sampled_feature = sample_triplane_feat(
            part_planes,
            tensor_vertices[
                :,
                i_sample * n_sample_each : i_sample * n_sample_each + n_sample_each,
            ],
        )
        assert sampled_feature.shape[1] % n_point_per_face == 0
        sampled_feature = sampled_feature.reshape(
            1, -1, n_point_per_face, sampled_feature.shape[-1]
        )
        sampled_feature = torch.mean(sampled_feature, axis=-2)
        all_sample.append(sampled_feature)
    return torch.cat(all_sample, dim=1)


def get_pca_point_feature_colours(point_feat: np.ndarray, reduce="pca") -> np.ndarray:
    """
    Apply PCA to point features and return the reduced features.
    """
    data_scaled = point_feat / np.linalg.norm(point_feat, axis=-1, keepdims=True)

    if reduce == "pca":
        pca = PCA(n_components=3)
    elif reduce == "tsne":
        pca = TSNE(n_components=3)

    data_reduced = pca.fit_transform(data_scaled)
    data_reduced = (data_reduced - data_reduced.min()) / (data_reduced.max() - data_reduced.min())
    colors_255 = (data_reduced * 255).astype(np.uint8)

    return colors_255


def pointcloud_with_labels_to_ply(V, VL):
    """
    Export a labeled point cloud to a PLY file with vertex colors.

    Parameters:
    - V: (N, 3) numpy array of XYZ coordinates
    - VL: (N,) numpy array of integer labels
    - filename: Output PLY file nameW
    """
    assert V.shape[0] == VL.shape[0], "Number of vertices and labels must match"

    # Generate unique colors for each label
    unique_labels = np.unique(VL)
    colormap = plt.cm.get_cmap("gist_ncar", len(unique_labels))
    label_to_color = {label: colormap(i)[:3] for i, label in enumerate(unique_labels)}

    VL = np.squeeze(VL)
    # Map labels to RGB colors
    colors = np.array([label_to_color[label] for label in VL])

    # Open3D requires colors in float [0, 1]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(V)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def mesh_with_labels_to_ply(V, F, FL):
    """
    Export a mesh with per-face segmentation labels into a colored PLY file.

    Parameters:
    - V (np.ndarray): Vertices array of shape (N, 3)
    - F (np.ndarray): Faces array of shape (M, 3)
    - FL (np.ndarray): Face labels of shape (M,)
    - filename (str): Output filename
    """
    assert V.shape[1] == 3
    assert F.shape[1] == 3
    assert F.shape[0] == FL.shape[0]

    # Generate distinct colors for each unique label
    unique_labels = np.unique(FL)
    colormap = plt.cm.get_cmap("gist_ncar", len(unique_labels))
    label_to_color = {
        label: (np.array(colormap(i)[:3]) * 255).astype(np.uint8)
        for i, label in enumerate(unique_labels)
    }

    mesh = trimesh.Trimesh(vertices=V, faces=F)
    FL = np.squeeze(FL)
    for i, face in enumerate(F):
        label = FL[i]
        color = label_to_color[label]
        color_with_alpha = np.append(color, 255)  # Add alpha value
        mesh.visual.face_colors[i] = color_with_alpha

    return mesh


def prepare_mesh_no_bleed(mesh):
    mesh = mesh.copy()

    # Unmerge vertices to stop color interpolation
    mesh.unmerge_vertices()

    # Force flat shading by using face normals
    mesh.vertex_normals = mesh.face_normals

    return mesh


def prepare_scene_no_bleed(scene):
    new_geometry = {}

    for name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            # Skip non-mesh geometry
            new_geometry[name] = geom
            continue

        new_geometry[name] = prepare_mesh_no_bleed(geom)

    # Create new scene with processed meshes
    new_scene = trimesh.Scene(new_geometry)
    return new_scene
