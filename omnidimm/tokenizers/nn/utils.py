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
from typing import List, Tuple

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from einops import rearrange
from torch import Tensor
from torch.nn import Module


# helper fn, taken from
# https://github.com/lucidrains/meshgpt-pytorch/blob/d3e048618a286e748a662539c2c0b69562637caa/meshgpt_pytorch/meshgpt_pytorch.py
def exists(v):
    return v is not None


def default(v, d):
    return v if exists(v) else d


def first(it):
    return it[0]


def identity(t, *args, **kwargs):
    return t


def divisible_by(num, den):
    return (num % den) == 0


def cycle(dl):
    while True:
        for data in dl:
            yield data


def maybe_del(d: dict, *keys):
    for key in keys:
        if key not in d:
            continue

        del d[key]


def is_odd(n):
    return not divisible_by(n, 2)


def is_empty(x):
    return len(x) == 0


def is_tensor_empty(t: Tensor):
    return t.numel() == 0


def set_module_requires_grad_(module: Module, requires_grad: bool):
    for param in module.parameters():
        param.requires_grad = requires_grad


def l1norm(t):
    return F.normalize(t, dim=-1, p=1)


def l2norm(t):
    return F.normalize(t, dim=-1, p=2)


def safe_cat(tensors, dim):
    tensors = [*filter(exists, tensors)]

    if len(tensors) == 0:
        return None
    elif len(tensors) == 1:
        return first(tensors)

    return torch.cat(tensors, dim=dim)


def pad_at_dim(t, padding, dim=-1, value=0.0):
    ndim = t.ndim
    right_dims = (ndim - dim - 1) if dim >= 0 else (-dim - 1)
    zeros = (0, 0) * right_dims
    return F.pad(t, (*zeros, *padding), value=value)


def pad_to_length(t, length, dim=-1, value=0, right=True):
    curr_length = t.shape[dim]
    remainder = length - curr_length

    if remainder <= 0:
        return t

    padding = (0, remainder) if right else (remainder, 0)
    return pad_at_dim(t, padding, dim=dim, value=value)


def masked_mean(tensor, mask, dim=-1, eps=1e-5):
    if not exists(mask):
        return tensor.mean(dim=dim)

    mask = rearrange(mask, "... -> ... 1")
    tensor = tensor.masked_fill(~mask, 0.0)

    total_el = mask.sum(dim=dim)
    num = tensor.sum(dim=dim)
    den = total_el.float().clamp(min=eps)
    mean = num / den
    mean = mean.masked_fill(total_el == 0, 0.0)
    return mean


def count_parameters(model: Module) -> None:
    """
    Count the number of parameters in
    """

    def format_number(num):
        if num >= 1e9:
            return f"{num / 1e9:.2f}B"
        elif num >= 1e6:
            return f"{num / 1e6:.2f}M"
        elif num >= 1e3:
            return f"{num / 1e3:.2f}K"
        else:
            return str(num)

    table = []
    total_params = 0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        param_count = parameter.numel()
        total_params += param_count

        table.append((name, param_count, parameter.shape))

    print("{:<40} {:<20} {:<20}".format("Layer (type)", "Number of Parameters", "Shape"))
    print("=" * 80)
    for row in table:
        print("{:<40} {:<20} {:<20}".format(row[0], format_number(row[1]), str(row[2])))

    print("=" * 80)
    print(f"Total Trainable Parameters: {format_number(total_params)}")


def discretize(
    t: np.ndarray, *, continuous_range: Tuple[float, float], num_discrete: int = 128
) -> np.ndarray:
    lo, hi = continuous_range
    assert hi > lo

    t = (t - lo) / (hi - lo)

    t = t * num_discrete - 0.5

    return np.clip(np.round(t), 0, num_discrete - 1).astype(int)


def undiscretize(
    t: np.ndarray, *, continuous_range: Tuple[float, float], num_discrete: int = 128
) -> np.ndarray:
    lo, hi = continuous_range
    assert hi > lo

    t = t.astype(float)

    t = (t + 0.5) / num_discrete

    return t * (hi - lo) + lo


def process_gt_mesh(input_dict: dict, num_discrete: int = 128) -> trimesh.Trimesh:
    """
    Process the ground truth mesh by converting the vertices and faces to tensors
    """

    vertices = input_dict["vertices"][0]
    faces = input_dict["faces"][0]

    vertices = vertices.detach().cpu().numpy()
    faces = faces.detach().cpu().numpy()

    discretized_vertices = undiscretize(
        discretize(vertices, continuous_range=(-1.0, 1.0), num_discrete=num_discrete),
        continuous_range=(-1.0, 1.0),
        num_discrete=num_discrete,
    )

    gt_mesh = trimesh.Trimesh(vertices=discretized_vertices, faces=faces)

    gt_mesh.remove_duplicate_faces()
    gt_mesh.remove_degenerate_faces()
    gt_mesh.remove_unreferenced_vertices()
    gt_mesh.fill_holes()

    return gt_mesh


def process_recon_mesh(faces):
    faces = faces[0].detach().cpu().numpy()
    vertices_np, faces_np = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    faces_np = faces_np.reshape(-1, 3)

    recon_mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np)

    recon_mesh.remove_duplicate_faces()
    recon_mesh.remove_degenerate_faces()
    recon_mesh.remove_unreferenced_vertices()
    recon_mesh.fill_holes()

    return recon_mesh


def render_and_concat_meshes(
    gt_mesh: trimesh.Trimesh,
    recon_mesh: trimesh.Trimesh,
    width: int = 512,
    height: int = 512,
    azimuths: List[int] = [0, 45, 90, 135, 180, 225, 270, 315],
    elevation: int = 15,
    radius: float = 1.6,
):
    """
    Renders two meshes (gt_mesh, recon_mesh) from multiple azimuth angles and
    concatenates their images vertically.

    Parameters:
        gt_mesh (trimesh.Trimesh): Ground truth mesh.
        recon_mesh (trimesh.Trimesh): Reconstructed mesh.
        width (int): Width of the rendered image.
        height (int): Height of the rendered image.
        azimuths (list): List of azimuth angles to render the mesh from.
        elevation (int): Elevation angle for the camera.
        radius (float): Radius for the camera's distance from the center.

    Returns:
        PIL.Image: Concatenated image with the rendered gt_mesh and recon_mesh vertically aligned.
    """

    def render_mesh(mesh: trimesh.Trimesh):
        """Render the given mesh from multiple azimuth angles and return the list of PIL images."""
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
        mesh = o3d_mesh
        mesh.compute_vertex_normals()
        renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
        renderer.scene.add_geometry("mesh", mesh, o3d.visualization.rendering.MaterialRecord())

        np_images = []
        for azimuth in azimuths:
            # Compute camera position
            theta = np.radians(azimuth)
            phi = np.radians(90 - elevation)
            x = radius * np.sin(phi) * np.cos(theta)
            y = radius * np.sin(phi) * np.sin(theta)
            z = radius * np.cos(phi)

            # Set camera
            center = [0, 0, 0]
            eye = [x, y, z]
            up = [0, 0, 1]
            renderer.scene.camera.look_at(center, eye, up)

            # Render the scene and convert to numpy array
            image = renderer.render_to_image()
            np_image = np.asarray(image)
            np_images.append(np_image)

        concatenated_images = np.concatenate(np_images, axis=1)

        return concatenated_images

    # Render both meshes
    gt_images = render_mesh(gt_mesh)
    recon_images = render_mesh(recon_mesh)

    return np.concatenate([gt_images, recon_images], axis=0)
