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
import shutil
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import trimesh
from accelerate import Accelerator
from huggingface_hub import hf_hub_download
from hydra.utils import instantiate
from loguru import logger
from plyfile import PlyData, PlyElement
from sklearn.cluster import AgglomerativeClustering, KMeans
from tqdm import tqdm
from trimesh import Trimesh

from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.data.geometry import load_mesh, prepare_open3d_mesh
from omnidimm.tokenizers.partfield.adapted_partfield.partfield.model.model_utils import VanillaMLP
from omnidimm.tokenizers.partfield.adapted_partfield.partfield.model.PVCNN.encoder_pc import (
    TriPlanePC2Encoder,
    sample_triplane_feat,
)
from omnidimm.tokenizers.partfield.adapted_partfield.partfield.model.triplane import (
    TriplaneTransformer,
)
from omnidimm.tokenizers.partfield.adapted_partfield.run_part_clustering import (
    construct_face_adjacency_matrix_ccmst,
    construct_face_adjacency_matrix_facemst,
    construct_face_adjacency_matrix_naive,
    hierarchical_clustering_labels,
)
from omnidimm.tokenizers.partfield.utils import (
    get_pca_point_feature_colours,
    mesh_with_labels_to_ply,
    partfield_mesh_preprocessing,
    pointcloud_with_labels_to_ply,
    sample_and_mean_memory_save_version,
    sample_points,
)


class PartfieldOutputType(Enum):
    point_cloud = "point_cloud"
    mesh = "mesh"


class ObjaversePartFieldDataset(ObjaverseDataset):
    def __init__(
        self,
        cache: str,
        load_partfield_model: bool = True,
        partfield_checkpoint: Optional[str] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.cache = cache
        self.load_partfield_model = load_partfield_model
        self.partfield_checkpoint = partfield_checkpoint

        self.partfield_cfg = self.get_config()

        # Number of points was hardcoded to 100k in the original code
        self.pc_num_pts = 100000

        if self.load_partfield_model:
            self.accelerator = Accelerator()
            self.init_partfield_models()

        self.folders_and_ids = [self.path_to_folder_uid[path] for path in self.paths]

        self.partfield_paths = []
        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")

            self.partfield_paths.append(
                os.path.join(
                    cache,
                    f"partfield",
                    f"{folder}",
                    f"{uid}.npz",
                )
            )

    def get_states_from_checkpoint(self, checkpoint: dict, model_key) -> dict:
        states = {}
        for key, value in checkpoint.items():
            if key.startswith(model_key):
                new_key = key[len(model_key) + 1 :]
                states[new_key] = value
        return states

    def get_config(self):
        cfg_file = str(Path(__file__).parent / "adapted_partfield" / "configs" / "demo.yaml")
        from omnidimm.tokenizers.partfield.adapted_partfield.partfield.config.defaults import (
            _C as base_cfg,
        )

        cfg = base_cfg.clone()
        cfg.merge_from_file(cfg_file)

        return cfg

    def init_partfield_models(self):

        self.triplane_transformer = TriplaneTransformer(
            input_dim=self.partfield_cfg.triplane_channels_low * 2,
            transformer_dim=1024,
            transformer_layers=6,
            transformer_heads=8,
            triplane_low_res=32,
            triplane_high_res=128,
            triplane_dim=self.partfield_cfg.triplane_channels_high,
        )
        self.sdf_decoder = VanillaMLP(
            input_dim=64,
            output_dim=1,
            out_activation="tanh",
            n_neurons=64,
            n_hidden_layers=6,
        )
        self.pvcnn = TriPlanePC2Encoder(
            self.partfield_cfg.pvcnn,
            device="cpu",
            shape_min=-1,
            shape_length=2,
            use_2d_feat=False,
        )

        # load checkpoint
        if self.partfield_checkpoint is None:
            repo_id = "mikaelaangel/partfield-ckpt"
            filename = "model_objaverse.ckpt"
            local_dir = os.path.join(self.cache, "partfield_ckpt")
            os.makedirs(local_dir, exist_ok=True)
            # only download if not already present -> avoids cache lock issues with multiple users
            if not os.path.isfile(os.path.join(local_dir, filename)):
                output_path = hf_hub_download(
                    repo_id=repo_id, filename=filename, local_dir=local_dir
                )
            else:
                output_path = os.path.join(local_dir, filename)
            checkpoint = torch.load(output_path, map_location="cpu")
        else:
            checkpoint = torch.load(self.partfield_checkpoint, map_location="cpu")

        # load model states. The OmniDiMM-tokenizers HF checkpoint saves the
        # state dict under `"model"` (accelerator-style save), the original
        # Lightning checkpoint uses `"state_dict"`. Accept either.
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint  # flat dict — last-resort.
        triplane_transformer_state, sdf_decoder_state, pvcnn_state = (
            self.get_states_from_checkpoint(state_dict, model_key)
            for model_key in ["triplane_transformer", "sdf_decoder", "pvcnn"]
        )

        self.triplane_transformer.load_state_dict(triplane_transformer_state)
        self.sdf_decoder.load_state_dict(sdf_decoder_state)
        self.pvcnn.load_state_dict(pvcnn_state)

        # Set up models for usage with Accelerator
        self.triplane_transformer, self.sdf_decoder, self.pvcnn = self.accelerator.prepare(
            self.triplane_transformer, self.sdf_decoder, self.pvcnn
        )

        self.triplane_transformer.eval()
        self.sdf_decoder.eval()
        self.pvcnn.eval()

        self.accel_device = self.accelerator.device

    def __getitem__(self, idx: int):
        partfield_path = self.partfield_paths[idx]
        uid = partfield_path.split("/")[-1].split(".")[0]
        mesh_path = self.uid_to_path[uid]

        if not os.path.isfile(partfield_path):
            assert self.load_partfield_model, "Partfield model must be loaded to generate data"
            mesh = self.load_mesh(mesh_path)
            points_tensor = self.sample_points_for_planes(mesh, self.pc_num_pts)
            planes = self.gen_partfield_planes(points_tensor, partfield_path)
        else:
            planes = np.load(partfield_path)

        sdf_planes, partfield_planes = planes["sdf_planes"], planes["partfield_planes"]

        # Convert to torch tensor
        partfield_planes = torch.tensor(partfield_planes, dtype=torch.float32)

        output = {
            "images": partfield_planes,
            "path": str(mesh_path),
        }

        return output

    @staticmethod
    def load_mesh(mesh_path: str) -> Trimesh:
        mesh_o3d = load_mesh(str(mesh_path))
        try:
            mesh_o3d = prepare_open3d_mesh(mesh_o3d)
        except AssertionError as e:
            raise AssertionError(f"Mesh {mesh_path} raised error {e}")

        # convert Open3D mesh to Trimesh
        vertices_in = np.asarray(mesh_o3d.vertices)
        faces_in = np.asarray(mesh_o3d.triangles)

        # Check if the mesh has vertex colors and preserve them
        vertex_colors = None
        if mesh_o3d.has_vertex_colors():
            vertex_colors = np.asarray(mesh_o3d.vertex_colors)
            # Convert from [0,1] to [0,255] if needed (Open3D typically uses [0,1])
            if vertex_colors.max() <= 1.0:
                vertex_colors = (vertex_colors * 255).astype(np.uint8)

        mesh = Trimesh(
            vertices=vertices_in, faces=faces_in, vertex_colors=vertex_colors, process=False
        )

        mesh = partfield_mesh_preprocessing(mesh)

        return mesh

    @staticmethod
    def sample_points_for_planes(mesh: Trimesh, pc_num_pts: int = 100000) -> torch.Tensor:
        """
        Sample points uniformly on the surface of the mesh.
        """
        pc, _ = trimesh.sample.sample_surface(mesh, pc_num_pts)
        points_tensor = torch.tensor(pc, dtype=torch.float32)

        return points_tensor

    def gen_partfield_planes(
        self, points_tensor: torch.Tensor, partfield_path: str
    ) -> dict[str, np.ndarray]:
        with torch.no_grad():
            points = points_tensor.to(self.accel_device).unsqueeze(0)  # Batch size of 1 is expected
            pc_feat = self.pvcnn(points, points)

            planes = pc_feat
            planes = self.triplane_transformer(planes)
            sdf_planes, part_planes = torch.split(planes, [64, planes.shape[2] - 64], dim=2)

        # Save the planes to a numpy array
        planes_np = {
            "sdf_planes": sdf_planes.squeeze(0).cpu().numpy(),
            "partfield_planes": part_planes.squeeze(0).cpu().numpy(),
        }

        os.makedirs(os.path.dirname(partfield_path), exist_ok=True)
        np.savez(partfield_path, **planes_np)

        return planes_np

    @staticmethod
    def get_pca_plane_image(plane: np.ndarray) -> np.ndarray:
        """
        Convert a single plane to a PCA image.
        """
        C, H, W = plane.shape
        pca_flat = get_pca_point_feature_colours(plane.reshape(C, -1).T)
        pca_image = pca_flat.reshape(H, W, 3)  # Reshape to image format
        return pca_image

    @staticmethod
    def mesh_part_features(
        part_planes: torch.Tensor,
        mesh: Trimesh,
        vertex_feature: bool = False,
        n_sample_each: int = 10000,
        n_point_per_face: int = 10,
    ):
        """Can only accept a single mesh, not a batch. As such assumes part_planes is already unbatched."""
        vertices = torch.tensor(mesh.vertices).to(part_planes.device)
        faces = torch.tensor(mesh.faces).to(part_planes.device)

        part_planes = part_planes.unsqueeze(0)  # Add batch dimension, check if needed

        if vertex_feature:
            tensor_vertices = vertices.reshape(1, -1, 3).to(torch.float32)
            point_feat = sample_and_mean_memory_save_version(
                part_planes, tensor_vertices, 1, n_sample_each=n_sample_each
            )
        else:
            tensor_vertices = sample_points(vertices, faces, n_point_per_face)
            tensor_vertices = tensor_vertices.reshape(1, -1, 3).to(torch.float32)
            point_feat = sample_and_mean_memory_save_version(
                part_planes,
                tensor_vertices,
                n_point_per_face,
                n_sample_each=n_sample_each,
            )  # N, M, C

        point_feat = point_feat.reshape(-1, 448).cpu().numpy()

        colors_255 = get_pca_point_feature_colours(point_feat)

        V = vertices.cpu().numpy()
        F = faces.cpu().numpy()
        if vertex_feature:
            colored_mesh = trimesh.Trimesh(
                vertices=V, faces=F, vertex_colors=colors_255, process=False
            )
        else:
            colored_mesh = trimesh.Trimesh(
                vertices=V, faces=F, face_colors=colors_255, process=False
            )

        return colored_mesh, point_feat

    # NOTE: this can take a long time :/
    def get_mesh_part_features_for_idx(self, idx: int):
        partfield_path = self.partfield_paths[idx]
        uid = partfield_path.split("/")[-1].split(".")[0]
        mesh_path = self.uid_to_path[uid]

        mesh = self.load_mesh(mesh_path)
        part_planes = self.__getitem__(idx)["images"]

        colored_mesh, point_feat = self.mesh_part_features(
            part_planes,
            mesh,
            self.partfield_cfg.vertex_feature,
            self.partfield_cfg.n_sample_each,
            self.partfield_cfg.n_point_per_face,
        )

        return colored_mesh, point_feat

    # To save this cloud, you can use `PlyData([el], text=True).write(filename)`
    @staticmethod
    def get_point_cloud_part_features(part_planes: torch.Tensor, point_cloud: torch.Tensor):
        part_planes = part_planes.unsqueeze(0)

        tensor_vertices = point_cloud.reshape(1, -1, 3).to(part_planes.dtype)
        point_feat = sample_triplane_feat(part_planes, tensor_vertices)  # N, M, C
        point_feat = point_feat.cpu().detach().numpy().reshape(-1, 448)

        colors_255 = get_pca_point_feature_colours(point_feat)

        points = point_cloud.squeeze().detach().cpu().numpy()

        if colors_255 is None:
            colors_255 = np.full_like(points, 255)  # Default to white color (255,255,255)
        else:
            assert colors_255.shape == points.shape, "Colors must have the same shape as points"

        # Convert to structured array for PLY format
        vertex_data = np.array(
            [(*point, *color) for point, color in zip(points, colors_255)],
            dtype=[
                ("x", "f4"),
                ("y", "f4"),
                ("z", "f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ],
        )

        # Create PLY element
        el = PlyElement.describe(vertex_data, "vertex")

        return el, point_feat

    def get_point_cloud_part_features_for_idx(self, idx: int):
        partfield_path = self.partfield_paths[idx]
        uid = partfield_path.split("/")[-1].split(".")[0]
        mesh_path = self.uid_to_path[uid]

        mesh = self.load_mesh(mesh_path)
        points = self.sample_points_for_planes(mesh, self.pc_num_pts)
        part_planes = self.__getitem__(idx)["images"]

        points_ply, point_feat = self.get_point_cloud_part_features(part_planes, points)

        return points_ply, point_feat

    @staticmethod
    def cluster_features_kmeans(
        point_feat: np.ndarray,
        gt: Optional[Union[Trimesh, np.ndarray]] = None,
        n_clusters: int = 10,
    ):
        point_feat = point_feat / np.linalg.norm(point_feat, axis=-1, keepdims=True)

        clustering = KMeans(n_clusters=n_clusters, random_state=0).fit(point_feat)
        labels = clustering.labels_

        pred_labels = np.zeros((len(labels), 1))
        for i, label in enumerate(np.unique(labels)):
            pred_labels[labels == label] = i  # Assign RGB values to each label

        if gt is None:
            return pred_labels, None

        if isinstance(gt, Trimesh):
            # Note that here we assume the part features were properly extracted from the mesh
            # or a point cloud sampled from the mesh and hence are aligned with the mesh
            V = gt.vertices
            F = gt.faces
            part_mesh = mesh_with_labels_to_ply(V, F, pred_labels)
            return pred_labels, part_mesh
        elif isinstance(gt, np.ndarray):
            seg_pcl = pointcloud_with_labels_to_ply(gt, pred_labels)
            return pred_labels, seg_pcl
        else:
            raise ValueError("Ground truth must be a Trimesh or numpy array point cloud.")

    @staticmethod
    def cluster_features_agglomerative(
        point_feat: np.ndarray,
        gt: Trimesh,
        n_clusters: int = 5,
        option: int = 1,
        with_knn: bool = True,
        max_num_clusters: int = 20,
    ) -> tuple[np.ndarray, Trimesh]:
        assert isinstance(gt, Trimesh), "Ground truth must be a Trimesh object"
        mesh = gt

        point_feat = point_feat / np.linalg.norm(point_feat, axis=-1, keepdims=True)

        if option == 0:
            adj_matrix = construct_face_adjacency_matrix_naive(mesh.faces)
        elif option == 1:
            adj_matrix = construct_face_adjacency_matrix_facemst(
                mesh.faces, mesh.vertices, with_knn=with_knn
            )
        else:
            adj_matrix = construct_face_adjacency_matrix_ccmst(
                mesh.faces, mesh.vertices, with_knn=with_knn
            )

        clustering = AgglomerativeClustering(
            connectivity=adj_matrix,
            n_clusters=1,
        ).fit(point_feat)
        hierarchical_labels = hierarchical_clustering_labels(
            clustering.children_, point_feat.shape[0], max_cluster=max_num_clusters
        )

        FL = hierarchical_labels[max_num_clusters - n_clusters]
        FL = np.array(FL)

        relabel = np.zeros((len(FL), 1))
        for i, label in enumerate(np.unique(FL)):
            relabel[FL == label] = i  # Assign RGB values to each label

        V = mesh.vertices
        F = mesh.faces

        part_mesh = mesh_with_labels_to_ply(V, F, FL)

        return relabel, part_mesh
