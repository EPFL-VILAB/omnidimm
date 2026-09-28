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
"""
Dataset for the point cloud tokenizer.

Some parts of the code (pc_norm and normalize methods) are taken from
https://github.com/Julie-tang00/Point-BERT/blob/master/datasets/ShapeNet55Dataset.py
"""

import gc
import os
import time
import warnings
from typing import Dict, Optional

import numpy as np
import open3d as o3d
import psutil
import torch
import torchvision.transforms.functional as F
from hydra.utils import instantiate
from loguru import logger
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.data.geometry import load_mesh, prepare_open3d_mesh
from omnidimm.data.labelling.point_cloud import PointCloudConfig, PointCloudHandler, PointCloudType


class ObjaversePointCloudDataset(ObjaverseDataset):
    def __init__(
        self,
        n_points: int,
        init_factor: int,
        input_points: int,
        cache: str,
        provide_color: bool,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        cfg = PointCloudConfig(
            cloud_type=PointCloudType.surface,
            n_points=n_points,
            init_factor=init_factor,
        )
        self.pcl_handler = PointCloudHandler(cfg)

        self.input_points = input_points
        self.provide_color = provide_color

        self.pcl_paths = []
        for path in self.paths:
            folder_uid = self.path_to_folder_uid[path]
            self.pcl_paths.append(
                os.path.join(
                    cache,
                    self.dataset_name,
                    f"pcls_{n_points}",
                    str(folder_uid) + ".npz",
                )
            )

    def pc_norm(self, point_cloud: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        centroid = point_cloud["points"].mean(dim=0, keepdim=True)
        point_cloud["points"] = point_cloud["points"] - centroid
        m = torch.max(torch.sqrt(torch.sum(point_cloud["points"] ** 2, dim=1)))
        point_cloud["points"] = point_cloud["points"] / m
        return point_cloud

    def random_sample(self, point_cloud: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Random permutation of the indices of the point cloud
        indices = torch.randperm(len(point_cloud["points"]))[: self.input_points]
        # Take the indices of the selected points for each attribute
        point_cloud["points"] = point_cloud["points"][indices]
        if "colors" in point_cloud:
            point_cloud["colors"] = point_cloud["colors"][indices]
        return point_cloud

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pcl_path = self.pcl_paths[idx]
        if not os.path.isfile(pcl_path):
            np_point_cloud = self.create_colored_point_cloud(
                mesh_path=self.paths[idx], output_path=pcl_path
            )
        else:
            np_point_cloud = np.load(pcl_path)

        point_cloud = {
            "points": torch.from_numpy(np.asarray(np_point_cloud["points"])).float(),
            "path": str(pcl_path),
        }
        if "colors" in np_point_cloud:
            point_cloud["colors"] = torch.from_numpy(np.asarray(np_point_cloud["colors"])).float()

        point_cloud = self.random_sample(point_cloud)
        point_cloud = self.pc_norm(point_cloud)

        return point_cloud

    def create_colored_point_cloud(
        self,
        mesh_path: os.PathLike,
        output_path: os.PathLike,
        use_uniform_sampling: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Create colored point cloud from a mesh using the data utilities of this package.

        Args:
            mesh_path: Path to the original .glb mesh file.
            output_path: Path where the point cloud will be saved as a torch file.
            use_uniform_sampling: Whether to use Poisson disk sampling
                (compute intense but with good coverage) or uniform sampling (simple and fast).

        Returns:
            Point cloud with point and color attributes.
        """
        mesh = load_mesh(str(mesh_path))
        mesh = prepare_open3d_mesh(mesh)

        try:
            pcl = self.pcl_handler.generate(
                mesh,
                launch_process=False,
                use_uniform_sampling=use_uniform_sampling,
                file_path=str(mesh_path),
            )
        except ValueError as e:
            raise ValueError(f"Error {e} raised for {mesh_path}")
        except RuntimeError as e:
            raise RuntimeError(f"Error {e} raised for {mesh_path}")

        dirname = os.path.dirname(output_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        assert pcl.has_colors(), f"Point cloud from {mesh_path} has no colors"
        np_point_cloud = {"points": np.asarray(pcl.points), "colors": np.asarray(pcl.colors)}

        np.savez(output_path, **np_point_cloud)

        return np_point_cloud

    def augment(self, sample, **kwargs):
        sample = self.augment_positions(sample, **kwargs)
        if self.provide_color:
            sample = self.augment_color(sample, **kwargs)
        return sample

    @staticmethod
    def augment_positions(sample, seq=None, angles_in_degrees=None, **kwargs):
        if angles_in_degrees is not None:
            seq = seq if seq is not None else "xyz"
            rotation_matrix = R.from_euler(
                seq=seq, angles=angles_in_degrees, degrees=True
            ).as_matrix()
            sample["points"] = torch.matmul(
                sample["points"], torch.tensor(rotation_matrix).float().T
            )
        return sample

    @staticmethod
    def augment_color(
        sample,
        fn_idx=None,
        brightness_factor=None,
        contrast_factor=None,
        saturation_factor=None,
        hue_factor=None,
        **kwargs,
    ):
        if fn_idx is not None:
            for fn_id in fn_idx:
                if fn_id == 0 and brightness_factor is not None:
                    sample["color"] = F.adjust_brightness(sample["color"], brightness_factor)
                elif fn_id == 1 and contrast_factor is not None:
                    sample["color"] = F.adjust_contrast(sample["color"], contrast_factor)
                elif fn_id == 2 and saturation_factor is not None:
                    sample["color"] = F.adjust_saturation(sample["color"], saturation_factor)
                elif fn_id == 3 and hue_factor is not None:
                    sample["color"] = F.adjust_hue(sample["color"], hue_factor)
        return sample
