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
Dataset for the voxel tokenizer.
"""

import os
from typing import Dict

import numpy as np
import open3d as o3d
import torch
from hydra.utils import instantiate
from torch.utils.data import Dataset
from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.data.geometry import load_mesh
from omnidimm.data.labelling.volumes import VoxelGridConfig, VoxelGridHandler, VoxelGridType

VoxelGrid = Dict[str, torch.Tensor]


class ObjaverseVoxelGridDataset(ObjaverseDataset):
    def __init__(
        self,
        gen_points_per_meter: int,
        points_per_meter: int,
        grid_type: VoxelGridType,
        cache: str,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.cache = cache

        config = VoxelGridConfig(
            grid_type=grid_type,
            gen_points_per_meter=gen_points_per_meter,
            points_per_meter=points_per_meter,
        )
        self.voxel_handler = VoxelGridHandler(config)

        self.folders_and_ids = [self.path_to_folder_uid[path] for path in self.paths]

        self.voxel_paths = []
        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")
            self.voxel_paths.append(
                os.path.join(
                    cache,
                    f"voxels_{grid_type}_{gen_points_per_meter}_ppm",
                    f"{folder}",
                    f"{uid}.ply",
                )
            )

    def __getitem__(self, idx: int) -> VoxelGrid:
        voxel_path = self.voxel_paths[idx]
        uid = voxel_path.split("/")[-1].split(".")[0]
        mesh_path = self.uid_to_path[uid]
        if not os.path.isfile(voxel_path):
            voxel_grid = self.create_voxel_grid(mesh_path=mesh_path, output_path=voxel_path)
        else:
            voxel_grid = self.voxel_handler.load(voxel_path)

        voxels = voxel_grid.get_voxels()  # returns list of voxels
        indices = np.stack(list(vx.grid_index for vx in voxels))  # (N, 3) list of voxel indices

        # Resize if necessary
        # This should make it so that the closest big index to a small voxel is turned on
        if (
            self.voxel_handler.config.gen_points_per_meter
            != self.voxel_handler.config.points_per_meter
        ):
            scaling_factor = (
                self.voxel_handler.config.points_per_meter
                / self.voxel_handler.config.gen_points_per_meter
            )
            indices = np.round(indices * scaling_factor).astype(int)

        indices[indices < 0] = 0
        indices[indices >= self.voxel_handler.config.points_per_meter * 2] = (
            self.voxel_handler.config.points_per_meter * 2 - 1
        )

        torch_grid = torch.zeros([self.voxel_handler.config.points_per_meter * 2] * 3)
        # Should be equivalent to (indices[:, 0], indices[:, 1], indices[:, 2])
        torch_grid[tuple(indices.T)] = 1  # Make torch voxel grid array

        torch_grid = torch_grid.unsqueeze(0)  # Add channel dimension

        output = {
            "voxels": torch_grid,
            "path": str(mesh_path),  # path should be to the object, not the voxel grid
        }

        return output

    def create_voxel_grid(
        self,
        mesh_path: str,
        output_path: str,
    ) -> o3d.geometry.VoxelGrid:
        mesh = load_mesh(str(mesh_path))

        try:
            voxel_grid = self.voxel_handler.generate(mesh)
        except ValueError as e:
            raise ValueError(f"Error {e} raised for {mesh_path}")

        dirname = os.path.dirname(output_path)
        os.makedirs(dirname, exist_ok=True)

        self.voxel_handler.save(voxel_grid, output_path)

        return voxel_grid
