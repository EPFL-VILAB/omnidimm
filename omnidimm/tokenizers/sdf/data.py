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
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from hydra.utils import instantiate
from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.data.geometry import load_mesh
from omnidimm.data.labelling.volumes import SDFConfig, SDFHandler

Sdf = Dict[str, torch.Tensor]


class ObjaverseSDFDataset(ObjaverseDataset):
    def __init__(
        self,
        sdf_config: SDFConfig,
        cache: str,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.sdf_config = sdf_config
        self.sdf_handler = SDFHandler(sdf_config)

        sign_str = "signed" if sdf_config.signed else "unsigned"

        self.folders_and_ids = [self.path_to_folder_uid[path] for path in self.paths]

        self.sdf_paths = []
        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")

            self.sdf_paths.append(
                os.path.join(
                    cache,
                    f"sdf_{sdf_config.gen_points_per_meter}_ppm_{sign_str}",
                    f"{folder}",
                    f"{uid}.npz",
                )
            )

    def __getitem__(self, idx: int) -> Sdf:
        sdf_path = self.sdf_paths[idx]
        uid = sdf_path.split("/")[-1].split(".")[0]
        mesh_path = self.uid_to_path[uid]

        try:
            if os.path.isfile(sdf_path):
                sdf = self.sdf_handler.load(sdf_path)
            else:
                sdf = self.create_sdf(mesh_path=mesh_path, output_path=sdf_path)
        except zipfile.BadZipFile:
            os.remove(sdf_path)
            print(f"Bad zip file {sdf_path}, recreating")
            sdf = self.create_sdf(mesh_path=mesh_path, output_path=sdf_path)

        sdf_tensor = torch.tensor(sdf, dtype=torch.float32)
        sdf_tensor.unsqueeze_(0)  # Add channel dimension

        # Resize to the proper resolution
        if self.sdf_config.gen_points_per_meter != self.sdf_config.points_per_meter:
            sdf_tensor = torch.nn.functional.interpolate(
                sdf_tensor.unsqueeze(0),  # Add batch and channel dimensions
                size=2 * self.sdf_config.points_per_meter,
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)

        # Truncate if needed
        if self.sdf_config.truncate:
            sdf_tensor = torch.clamp(
                sdf_tensor,
                -self.sdf_config.truncation_distance,
                self.sdf_config.truncation_distance,
            )

        output = {
            "data": sdf_tensor,
            "path": str(mesh_path),  # path should be to the object, not the sdf
        }

        return output

    def create_sdf(
        self,
        mesh_path: str | Path,
        output_path: str,
    ) -> np.ndarray:
        mesh = load_mesh(str(mesh_path))

        try:
            sdf = self.sdf_handler.generate(mesh)
        except ValueError as e:
            raise ValueError(f"Error {e} raised for {mesh_path}")

        dirname = os.path.dirname(output_path)
        os.makedirs(dirname, exist_ok=True)

        self.sdf_handler.save(sdf, output_path)

        return sdf
