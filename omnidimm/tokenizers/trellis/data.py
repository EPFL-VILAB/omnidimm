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
import json
import os
from functools import cached_property
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import utils3d
from loguru import logger
from PIL import Image

from omnidimm.data.dataset import ObjaverseDataset

Trellis_latent = Dict[str, torch.Tensor]


class TrellisDataset(ObjaverseDataset):
    def __init__(
        self,
        tokens_root: str = None,
        data_root: str = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if data_root is None:
            raise ValueError("TrellisDataset requires the configured data_root")
        self.data_root = Path(data_root)
        self.latent_relpath = Path("latents/dinov2_vitl14_reg_slat_enc_swin8_B_64l8_fp16")
        self.renders_relpath = Path("renders")

        path_prefixes = {Path(p).name.split(".")[0] for p in self.paths}

        latents = [
            f
            for f in os.listdir(self.data_root / self.latent_relpath)
            if f.split(".")[0] in path_prefixes
        ]

        self.filtered_hashes = [latent_path[:-4] for latent_path in latents]

        logger.info(
            f"{len(self.filtered_hashes):_} samples found for the {self.partition} partition"
        )

    def __len__(self):
        return len(self.filtered_hashes)

    def _rasterise_sparse_to_dense_fast(
        self, sparse_latent: np.lib.npyio.NpzFile, grid_size: int = 64
    ) -> torch.Tensor:
        """
        Rasterisation of a SparseTensor saved as Numpy Dict into a dense grid.
        For single aka unbatched samples; returns dense grid sample without batch dimension.

        Args:
            sparse_latent: the numpy dict (coords shape [N,3], feats [N,C]); C = 8 for trellis
            grid_size:  side length G of the cubic grid (default 64)

        Returns:
            dense:      torch.Tensor of shape [C, G, G, G]
        """
        feats = torch.from_numpy(sparse_latent["feats"])  # (N, C=8)
        coords = torch.from_numpy(sparse_latent["coords"]).int()  # (N, 3)
        device, dtype = feats.device, feats.dtype
        G = grid_size

        # ensure all coords lie in [0, G-1]
        assert (
            coords.min() >= 0 and coords.max() < G
        ), f"Coordinates must be in [0, {G-1}], but got min={coords.min().item()} max={coords.max().item()}"

        N, C = feats.shape

        # flatten 3D index to 1D: idx = x*G^2 + y*G + z
        linear_pos = coords[:, 0] * (G * G) + coords[:, 1] * G + coords[:, 2]  # shape [N]

        # allocate a flattened dense grid: [G^3, C]
        dense_flat = torch.zeros((G**3, C), device=device, dtype=dtype)

        # one-shot scatter: place each feat-vector into its voxel slot
        dense_flat[linear_pos] = feats

        # reshape & permute to [C, G, G, G]
        dense = dense_flat.view(G, G, G, C).permute(3, 0, 1, 2).contiguous()

        return dense

    # From trellis codebase: trellis/trellis/datasets/sparse_feat2render.py
    def _get_image(self, instance_dir):
        with open(os.path.join(instance_dir, "transforms.json")) as f:
            metadata = json.load(f)
        n_views = len(metadata["frames"])
        view = np.random.randint(n_views)
        metadata = metadata["frames"][view]
        fov = metadata["camera_angle_x"]
        intrinsics = utils3d.torch.intrinsics_from_fov_xy(torch.tensor(fov), torch.tensor(fov))
        c2w = torch.tensor(metadata["transform_matrix"])
        c2w[:3, 1:3] *= -1
        extrinsics = torch.inverse(c2w)

        img_size = 512
        image_path = os.path.join(instance_dir, metadata["file_path"])
        image = Image.open(image_path)
        alpha = image.getchannel(3)
        image = image.convert("RGB")
        image = image.resize((img_size, img_size), Image.Resampling.LANCZOS)
        alpha = alpha.resize((img_size, img_size), Image.Resampling.LANCZOS)
        image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
        alpha = torch.tensor(np.array(alpha)).float() / 255.0

        return {
            "image": image,
            "alpha": alpha,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
        }

    @cached_property
    def uid_to_idx_modified(self) -> Dict[str, int]:
        return {uid: idx for idx, uid in enumerate(self.filtered_hashes)}

    def __getitem__(self, idx: int) -> Trellis_latent:
        latent_path = (
            self.data_root / self.latent_relpath / Path(self.filtered_hashes[idx] + ".npz")
        )
        render_dir = self.data_root / self.renders_relpath / self.filtered_hashes[idx]

        try:
            sparse_latent_npz = np.load(latent_path)
            output = self._get_image(render_dir)
        except Exception as e:
            raise RuntimeError(f"Failed to load Trellis sample {latent_path}") from e

        latent = self._rasterise_sparse_to_dense_fast(sparse_latent_npz)
        obj_path = self.uid_to_path[os.path.basename(latent_path)[:-4]]

        output.update({
            "grid": latent,
            "path": str(obj_path),  # path should be to the object, not the point cloud
        })

        return output
