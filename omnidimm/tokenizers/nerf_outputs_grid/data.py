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
import subprocess
import tarfile
from typing import Literal, Optional

import numpy as np
import torch
from accelerate import Accelerator
from hydra.utils import instantiate
from monai.transforms.croppad.array import RandSpatialCrop
from omegaconf import DictConfig
from safetensors.torch import load, load_model
from torch.utils.data import Dataset
from tqdm import tqdm

from omnidimm.tokenizers.lrm.datasets import MVObjaverseDataset
from omnidimm.tokenizers.lrm.models.modeling_mvlrm import ModelMVLRM


class NerfOutputsDataset(Dataset):
    def __init__(
        self,
        cache: str,
        data_type: Literal["rgb", "sigma", "both"],
        gen_points_per_meter: int,
        points_per_meter: int,
        lrm: ModelMVLRM,
        lrm_ckpt: str,
        renderer: DictConfig,
        mv_dataset: MVObjaverseDataset,
        load_lrm: bool = True,
        patchify: Optional[dict] = None,
        **kwargs,
    ):

        self.cache = cache
        self.mv_dataset = mv_dataset  # Partition is handled internally by the dataset
        self.path_to_folder_uid = self.mv_dataset.path_to_folder_uid
        self.folder_uid_to_path = self.mv_dataset.folder_uid_to_path
        self.split_folder_uid = self.mv_dataset.split_folder_uid
        self.uid_to_path = self.mv_dataset.uid_to_path
        self.path_to_uid = self.mv_dataset.path_to_uid
        self.paths = self.mv_dataset.paths
        self.path_to_idx = self.mv_dataset.path_to_idx
        self.idx_to_path = self.mv_dataset.idx_to_path
        self.all_folders = self.mv_dataset.all_folders
        self.uid_to_idx = self.mv_dataset.uid_to_idx
        self.idx_to_uid = self.mv_dataset.idx_to_uid
        self.folder_set = self.mv_dataset.folder_set

        self.data_type = data_type
        self.gen_points_per_meter = gen_points_per_meter
        self.points_per_meter = points_per_meter

        if patchify is not None:
            self.patchify = patchify
            self.cropper = RandSpatialCrop(roi_size=patchify["patch_size"])
        else:
            self.patchify = None
            self.cropper = None

        self.lrm_ckpt = lrm_ckpt
        self.renderer = renderer
        self.load_renderer_ckpt()

        if load_lrm:
            self.accelerator = Accelerator()  # Needs to be called before instantiating MVLRM
            self.lrm = instantiate(lrm, _target_=ModelMVLRM)
            if self.lrm_ckpt and os.path.isfile(self.lrm_ckpt):
                load_model(self.lrm, self.lrm_ckpt, strict=True)
                self.loaded_lrm = True
            else:
                self.loaded_lrm = False
            (
                self.lrm,
                self.renderer,
                self.mv_dataset,
            ) = self.accelerator.prepare(
                self.lrm,
                self.renderer,
                self.mv_dataset,
            )

            if isinstance(self.lrm, torch.nn.parallel.distributed.DistributedDataParallel):
                self.lrm = self.lrm.module

            self.lrm = self.lrm.eval()

        self.renderer = self.renderer.eval()

        self.aabbox_size = (
            self.renderer.rendering_kwargs["sampler_bbox_max"]
            - self.renderer.rendering_kwargs["sampler_bbox_min"]
        )
        self.n_points = int(self.aabbox_size * self.gen_points_per_meter)

        self.folders_and_ids = [
            self.mv_dataset.path_to_folder_uid[path] for path in self.mv_dataset.paths
        ]

        self.nerf_outputs_paths = []
        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")
            self.nerf_outputs_paths.append(
                os.path.join(
                    cache,
                    f"nerf_outputs_{self.gen_points_per_meter}_ppm",
                    f"{folder}",
                    f"{uid}.npz",
                )
            )

        self.triplane_paths = []
        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")
            self.triplane_paths.append(
                os.path.join(
                    cache,
                    "triplanes",
                    f"{folder}",
                    f"{uid}.npz",
                )
            )

    def __len__(self):
        return len(self.nerf_outputs_paths)

    def __getitem__(self, index):
        path = self.nerf_outputs_paths[index]
        uid = path.split("/")[-1].split(".")[0]

        if not self.exists(path):
            if not self.exists(self.triplane_paths[index]):
                self.make_triplanes([index])
            self.make_outputs_grid([index])
        nerf_outputs = self.load_outputs(path)

        rgb = torch.tensor(nerf_outputs["rgb"])
        sigma = torch.tensor(nerf_outputs["sigma"])

        # Need to convert sigmas into alpha values
        # This formula comes from the ray marcher code in the LRM
        depth_delta = 1 / (self.renderer.rendering_kwargs["depth_resolution"] - 1)
        alpha = 1 - torch.exp(-sigma * depth_delta)

        if self.data_type == "rgb":
            grid = rgb
        elif self.data_type == "sigma":
            grid = alpha
        elif self.data_type == "both":
            grid = torch.concatenate([rgb, alpha], dim=0)
        else:
            raise ValueError(f"Invalid data_type: {self.data_type}")

        # Resize if gen doesnt match what we want
        if self.gen_points_per_meter != self.points_per_meter:
            grid = torch.nn.functional.interpolate(
                grid.unsqueeze(0),  # Add batch dimension
                size=2 * self.points_per_meter,
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)

        # Transforms #

        # We have to assume that the receptive field of the model is by default the whole grid
        # This leaves us with a few different ways of considering transforms.
        # One is that we could crop the grid to the max processable size *randomly*.
        #   When inferring then we could just do some strided sampling to get the full grid.
        #   This could either involve averaging over all prediction using a small stride or
        #     using a large stride and just taking the prediction from that.
        # Another is that we could explicitly do this large stride cropping in the transforms.
        #   This could make the model more explicitly robust to the cropping method.
        # Another is that we could crop to the min size needed for a single token to be the output.
        #   This would make inference easier but might make training harder as each token would
        #     be much more spatially limited in the information it can contain.

        # For now we'll try the random cropping method, and the large stride decoding method.

        if self.cropper is not None:
            grid = self.cropper(grid)

        ret_val = {
            "grid": grid,
            "dtype": self.data_type,
            "uid": uid,
            "rgb": rgb,
            "alpha": alpha,
            "path": str(self.mv_dataset.uid_to_path[uid]),  # need original mesh path
        }

        if self.patchify is not None:
            ret_val["patch_size"] = torch.tensor(self.patchify["patch_size"])

        return ret_val

    def make_triplanes(self, indices: list[int]):
        assert self.loaded_lrm, "LRM model is not loaded"
        path_list = [self.triplane_paths[i] for i in indices]
        image_batch = []
        camera_batch = []
        for i in indices:
            inp = self.mv_dataset[i]
            image_batch.append(inp["source_image"])
            camera_batch.append(inp["source_camera"])

        images = torch.stack(image_batch).to(self.accelerator.device)
        cameras = torch.stack(camera_batch).to(self.accelerator.device)

        assert (
            images.shape[0] == cameras.shape[0]
        ), "Batch size mismatch for image and source_camera"

        with torch.no_grad():
            triplane = self.lrm.forward_planes(image=images, camera=cameras)
        for i in range(len(indices)):
            self.save_triplane(path_list[i], triplane[i])

    def make_outputs_grid(self, indices: list[int]):
        path_list = [self.nerf_outputs_paths[i] for i in indices]

        t_path = [self.triplane_paths[i] for i in indices]
        for i in indices:
            missing_triplanes = []
            if not self.exists(self.triplane_paths[i]):
                missing_triplanes.append(i)
            if missing_triplanes:
                self.make_triplanes(missing_triplanes)
        planes = [torch.from_numpy(self.load_triplane(p)) for p in t_path]
        plane_t = torch.stack(planes).to(self.accelerator.device)  # has shape: (N, 3, 80, 64, 64)

        with torch.no_grad():
            features = self.renderer.forward_grid(plane_t, self.n_points)

        for i in range(len(path_list)):
            rgb = features["rgb"][i].cpu().permute(3, 0, 1, 2).numpy()
            sigma = features["sigma"][i].cpu().permute(3, 0, 1, 2).numpy()

            self.save_outputs(path_list[i], rgb, sigma)

    def load_renderer_ckpt(self):

        with open(self.lrm_ckpt, "rb") as f:
            data_bytes = f.read()

        state_dict = load(data_bytes)

        # filter out params other than synthesizer
        state_dict = {
            key[len("synthesizer.") :]: value
            for key, value in state_dict.items()
            if key.startswith("synthesizer.")
        }

        self.renderer.load_state_dict(state_dict)

        # freeze renderer
        for params in self.renderer.parameters():
            params.requires_grad = False

    def save_triplane(self, path: str, triplane: torch.Tensor):

        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))

        np.savez(path, tokens=triplane.cpu().detach().numpy())

    def load_triplane(self, path: str):
        dirname = os.path.dirname(path)
        tar_path = dirname + ".tar"

        # If currently being processed it'll be in the folder
        if os.path.exists(path):
            return np.load(path)["tokens"]
        # Otherwise it'll be in a tar file
        else:
            with tarfile.open(tar_path, "r") as tf:
                tarred_file_name = path.split("/")[-2] + "/" + path.split("/")[-1]
                data_file = tf.extractfile(tarred_file_name)

                assert data_file is not None, f"File {tarred_file_name} not found in {tar_path}"

                triplane = np.load(data_file)["tokens"]

            return triplane

    def save_outputs(self, path: str, rgb, sigma):
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))

        np.savez(path, rgb=rgb, sigma=sigma)

    def load_outputs(self, path: str):
        dirname = os.path.dirname(path)
        tar_path = dirname + ".tar"

        # If currently being processed it'll be in the folder
        if os.path.exists(path):
            data = np.load(path)
            return {k: v for k, v in data.items()}
        # Otherwise it'll be in a tar file
        else:
            with tarfile.open(tar_path, "r") as tf:
                tarred_file_name = path.split("/")[-2] + "/" + path.split("/")[-1]
                data_file = tf.extractfile(tarred_file_name)

                assert data_file is not None, f"File {tarred_file_name} not found in {tar_path}"

                data = np.load(data_file)

                outputs = {k: v for k, v in data.items()}

            return outputs

    def exists(self, path: str) -> bool:
        """Check if data exists."""

        dirname = os.path.dirname(path)
        tar_path = dirname + ".tar"

        if os.path.exists(path):
            return True
        elif os.path.exists(tar_path):
            with tarfile.open(tar_path, "r") as tf:
                tarred_file_name = path.split("/")[-2] + "/" + path.split("/")[-1]
                if tarred_file_name in tf.getnames():
                    return True

        return False
