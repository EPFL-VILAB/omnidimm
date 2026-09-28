# Copyright (c) 2023-2024, Zexin He
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import json
import os
import subprocess
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from omnidimm.data.dataset import ObjaverseDataset

from .cam_utils import build_camera_standard, camera_normalization_objaverse

__all__ = ["MVObjaverseDataset"]


def merge_dicts(dict1: Dict[str, Any], dict2: Dict[str, Any]) -> Dict[str, Any]:
    merged_dict = dict1.copy()
    for key, value in dict2.items():
        if key in merged_dict:
            if isinstance(merged_dict[key], list) and isinstance(value, list):
                # Concatenate the lists if both values are lists
                merged_dict[key] += value
            else:
                # If they aren't both lists, just overwrite the value from dict2
                merged_dict[key] = value
        else:
            # If the key is not in dict1, simply add the key-value pair from dict2
            merged_dict[key] = value
    return merged_dict


class MVObjaverseDataset(ObjaverseDataset):

    def __init__(
        self,
        working_dir: str,
        renders_path: os.PathLike,
        render_image_res_low: int,
        render_image_res_high: int,
        render_region_size: int,
        source_image_res: int,
        normalize_camera: bool,
        root: os.PathLike,
        subset_path: str,
        partition: str,
        subsets: List[str],
        normed_dist_to_center: float | str | None = None,
        num_all_views: int = 20,
        num_source_views: int = 4,
        num_target_views: int = 4,
        token_root: str | None = None,
        deterministic: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(
            root=root,
            subset_path=subset_path,
            partition=partition,
            subsets=subsets,
            *args,
            **kwargs,
        )

        self.renders_path = renders_path

        self.working_dir = working_dir
        self.num_all_views = num_all_views
        self.num_source_views = num_source_views
        self.num_target_views = num_target_views
        self.render_image_res_low = render_image_res_low
        self.render_image_res_high = render_image_res_high
        self.render_region_size = render_region_size
        self.source_image_res = source_image_res
        self.normalize_camera = normalize_camera
        self.normed_dist_to_center = normed_dist_to_center
        self.token_root = token_root
        self.deterministic = deterministic

        for subset in subsets:
            json_path = os.path.join(root, subset_path, subset, partition + ".json")
            self.uid_and_path = []
            with open(json_path, "r") as f:
                for line in f:
                    self.uid_and_path.append(json.loads(line))

    def _load_transforms(self, working_dir: str) -> Dict[str, Any]:
        train_transforms_path = os.path.join(working_dir, "transforms_train.json")
        with open(train_transforms_path, "r") as f:
            train_transforms = json.load(f)

        val_transforms_path = os.path.join(working_dir, "transforms_val.json")
        with open(val_transforms_path, "r") as f:
            val_transforms = json.load(f)

        transforms = merge_dicts(train_transforms, val_transforms)

        return transforms

    def _compute_intrinsics(self, camera_angle_x: float) -> torch.Tensor:
        f = self.source_image_res * 0.5 / np.tan(0.5 * camera_angle_x)
        c = self.source_image_res * 0.5
        intrinsics = torch.tensor([[f, f], [c, c], [self.source_image_res, self.source_image_res]])
        return intrinsics

    def _load_rgba_image(self, file_path: str, bg_color: float = 1.0) -> torch.Tensor:
        rgba = np.array(Image.open(file_path))
        rgba = torch.from_numpy(rgba).float() / 255.0
        rgba = rgba.permute(2, 0, 1).unsqueeze(0)
        rgb = rgba[:, :3, :, :] * rgba[:, 3:4, :, :] + bg_color * (1 - rgba[:, 3:, :, :])
        return rgb

    def __getitem__(self, idx):
        """
        Loaded contents:
            rgbs: [M, 3, H, W]
            poses: [M, 3, 4], [R|t]
            intrinsics: [3, 2], [[fx, fy], [cx, cy], [weight, height]]
        """
        uid = self.uid_and_path[idx]["id"]
        glb_path = self.uid_to_path[uid]
        working_dir = os.path.join(self.working_dir, uid)

        # file_path is /path/to/glb/file/subgroup/uid.glb
        *_, subgroup, file_name = self.uid_and_path[idx]["file_path"].split(os.path.sep)
        # tar_file_path is self.renders_path/subgroup/uid.tar.gz
        tar_file_path = os.path.join(
            self.renders_path,
            subgroup,
            uid + ".tar.gz",
        )

        os.makedirs(working_dir, exist_ok=True)
        subprocess.run(["tar", "--overwrite", "-xf", tar_file_path, "-C", working_dir], check=True)

        transforms = self._load_transforms(working_dir)
        camera_angle_x = transforms["camera_angle_x"]
        frames = transforms["frames"]
        # compute intrinsics
        intrinsics = self._compute_intrinsics(camera_angle_x)

        if not self.deterministic:
            sample_views = np.random.choice(
                range(self.num_all_views),
                self.num_source_views + self.num_target_views,
                replace=False,
            )
        else:
            sample_views = range(self.num_source_views + self.num_target_views)
        poses, images, bg_colors = [], [], []
        source_image = None
        for view_idx in sample_views:
            image_path = os.path.join(working_dir, "rgb", frames[view_idx]["file_path"] + ".png")
            image = self._load_rgba_image(image_path)
            pose = frames[view_idx]["transform_matrix"]
            bg_color = 1.0
            images.append(image)
            poses.append(pose)
            bg_colors.append(bg_color)

        poses = torch.tensor(poses)[:, :3]
        images = torch.cat(images, dim=0)

        if self.normalize_camera:
            poses = camera_normalization_objaverse(self.normed_dist_to_center, poses)

        # build source and target camera features
        camera = build_camera_standard(poses, intrinsics.repeat(poses.shape[0], 1, 1))

        source_image, render_image = (
            images[: self.num_source_views],
            images[self.num_source_views :],
        )
        source_camera, render_camera = (
            camera[: self.num_source_views],
            camera[self.num_source_views :],
        )

        # adjust source image resolution
        source_image = torch.nn.functional.interpolate(
            source_image,
            size=(self.source_image_res, self.source_image_res),
            mode="bicubic",
            align_corners=True,
        )
        source_image = torch.clamp(source_image, 0, 1)

        # adjust render image resolution and sample intended rendering region
        render_image_res = np.random.randint(
            self.render_image_res_low, self.render_image_res_high + 1
        )
        render_image = torch.nn.functional.interpolate(
            render_image,
            size=(render_image_res, render_image_res),
            mode="bicubic",
            align_corners=True,
        )
        render_image = torch.clamp(render_image, 0, 1)
        anchors = torch.randint(
            0, render_image_res - self.render_region_size + 1, size=(self.num_target_views, 2)
        )
        crop_indices = torch.arange(0, self.render_region_size, device=render_image.device)
        index_i = (anchors[:, 0].unsqueeze(1) + crop_indices).view(-1, self.render_region_size, 1)
        index_j = (anchors[:, 1].unsqueeze(1) + crop_indices).view(-1, 1, self.render_region_size)
        batch_indices = torch.arange(self.num_target_views, device=render_image.device).view(
            -1, 1, 1
        )
        cropped_render_image = render_image[batch_indices, :, index_i, index_j].permute(0, 3, 1, 2)
        return_dict = {
            "uid": uid,
            "path": str(glb_path),
            "source_camera": source_camera.float(),
            "render_camera": render_camera.float(),
            "source_image": source_image,
            "render_image": cropped_render_image,
            "render_anchors": anchors,
            "render_full_resolutions": torch.tensor(
                [[render_image_res]], dtype=torch.float32
            ).repeat(self.num_target_views, 1),
            "render_bg_colors": torch.tensor(
                bg_colors[self.num_source_views :], dtype=torch.float32
            ).unsqueeze(-1),
        }
        if self.token_root is not None:
            *_, group, file_name = tar_file_path.split(os.path.sep)
            tokens_path = os.path.join(self.token_root, group, file_name.replace(".tar.gz", ".npz"))
            return_dict["tokens_path"] = tokens_path

        return return_dict

    def __len__(self):
        return len(self.uid_and_path)
