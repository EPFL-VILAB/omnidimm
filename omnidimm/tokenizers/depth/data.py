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
Dataset providing depth and Plucker rays to the depth tokenizer.

Data processing in __getitem__ adapted from
https://github.com/jasonyzhang/RayDiffusion/blob/main/ray_diffusion/dataset/co3d_v2.py

Conversion to rays adapted from
https://github.com/jasonyzhang/RayDiffusion/blob/main/train.py
Note that we do not normalize the cameras as we are not interested in recovering relative poses,
just grounding the images to the 3D world.

To compute the NDC grid and use them with the camera, we adapt the code from
https://github.com/jasonyzhang/RayDiffusion/blob/main/ray_diffusion/utils/rays.py
We avoid using Pytorch3D and change to Nerfstudio camera convention to reuse the camera_transform.
"""

import os
import tarfile
from typing import Tuple

import matplotlib
import matplotlib.colors as colors
import numpy as np
import torch
from loguru import logger
from PIL import Image
from tqdm import tqdm

from omnidimm.data.utils import tensor_to_images
from omnidimm.tokenizers.image.data import ObjaverseImageDataset

# Needed to read OpenEXR files
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2  # noqa: E402


class ObjaverseDepthDataset(ObjaverseImageDataset):
    MAX_OPENXR = (
        65504  # Maximum value in OpenEXR assigned to transparent background (inifinit depth)
    )

    def __init__(self, depth_minimum=1, depth_maximum=3, cmap="viridis", *args, **kwargs):
        """Initialize objaverse depth image dataset.

        Args:
            depth_minimum: Minimum expected depth value. Defaults to 1, which is the distance
                from the camera to the center of the object (2)
                minus the maximum radius of the object (1).
            depth_maximum: Maximum expected depth value. Defaults to 3, which is the distance
                from the camera to the center of the object (2)
                plus the maximum diameter of the object (2).
        """
        self.cmap = matplotlib.colormaps[cmap]
        self.depth_minimum = depth_minimum
        self.depth_maximum = depth_maximum
        super().__init__(modality="depth", normalize=False, *args, **kwargs)

    @staticmethod
    def obtain_depth(tar, path_in_tar):
        compressed_render = tar.extractfile(path_in_tar)
        # Load depth according to src/slmm/data/labelling/blender_render_one_object.py
        # cv2.imdecode yields a 3-channel image, but all channels are the same and we
        # take the first one
        return cv2.imdecode(
            np.asarray(bytearray(compressed_render.read())),
            cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH,
        )[:, :, 0]

    def normalize_depth(self, depth: np.ndarray, path_to_tar: str, path_in_tar: str) -> Image.Image:
        if self.debug:
            if not np.all(depth[depth < self.MAX_OPENXR] <= self.depth_maximum):
                logger.warning(
                    f"Truncating valid values for render {path_in_tar} of {path_to_tar}, "
                    "consider setting depth_maximum "
                    f"higher than {depth[depth < self.MAX_OPENXR].max()}"
                )
            if not np.all(depth >= self.depth_minimum):
                logger.warning(
                    f"Truncating valid values for render {path_in_tar} of {path_to_tar}, "
                    "consider setting depth_minimum "
                    f"lower than {depth.min()}"
                )

        return Image.fromarray(
            (np.clip(depth, self.depth_minimum, self.depth_maximum) - self.depth_minimum)
            / (self.depth_maximum - self.depth_minimum)
        )

    def get_image_and_rays(
        self, tar: tarfile.TarFile, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        try:
            depth = self.obtain_depth(tar=tar, path_in_tar=path_in_tar)
        except TypeError as e:
            raise TypeError(f"Failed to obtain depth from {path_in_tar} in {path_to_tar}: {e}")
        assert depth is not None, f"No render {path_in_tar} found in {path_to_tar}"

        depth = self.normalize_depth(depth, path_to_tar=path_to_tar, path_in_tar=path_in_tar)

        partition = path_in_tar.split(os.path.sep)[-2]
        return self._transform_image_and_get_rays(
            image=depth,
            camera_transform=self.get_camera_transform(
                tar=tar, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )

    def get_image_and_rays_from_cache(self, path_to_tar: str, path_in_tar: str):
        path_to_cache, image_file = self.get_path_to_cache_and_image_file(
            path_to_tar=path_to_tar, path_in_tar=path_in_tar
        )
        depth = cv2.imread(image_file, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)[:, :, 0]

        depth = self.normalize_depth(depth, path_to_tar=path_to_tar, path_in_tar=path_in_tar)

        partition = path_in_tar.split(os.path.sep)[-2]
        image, rays_tensor, alpha = self._transform_image_and_get_rays(
            image=depth,
            camera_transform=self.get_camera_transform_from_cache(
                path_to_cache=path_to_cache, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )
        return image, rays_tensor, alpha

    def torch_to_pil(self, img: torch.Tensor):
        return (self.depth_maximum - self.depth_minimum) * tensor_to_images(
            img.clamp(0, 1)
        ) + self.depth_minimum

    def visualize_depth_image(self, depth: np.ndarray) -> Image.Image:
        """Visualize depth image.

        Args:
            depth: Depth image.
        """
        assert (
            depth.ndim == 2
        ), f"Input depth must be HxW and is {depth.ndim} with shape {depth.shape}"
        norm = colors.Normalize(vmin=self.depth_minimum, vmax=self.depth_maximum, clip=True)
        colored = self.cmap(norm(depth))  # norm(depth) is guaranteed to be in [0, 1]
        rgb = (colored[..., :3] * 255).astype(np.uint8)
        return Image.fromarray(rgb)
