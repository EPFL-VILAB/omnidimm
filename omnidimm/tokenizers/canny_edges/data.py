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
Dataset providing canny edges obtained from RGB images and Plucker rays to the edge tokenizer.

torch_to_pil method is adapted from:
    https://github.com/apple/ml-4m/blob/main/fourm/utils/plotting_utils.py#L165
"""

import os
import tarfile
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from omnidimm.data.utils import denormalize, tensor_to_images
from omnidimm.tokenizers.image.data import AlphaMerging, ObjaverseImageDataset


class ObjaverseCannyEdgesDataset(ObjaverseImageDataset):
    normalization_mean = [0.5]
    normalization_std = [0.5]

    def __init__(
        self,
        low_threshold: float = 100,
        high_threshold: float = 200,
        hflip: Optional[float] = None,
        min_crop_scale: Optional[float] = None,
        *args,
        **kwargs,
    ):
        """Initialize the ObjaverseCannyEdgesDataset.

        The Canny edge detection has a Hysteresis Thresholding stage to decide which
        edges are really edges and which are not. For this, we need two threshold values,
        low_threshold and high_threshold. Any edges with intensity gradient more than high_threshold
        are sure to be edges and those below low_threshold are sure to be non-edges, so discarded.
        Those who lie between these two thresholds are classified edges or non-edges based on
        their connectivity. If they are connected to "sure-edge" pixels, they are considered to be
        part of edges. Otherwise, they are also discarded.

        See https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html for more details.

        Args:
            low_threshold: Low threshold specified above. Defaults to 100.
            high_threshold: High trehsold specified above. Should be higher than the low_threshold.
                Defaults to 200.
        """
        # Do not use ImageNet normalization as we only have 1 channel and have already
        # defined mean and std above so that values are in [-1, 1]
        super().__init__(
            imagenet_default_mean_and_std=False,
            hflip=hflip,
            min_crop_scale=min_crop_scale,
            *args,
            **kwargs,
        )
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        assert (
            self.low_threshold < self.high_threshold
        ), "Low threshold must be lower than high threshold"
        assert self.high_threshold > 0, "High threshold must be positive"
        assert self.low_threshold < 255, "Low threshold must be lower than 255"

        if self.apply_augmentation:
            if hflip is not None or min_crop_scale is not None:
                raise NotImplementedError(
                    "Horizontal flip and cropping are not supported yet for canny edges. "
                    "The transformations are not applied post edge detection as they alter "
                    "the binary nature of the edges."
                )

    def obtain_edges(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

        assert self.image_size is not None, "Image size must be specified"
        if image.shape[0] != self.image_size or image.shape[1] != self.image_size:
            # Important! Resize the image BEFORE edge detection so that binary nature of edges is
            # preserved. If applying transformations post edge detection, the values
            # will be interpolated and yield an out-of-distribution input.
            image = cv2.resize(image, (self.image_size, self.image_size))

        edges = cv2.Canny(image, self.low_threshold, self.high_threshold)
        return Image.fromarray(edges)

    def get_image_and_rays(
        self, tar: tarfile.TarFile, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        compressed_render = tar.extractfile(path_in_tar)
        assert compressed_render is not None, f"No render {path_in_tar} found in {path_to_tar}"

        # Read image from tar
        image = cv2.imdecode(
            np.frombuffer(compressed_render.read(), dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )

        edges = self.obtain_edges(image)

        partition = path_in_tar.split(os.path.sep)[-2]
        edges, rays_tensor, alpha = self._transform_image_and_get_rays(
            image=edges,
            camera_transform=self.get_camera_transform(
                tar=tar, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )
        return edges, rays_tensor, alpha

    def get_image_and_rays_from_cache(self, path_to_tar: str, path_in_tar: str):
        path_to_cache, image_file = self.get_path_to_cache_and_image_file(
            path_to_tar=path_to_tar, path_in_tar=path_in_tar
        )
        image = cv2.imread(image_file, cv2.IMREAD_UNCHANGED)
        edges = self.obtain_edges(image)

        partition = path_in_tar.split(os.path.sep)[-2]
        edges, rays_tensor, alpha = self._transform_image_and_get_rays(
            image=edges,
            camera_transform=self.get_camera_transform_from_cache(
                path_to_cache=path_to_cache, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )
        return edges, rays_tensor, alpha

    @staticmethod
    def image_to_tensor(
        image: np.ndarray,
        image_size: Optional[int] = 224,
        normalize: bool = True,
        short_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Edge image -> the 1-channel tensor in [-1, 1] the edge tokenizer expects.

        `short_size` is the keyword `ChainGenerator.tokenize_image_for_modality` passes (it is
        the cosmos datasets' name for the same thing); without it a raw canny / sketch input
        raises `TypeError` before it ever reaches the tokenizer. It overrides `image_size`.

        Callers must supply WHITE edges on BLACK, matching `obtain_edges`'s `cv2.Canny` output —
        a scanned pencil sketch is the other way round and has to be inverted first.
        """
        if short_size is not None:
            image_size = short_size

        # The edge VQ-VAE is single-channel (`n_channels=1`), and training fed it an L-mode PIL
        # straight from `cv2.Canny`. A raw input arrives through
        # `ChainGenerator._to_pil`, which converts everything to RGB, so collapse the three
        # (identical) channels back down or `conv2d` fails with "expected input to have 1
        # channels, but got 3".
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            arr = arr[..., :3].mean(axis=-1).astype(arr.dtype)
        image = arr

        normalization_mean = [0.5]
        normalization_std = [0.5]

        transform_list = [
            transforms.ToTensor(),
            AlphaMerging(),
        ]

        need_resize = True if image_size is not None else False
        if need_resize:
            transform_list.append(transforms.Resize(image_size, antialias=True))

        if normalize:
            transform_list.append(transforms.Normalize(normalization_mean, normalization_std))

        transform = transforms.Compose(transform_list)

        image = transform(image)

        assert isinstance(image, torch.Tensor)

        # for compatibility
        alpha = torch.ones_like(image)

        return image, alpha

    @staticmethod
    def tensor_to_image(
        img: torch.Tensor, normalize=True, normalization_mean=[0.5], normalization_std=[0.5]
    ) -> np.ndarray:
        B, C, H, W = img.shape
        if normalize:
            img = denormalize(img, mean=normalization_mean, std=normalization_std)
        img = img.repeat_interleave(3, dim=1)  # Convert to 3-channel image
        np_img = (255 * tensor_to_images(img.clamp(0, 1))).astype(np.uint8)
        if B == 1:
            np_img = np_img[None, ...]
        return np_img
