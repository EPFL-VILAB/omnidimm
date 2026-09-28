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
Dataset providing masks and Plucker rays to the depth tokenizer.
"""

import os
import tarfile
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from omnidimm.data.utils import tensor_to_images
from omnidimm.tokenizers.image.data import ObjaverseImageDataset

# Needed to read OpenEXR files
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2  # noqa: E402


class ObjaverseMaskDataset(ObjaverseImageDataset):
    def __init__(self, mask_threshold: float = 0.5, *args, **kwargs):
        """Initialize objaverse mask image dataset."""
        super().__init__(modality="alpha", normalize=False, *args, **kwargs)
        self.mask_threshold = mask_threshold
        assert (
            0 <= mask_threshold <= 1
        ), f"Mask threshold must be between 0 and 1 but found {mask_threshold}"

    def _transform_image_and_get_rays(
        self, image, camera_transform, path_to_tar, path_in_tar
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha, rays_tensor, alpha_orig = super()._transform_image_and_get_rays(
            image=image,
            camera_transform=camera_transform,
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )
        # Binarize after transforms to avoid having values not in {0, 1}
        # by e.g., interpolation due to resizing
        mask = (alpha > self.mask_threshold).float()
        return mask, rays_tensor, alpha_orig

    def get_image_and_rays(
        self, tar: tarfile.TarFile, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        compressed_render = tar.extractfile(path_in_tar)
        assert compressed_render is not None, f"No render {path_in_tar} found in {path_to_tar}"
        # Load depth according to src/slmm/data/labelling/blender_render_one_object.py
        # cv2.imdecode yields a 3-channel image, but all channels are the same and we
        # take the first one
        alpha = cv2.imdecode(
            np.asarray(bytearray(compressed_render.read())),
            cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH,
        )[:, :, 0]

        assert np.all(alpha) >= 0 and np.all(alpha) <= 1, (
            "Alpha values must be between 0 and 1 but found "
            f"min {alpha.min()} and max {alpha.max()}"
        )

        partition = path_in_tar.split(os.path.sep)[-2]
        return self._transform_image_and_get_rays(
            image=Image.fromarray(alpha),
            camera_transform=self.get_camera_transform(
                tar=tar, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )

    def get_image_and_rays_from_cache(
        self, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path_to_cache, image_file = self.get_path_to_cache_and_image_file(
            path_to_tar=path_to_tar, path_in_tar=path_in_tar
        )
        # Load depth according to src/slmm/data/labelling/blender_render_one_object.py
        # cv2.imdecode yields a 3-channel image, but all channels are the same and we
        # take the first one
        alpha = cv2.imread(
            image_file,
            cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH,
        )[:, :, 0]

        assert np.all(alpha) >= 0 and np.all(alpha) <= 1, (
            "Alpha values must be between 0 and 1 but found "
            f"min {alpha.min()} and max {alpha.max()}"
        )

        partition = path_in_tar.split(os.path.sep)[-2]
        return self._transform_image_and_get_rays(
            image=Image.fromarray(alpha),
            camera_transform=self.get_camera_transform_from_cache(
                path_to_cache=path_to_cache, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )

    @staticmethod
    def image_to_tensor(
        image: np.ndarray,
        short_size: Optional[int] = 224,
        mask_threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Turn a user-supplied silhouette image into the tensor the tokenizer expects.

        This is the raw-input counterpart of `get_image_and_rays`, and it is what
        `ChainGenerator.tokenize_image_for_modality` calls for a hand-drawn / rendered mask
        (hence `short_size`, the keyword the cosmos datasets use, rather than `image_size`).

        `ObjaverseImageDataset.image_to_tensor` cannot be inherited here: it applies ImageNet
        normalisation and keeps 3 channels, while the mask VQ-VAE is `n_channels=1` over a
        binary image. The pipeline below mirrors the training one — resize, then threshold, so
        interpolation can never leave values outside {0, 1}.

        Convention: **white (high) is the object**, matching the training tensor where
        `alpha > threshold` is foreground. Note `tensor_to_image` inverts for display, so a
        decoded mask PNG shows a black object on white and must be inverted before it can be
        fed back in here.
        """
        arr = np.asarray(image)
        if arr.ndim == 3:
            # `ChainGenerator._to_pil` coerces every input to RGB, so a silhouette arrives as
            # three identical channels; an RGBA source has already been flattened by then.
            arr = arr[..., :3].mean(axis=-1)
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        alpha = torch.from_numpy(np.ascontiguousarray(arr)).float().unsqueeze(0)
        mask = ObjaverseMaskDataset.process_alpha(
            alpha, image_size=short_size, mask_threshold=mask_threshold,
        )
        # for compatibility with the (image, alpha) contract of the cosmos datasets
        return mask, torch.ones_like(mask)

    @staticmethod
    def process_alpha(
        alpha: torch.Tensor,
        image_size: Optional[int] = 224,
        mask_threshold: float = 0.5,
    ) -> torch.Tensor:
        transform_list = []

        need_resize = True if image_size is not None else False
        if need_resize:
            transform_list.append(transforms.Resize(image_size, antialias=True))

        transform = transforms.Compose(transform_list)

        image = transform(alpha)

        mask = (image > mask_threshold).float()

        return mask

    def torch_to_pil(self, img: torch.Tensor):
        return super().torch_to_pil(img <= self.mask_threshold)

    @staticmethod
    def tensor_to_image(img: torch.Tensor, mask_threshold=0.5) -> np.ndarray:
        B, C, H, W = img.shape
        img = (img <= mask_threshold).float()

        img = img.repeat_interleave(3, dim=1)  # Convert to 3-channel image
        np_img = (255 * tensor_to_images(img.clamp(0, 1))).astype(np.uint8)
        if B == 1:
            np_img = np_img[None, ...]

        return np_img
