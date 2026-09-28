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
Dataset providing normals and Plucker rays to the normal tokenizer.

Normalization of normals adapted from:
https://github.com/apple/ml-4m/blob/main/fourm/data/modality_transforms.py

Imagenet statistics taken from:
https://github.com/apple/ml-4m/blob/main/fourm/utils/data_constants.py
"""

import os
import tarfile
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.interpolate import griddata
from torchvision import transforms

from omnidimm.data.utils import (
    IMAGENET_SURFACE_NORMAL_MEAN,
    IMAGENET_SURFACE_NORMAL_STD,
    denormalize,
    tensor_to_images,
)
from omnidimm.tokenizers.image.data import AlphaMerging, ObjaverseImageDataset
from omnidimm.utils.misc import LRUCacheDict

# Needed to read OpenEXR files
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2  # noqa: E402


class ObjaverseNormalsDataset(ObjaverseImageDataset):
    def __init__(self, imagenet_default_mean_and_std=False, atol=1e-3, *args, **kwargs):
        """Initialize objaverse normal image dataset."""
        if imagenet_default_mean_and_std:
            # Overwrite default normalization values of [0.5, 0.5, 0.5] [0.5, 0.5, 0.5]
            self.normalization_mean = IMAGENET_SURFACE_NORMAL_MEAN
            self.normalization_std = IMAGENET_SURFACE_NORMAL_STD

        # Pass imagenet_default_mean_and_std=False to parent class
        # so that it does not overwrite the normal-specific normalization values
        super().__init__(modality="normals", imagenet_default_mean_and_std=False, *args, **kwargs)

        # Used in __getitem__
        # Set max size to avoid memory issues
        self.interpolated_normals = LRUCacheDict(max_size=1000)

        self.atol = atol

    def _transform_image_and_get_rays(
        self, image, camera_transform, path_to_tar, path_in_tar
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Transform global normals to view-specific normal vectors
        current_transform = [
            frame for frame in camera_transform["frames"] if frame["file_path"] in path_in_tar
        ]
        assert (
            len(current_transform) == 1
        ), f"{len(current_transform)} found for {path_in_tar} in {path_to_tar}"

        # Going from world to camera coordinates requires inverse of the transform matrix
        w2c_matrix_nerfstudio = np.linalg.inv(
            np.array(current_transform[0]["transform_matrix"], dtype=np.float32)
        )

        # Multiply w2c_matrix_nerfstudio's rotation part by normals
        # Do not consider translation part as normals are not affected by it for
        # being unit vectors.
        # Use transpose to multiply normals as row vectors from the right.
        assert isinstance(
            image, np.ndarray
        ), f"Normals for {path_in_tar} in {path_to_tar} are not a numpy array but {type(image)}"
        normals_b = image @ w2c_matrix_nerfstudio[:3, :3].T

        if self.debug:
            # Verify normals have either norm 1 or 0
            norms = np.linalg.norm(normals_b, axis=-1)

            assert np.logical_or(
                np.isclose(norms, 1, atol=self.atol), np.isclose(norms, 0, atol=self.atol)
            ).all(), (
                f"Normals for {path_in_tar} in {path_to_tar} have norm different "
                f"from 1 or 0: {norms} with maximum {np.abs(norms).max()} "
                f"and min {np.abs(norms.min())}"
            )

        # Map normals from [-1, 1] to [0, 1]
        normals_b = (normals_b + 1) / 2

        # Call parent class method to get rays
        return super()._transform_image_and_get_rays(
            image=normals_b,
            camera_transform=camera_transform,
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )

    def interpolate_normals(self, normals: np.ndarray, path_to_tar: str, path_in_tar) -> np.ndarray:
        # Replace NaNs with interpolated values
        nan_mask = np.isnan(normals)
        interpolation_indices = np.where(nan_mask)
        normals[interpolation_indices] = griddata(
            np.where(~nan_mask),
            normals[~nan_mask],
            interpolation_indices,
            method="nearest",
        )
        if path_to_tar not in self.interpolated_normals:
            self.interpolated_normals[path_to_tar] = {path_in_tar: normals}
        else:
            assert (
                path_in_tar not in self.interpolated_normals[path_to_tar]
            ), "Recomputing interpolated normals"
            self.interpolated_normals[path_to_tar][path_in_tar] = normals
        return normals

    def get_image_and_rays(
        self, tar: tarfile.TarFile, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        compressed_render = tar.extractfile(path_in_tar)
        assert compressed_render is not None, f"No render {path_in_tar} found in {path_to_tar}"

        # Load normal according to src/slmm/data/labelling/blender_render_one_object.py
        # cv2.imdecode yields a 3-channel image, but all channels are the same and we
        # take the first one

        if (path_to_tar in self.interpolated_normals) and (
            path_in_tar in self.interpolated_normals[path_to_tar]
        ):
            normals = self.interpolated_normals[path_to_tar][path_in_tar]
        else:
            normals = cv2.imdecode(
                np.asarray(bytearray(compressed_render.read())),
                cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH,
            )
            if np.isnan(normals).any():
                normals = self.interpolate_normals(
                    normals, path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )

        partition = path_in_tar.split(os.path.sep)[-2]
        return self._transform_image_and_get_rays(
            image=normals,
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

        if (path_to_tar in self.interpolated_normals) and (
            path_in_tar in self.interpolated_normals[path_to_tar]
        ):
            normals = self.interpolated_normals[path_to_tar][path_in_tar]
        else:
            normals = cv2.imread(image_file, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)[:, :, 0]
            if np.isnan(normals).any():
                normals = self.interpolate_normals(
                    normals, path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )

        partition = path_in_tar.split(os.path.sep)[-2]
        image, rays_tensor, alpha = self._transform_image_and_get_rays(
            image=normals,
            camera_transform=self.get_camera_transform_from_cache(
                path_to_cache=path_to_cache, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )
        return image, rays_tensor, alpha

    @staticmethod
    def image_to_tensor(
        image: np.ndarray,
        short_size: Optional[int] = 224,
        normalize: bool = True,
        imagenet_default_mean_and_std: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normal map -> the tensor the normals DiVAE expects. The raw-input counterpart of
        `get_image_and_rays`, and the exact inverse of `tensor_to_image` below.

        `ObjaverseImageDataset.image_to_tensor` cannot be inherited here for two reasons, and only
        the first one is loud: it takes `image_size`, not the `short_size` the generation path
        passes, so a raw normal map raises `TypeError` before reaching the tokenizer. The quiet one
        is that it applies **RGB** ImageNet normalisation, while `normals_v2` is configured with
        `imagenet_default_mean_and_std: false` and therefore trained on 0.5/0.5 — inheriting it
        would tokenize successfully and be wrong by a fixed offset per channel.

        Convention: the input must be a **view-space** normal map in the standard [-1, 1] -> [0, 1]
        encoding, i.e. what `tensor_to_image` produces. World-space normals look plausible and are
        wrong for every camera but the identity, because `_transform_image_and_get_rays` is what
        applies the world-to-camera rotation during training and there is no camera here.
        """
        normalization_mean = (
            IMAGENET_SURFACE_NORMAL_MEAN if imagenet_default_mean_and_std else [0.5, 0.5, 0.5]
        )
        normalization_std = (
            IMAGENET_SURFACE_NORMAL_STD if imagenet_default_mean_and_std else [0.5, 0.5, 0.5]
        )

        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]

        transform_list = [
            transforms.ToTensor(),
            AlphaMerging(),
        ]
        if short_size is not None:
            transform_list.append(transforms.Resize(short_size, antialias=True))
        if normalize:
            transform_list.append(transforms.Normalize(normalization_mean, normalization_std))

        tensor = transforms.Compose(transform_list)(arr)
        assert isinstance(tensor, torch.Tensor)

        # for compatibility with the (image, alpha) contract of the cosmos datasets
        return tensor, torch.ones_like(tensor[0:1, :, :])

    @staticmethod
    def tensor_to_image(
        img: torch.Tensor, normalize=True, normalization_mean=[0.5], normalization_std=[0.5]
    ) -> np.ndarray:
        B, C, H, W = img.shape
        if normalize:
            img = denormalize(img, mean=normalization_mean, std=normalization_std)
        np_img = (255 * tensor_to_images(img.clamp(0, 1))).astype(np.uint8)
        if B == 1:
            np_img = np_img[None, ...]
        return np_img
