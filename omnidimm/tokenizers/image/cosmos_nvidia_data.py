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
Dataset for the Cosmos tokenizer.

Utils for data loading and processing for the Cosmos tokenizer adapted from:
https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/utils.py
"""

import io
import os
import tarfile
from typing import Dict, Optional, Tuple, Union

import mediapy as media
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from omnidimm.tokenizers.image.data import (
    BlenderImageDataset,
    GSOImageDataset,
    ObjaverseImageDataset,
    OmniObject3DImageDataset,
)
from omnidimm.tokenizers.nn.rays import Rays, compute_ndc_coordinates

_DTYPE = torch.bfloat16
_UINT8_MAX_F = float(torch.iinfo(torch.uint8).max)
_SPATIAL_ALIGN = 16


class ImageCosmosDataset(BlenderImageDataset):
    def __init__(
        self, short_size: Optional[int] = None, background: Optional[float] = 0.0, *args, **kwargs
    ):
        if "image_size" not in kwargs:
            kwargs["image_size"] = short_size
        super().__init__(*args, **kwargs)
        self.short_size = short_size
        self.background = background

    def get_image_and_rays(
        self, tar: tarfile.TarFile, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        compressed_render = tar.extractfile(path_in_tar)
        assert compressed_render is not None, f"No render {path_in_tar} found in {path_to_tar}"
        image = np.asarray(Image.open(io.BytesIO(compressed_render.read())))
        partition = path_in_tar.split(os.path.sep)[-2]
        return self._transform_image_and_get_rays(
            image=image,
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
        image = Image.open(image_file)
        partition = path_in_tar.split(os.path.sep)[-2]
        return self._transform_image_and_get_rays(
            image=image,
            camera_transform=self.get_camera_transform_from_cache(
                path_to_cache=path_to_cache, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )

    def _transform_image_and_get_rays(
        self,
        image: Union[np.ndarray, Image.Image],
        camera_transform: Dict,
        path_to_tar: str,
        path_in_tar: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        #####################
        # read_image method from Cosmos-Tokenizer after reading the image with PIL
        # as mediapy does not support reading images from bytes
        # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/utils.py#L155
        # convert the grey scale image to RGB
        # since our tokenizers always assume 3-channel RGB image
        assert isinstance(image, np.ndarray)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        # convert RGBA to RGB
        if image.shape[-1] == 4:
            if self.background is None:
                image = image[..., :3]
            else:
                alpha = image[..., 3:4] / 255.0
                bg = np.array([self.background * 255] * 3, dtype=image.dtype)
                image = image[..., :3] * alpha + (1 - alpha) * bg
        #####################

        # Correct possible misalignement of intrinsics from trained intrinsics
        # camera_transform["camera_angle_x"] = 1.0471975571106453  # 0.9272952180016122
        # camera_transform["sensor_width_mm"] = 57.73502731323242
        # camera_transform["sensor_height_mm"] = 57.73502731323242
        # camera_transform["camera_matrix"] = [
        #     [443.4049987792969, 0.0, 256.0],
        #     [0.0, 443.4049987792969, 256.0],
        #     [0.0, 0.0, 1.0],
        # ]

        current_transform = [
            frame for frame in camera_transform["frames"] if frame["file_path"] in path_in_tar
        ]
        assert (
            len(current_transform) == 1
        ), f"{len(current_transform)} found for {path_in_tar} in {path_to_tar}"
        c2w_matrix_nerfstudio = torch.tensor(current_transform[0]["transform_matrix"])

        #####################
        # resize_image function from Cosmos-Tokenizer
        # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/utils.py#L194
        # we added the computation of crop_params to track image resizing and cropping
        # and compute the NDC coordinates
        if self.short_size is not None:
            height, width = image.shape[-3:-1]
            if height <= width:
                height_new, width_new = self.short_size, int(width * self.short_size / height + 0.5)
                width_new = width_new if width_new % 2 == 0 else width_new + 1
            else:
                height_new, width_new = (
                    int(height * self.short_size / width + 0.5),
                    self.short_size,
                )
                height_new = height_new if height_new % 2 == 0 else height_new + 1
            image = media.resize_image(image, shape=(height_new, width_new))

            bbox = np.array([0, 0, width, height])
            length = max(width_new, height_new)
            s = length / min(width_new, height_new)
            crop_width = 2 * s * (bbox[2] - bbox[0]) / length

            height, width = height_new, width_new
            crop_params = torch.tensor([0, 0, crop_width, s])
        else:
            height, width = image.shape[-3:-1]
            crop_params = None
        #####################

        #####################
        # pad_image_batch function from Cosmos-Tokenizer
        # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/utils.py#L289
        height_to_pad = (
            (_SPATIAL_ALIGN - height % _SPATIAL_ALIGN) if height % _SPATIAL_ALIGN != 0 else 0
        )
        width_to_pad = (
            (_SPATIAL_ALIGN - width % _SPATIAL_ALIGN) if width % _SPATIAL_ALIGN != 0 else 0
        )

        image = np.pad(
            image,
            (
                (height_to_pad >> 1, height_to_pad - (height_to_pad >> 1)),
                (width_to_pad >> 1, width_to_pad - (width_to_pad >> 1)),
                (0, 0),
            ),
            mode="constant",
        )
        #####################

        #####################
        # numpy2tensor function from Cosmos-Tokenizer with default values
        # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/utils.py#L252
        # adapted to work with images, not batches of images
        torch_alpha = (
            (torch.from_numpy(np.array(image)).float().permute(2, 0, 1).abs() > 1e-6)
            .any(dim=0)
            .to(torch.long)
        )
        ndim = image.ndim

        indices = list(range(ndim))[-1:] + list(range(ndim))[:-1]
        image = image.transpose(indices) / _UINT8_MAX_F
        image = 2.0 * image - 1.0
        torch_image = torch.from_numpy(image).to(_DTYPE)
        #####################

        # NDC coordinates in xyd_grid have +x pointing to right, +y pointint up,
        # and z pointing towards the object (with a constant value of z=1)
        # Note that since z=1 there is no need to divide the values by z
        # Shape is (num_patches_x, num_patches_y, 3)
        num_patches_x = torch_image.shape[1] // self.patch_size
        num_patches_y = torch_image.shape[2] // self.patch_size
        xyd_grid = compute_ndc_coordinates(
            crop_parameters=crop_params,
            use_half_pix=self.use_half_pix,
            num_patches_x=num_patches_x,
            num_patches_y=num_patches_y,
        )
        xy_grid = xyd_grid[..., :2]
        xy_grid = xy_grid.reshape(*xy_grid.shape[:-3], -1, 2)

        # Focal length from
        # https://github.com/nerfstudio-project/nerfstudio/blob/01d3f73e2c520c03e90c8a417fcf2a74b79e56df/nerfstudio/data/dataparsers/blender_dataparser.py#L83
        # Do not scale by 0.5 * image_size as we are working on the NDC space
        # Work with camera_angle_y if specified. Otherwise, assume same vertical and horizontal
        # focal length
        camera_angle_x = camera_transform["camera_angle_x"]
        xyz_camera = (
            torch.FloatTensor([
                np.tan(0.5 * camera_angle_x),
                np.tan(0.5 * camera_transform.get("camera_angle_y", camera_angle_x)),
                1,
            ])
            * xyd_grid
        )

        # Transform previous coordinates to Nerfstudio
        # Flatten for easier operations
        xyz_camera_nerfstudio = (self.extra_rotation @ xyz_camera.reshape(-1, 3).T).T

        # Define homogenous camera coordinates to apply Nerfstudio c2w matrix
        homogenous_camera_nerfstudio = torch.cat(
            (xyz_camera_nerfstudio, torch.ones(size=(len(xyz_camera_nerfstudio), 1))), dim=1
        )
        unprojected = (c2w_matrix_nerfstudio @ homogenous_camera_nerfstudio.T).T[:, :3]

        # Origin of the camera in world coordinates
        origins = c2w_matrix_nerfstudio[:3, 3].unsqueeze(0).repeat(num_patches_x * num_patches_y, 1)

        directions = unprojected - origins
        if crop_params is not None:
            rays_object = Rays(
                origins=origins,
                directions=directions,
                crop_parameters=crop_params,
                num_patches_x=num_patches_x,
                num_patches_y=num_patches_y,
            )
        else:
            rays_object = Rays(
                origins=origins,
                directions=directions,
                num_patches_x=num_patches_x,
                num_patches_y=num_patches_y,
                ndc_coordinates=xy_grid,
            )
        if self.use_plucker:
            rays_object = rays_object.to_plucker()

        rays_tensor = rays_object.to_spatial(include_ndc_coordinates=self.append_ndc)
        return torch_image, rays_tensor, torch_alpha

    @staticmethod
    def tf_matrix_to_rays(
        transform_matrix,
        num_patches_x=14,
        num_patches_y=14,
        camera_angle_x=60 / 180 * np.pi,
        append_ndc=True,
        use_plucker=True,
        use_half_pix=True,
        extra_rotation=torch.from_numpy(
            Rotation.from_euler("y", 180, degrees=True).as_matrix()
        ).float(),
        crop_params=torch.tensor([0, 0, 512 / 224 * 2, 1]),
    ):
        c2w_matrix_nerfstudio = transform_matrix

        # NDC coordinates in xyd_grid have +x pointing to right, +y pointint up,
        # and z pointing towards the object (with a constant value of z=1)
        # Note that since z=1 there is no need to divide the values by z
        xyd_grid = compute_ndc_coordinates(
            crop_parameters=crop_params,
            use_half_pix=use_half_pix,
            num_patches_x=num_patches_x,
            num_patches_y=num_patches_y,
        )
        xy_grid = xyd_grid[..., :2]
        xy_grid = xy_grid.reshape(*xy_grid.shape[:-3], -1, 2)

        # Focal length from
        # https://github.com/nerfstudio-project/nerfstudio/blob/01d3f73e2c520c03e90c8a417fcf2a74b79e56df/nerfstudio/data/dataparsers/blender_dataparser.py#L83
        # Do not scale by 0.5 * image_size as we are working on the NDC space
        # Work with camera_angle_y if specified. Otherwise, assume same vertical and horizontal
        # focal length
        xyz_camera = (
            torch.FloatTensor([
                np.tan(0.5 * camera_angle_x),
                np.tan(0.5 * camera_angle_x),
                1,
            ])
            * xyd_grid
        )

        # Transform previous coordinates to Nerfstudio
        # Flatten for easier operations
        xyz_camera_nerfstudio = (extra_rotation @ xyz_camera.reshape(-1, 3).T).T

        # Define homogenous camera coordinates to apply Nerfstudio c2w matrix
        homogenous_camera_nerfstudio = torch.cat(
            (xyz_camera_nerfstudio, torch.ones(size=(len(xyz_camera_nerfstudio), 1))), dim=1
        )
        unprojected = (c2w_matrix_nerfstudio @ homogenous_camera_nerfstudio.T).T[:, :3]

        # Origin of the camera in world coordinates
        origins = c2w_matrix_nerfstudio[:3, 3].unsqueeze(0).repeat(num_patches_x * num_patches_y, 1)

        directions = unprojected - origins
        if crop_params is not None:
            rays_object = Rays(
                origins=origins,
                directions=directions,
                crop_parameters=crop_params,
                num_patches_x=num_patches_x,
                num_patches_y=num_patches_y,
            )
        else:
            rays_object = Rays(
                origins=origins,
                directions=directions,
                num_patches_x=num_patches_x,
                num_patches_y=num_patches_y,
                ndc_coordinates=xy_grid,
            )
        if use_plucker:
            rays_object = rays_object.to_plucker()

        rays_tensor = rays_object.to_spatial(include_ndc_coordinates=append_ndc)
        return rays_tensor

    @staticmethod
    def image_to_tensor(
        image: np.ndarray, background: Optional[float] = 0.0, short_size: Optional[int] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts image in range [0..255] to tensor in [-1,1]. for cosmos tokenizer."""
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        # convert RGBA to RGB
        if image.shape[-1] == 4:
            if background is None:
                image = image[..., :3]
            else:
                alpha = image[..., 3:4] / 255.0
                bg = np.array([background * 255] * 3, dtype=image.dtype)
                image = image[..., :3] * alpha + (1 - alpha) * bg

        if short_size is not None:
            height, width = image.shape[-3:-1]
            if height <= width:
                height_new, width_new = short_size, int(width * short_size / height + 0.5)
                width_new = width_new if width_new % 2 == 0 else width_new + 1
            else:
                height_new, width_new = (
                    int(height * short_size / width + 0.5),
                    short_size,
                )
                height_new = height_new if height_new % 2 == 0 else height_new + 1
            image = media.resize_image(image, shape=(height_new, width_new))

            bbox = np.array([0, 0, width, height])
            length = max(width_new, height_new)
            s = length / min(width_new, height_new)
            crop_width = 2 * s * (bbox[2] - bbox[0]) / length

            height, width = height_new, width_new
            crop_params = torch.tensor([0, 0, crop_width, s])
        else:
            height, width = image.shape[-3:-1]
            crop_params = None

        # pad_image_batch function from Cosmos-Tokenizer
        # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/utils.py#L289
        height_to_pad = (
            (_SPATIAL_ALIGN - height % _SPATIAL_ALIGN) if height % _SPATIAL_ALIGN != 0 else 0
        )
        width_to_pad = (
            (_SPATIAL_ALIGN - width % _SPATIAL_ALIGN) if width % _SPATIAL_ALIGN != 0 else 0
        )

        image = np.pad(
            image,
            (
                (height_to_pad >> 1, height_to_pad - (height_to_pad >> 1)),
                (width_to_pad >> 1, width_to_pad - (width_to_pad >> 1)),
                (0, 0),
            ),
            mode="constant",
        )

        # numpy2tensor function from Cosmos-Tokenizer with default values
        # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/utils.py#L252
        # adapted to work with images, not batches of images
        torch_alpha = (
            (torch.from_numpy(np.array(image)).float().permute(2, 0, 1).abs() > 1e-6)
            .any(dim=0)
            .to(torch.long)
        )
        ndim = image.ndim

        indices = list(range(ndim))[-1:] + list(range(ndim))[:-1]
        image = image.transpose(indices) / _UINT8_MAX_F
        image = 2.0 * image - 1.0
        torch_image = torch.from_numpy(image).to(_DTYPE)

        return torch_image, torch_alpha

    @staticmethod
    def tensor_to_image(input_tensor: torch.Tensor, range_min: int = -1) -> np.ndarray:
        """Converts tensor in [-1,1] to image(dtype=np.uint8) in range [0..255].
        Adapted from the tensor2numpy function from Cosmos-Tokenizer:
        https://github.com/NVIDIA/Cosmos-Tokenizer/blob/4f65b6fec939ec58e18b62143d4dd13660cca0df/cosmos_tokenizer/utils.py#L273

        Args:
            input_tensor: Input image tensor of Bx3xHxW layout, range [-1..1].
        Returns:
            A numpy image of layout BxHxWx3, range [0..255], uint8 dtype.
        """
        if range_min == -1:
            input_tensor = (input_tensor.float() + 1.0) / 2.0
        ndim = input_tensor.ndim
        output_image = input_tensor.clamp(0, 1).cpu().numpy()
        output_image = output_image.transpose((0,) + tuple(range(2, ndim)) + (1,))
        return (output_image * _UINT8_MAX_F + 0.5).astype(np.uint8)


class ObjaverseImageCosmosDataset(ObjaverseImageDataset, ImageCosmosDataset):
    pass


class GSOImageCosmosDataset(GSOImageDataset, ImageCosmosDataset):
    pass


class OmniObject3DImageCosmosDataset(OmniObject3DImageDataset, ImageCosmosDataset):
    pass
