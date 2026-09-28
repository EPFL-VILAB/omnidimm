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

from typing import Dict, Optional, Tuple, Union

import matplotlib
import matplotlib.colors as colors
import mediapy as media
import numpy as np
import torch
from PIL import Image

from omnidimm.tokenizers.nn.rays import Rays, compute_ndc_coordinates

from .data import ObjaverseDepthDataset

_DTYPE = torch.bfloat16
_SPATIAL_ALIGN = 16


class ObjaverseDepthCosmosDataset(ObjaverseDepthDataset):
    def __init__(self, short_size: Optional[int] = None, epsilon=1e-6, *args, **kwargs):
        if "image_size" not in kwargs:
            kwargs["image_size"] = short_size
        super().__init__(*args, **kwargs)
        self.short_size = short_size
        self.epsilon = epsilon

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
        if isinstance(image, Image.Image):
            image = np.asarray(image)

        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        # convert RGBA to RGB
        if image.shape[-1] == 4:
            image = image[..., :3]
        #####################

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
            image = np.clip(image, 0, 1)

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
            constant_values=1,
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
        image = image.transpose(indices)
        # Map [0, 1] -> [epsilon, 1]
        image = (1 - self.epsilon) * image + self.epsilon
        # Convert depth to disparity: [epsilon, 1] -> [1, 1/epsilon]
        image = 1 / image
        # Apply double log map
        image = np.log(np.log(image + 1))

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
    def image_to_tensor(
        image: np.ndarray,
        short_size: Optional[int] = 224,
        epsilon: float = 1e-6,
        depth_minimum: Optional[float] = None,
        depth_maximum: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Depth map -> the tensor the depth tokenizer expects. Raw-input counterpart of
        `_transform_image_and_get_rays`, whose four-step map it reproduces exactly.

        `ObjaverseImageDataset.image_to_tensor` cannot be inherited: it takes `image_size` rather
        than the `short_size` the generation path passes (so a raw depth map raises `TypeError`
        before reaching the tokenizer), and it applies 3-channel ImageNet normalisation, which is
        not what a depth map is. What this modality's tokenizer was trained on instead is

            [0, 1] -> [epsilon, 1] -> disparity 1/x -> log(log(x + 1))

        and skipping the double log leaves values spanning six orders of magnitude.

        **The input must be normalised depth in [0, 1], 0 = nearest.** That is
        `(clip(metric, depth_minimum, depth_maximum) - depth_minimum) / (depth_maximum -
        depth_minimum)`, matching `ObjaverseDepthDataset.obtain_depth`. Pass `depth_minimum` /
        `depth_maximum` to hand in **metric** depth in metres instead and have it normalised here
        with the training bounds (1, 3) — an absolute-scale map normalised by its own min/max
        is a *different* depth map, and the model reads the difference as a different object size.

        Padding uses `constant_values=1` (farthest) for the same reason training does: zero-padding
        would read as a rim of geometry at the near plane.
        """
        source = np.asarray(image)
        if source.ndim == 3:
            # `_to_pil` coerces every raw input to RGB, so a depth map arrives as three identical
            # channels; take one rather than averaging, which is what the training loader does.
            source = source[..., 0]
        arr = source.astype(np.float32)
        if depth_minimum is not None or depth_maximum is not None:
            low = 1 if depth_minimum is None else float(depth_minimum)
            high = 3 if depth_maximum is None else float(depth_maximum)
            arr = (np.clip(arr, low, high) - low) / (high - low)
        elif source.dtype == np.uint8:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)
        image_3c = np.stack([arr] * 3, axis=-1)

        if short_size is not None:
            height, width = image_3c.shape[-3:-1]
            if height <= width:
                height_new, width_new = short_size, int(width * short_size / height + 0.5)
                width_new = width_new if width_new % 2 == 0 else width_new + 1
            else:
                height_new, width_new = int(height * short_size / width + 0.5), short_size
                height_new = height_new if height_new % 2 == 0 else height_new + 1
            image_3c = np.clip(media.resize_image(image_3c, shape=(height_new, width_new)), 0, 1)
            height, width = height_new, width_new
        else:
            height, width = image_3c.shape[-3:-1]

        height_to_pad = (
            (_SPATIAL_ALIGN - height % _SPATIAL_ALIGN) if height % _SPATIAL_ALIGN != 0 else 0
        )
        width_to_pad = (
            (_SPATIAL_ALIGN - width % _SPATIAL_ALIGN) if width % _SPATIAL_ALIGN != 0 else 0
        )
        image_3c = np.pad(
            image_3c,
            (
                (height_to_pad >> 1, height_to_pad - (height_to_pad >> 1)),
                (width_to_pad >> 1, width_to_pad - (width_to_pad >> 1)),
                (0, 0),
            ),
            mode="constant",
            constant_values=1,
        )

        # Alpha comes off the [0, 1] map, BEFORE the disparity/log maps — the same order as
        # training, where after the log a "zero" pixel is no longer zero.
        torch_alpha = (
            (torch.from_numpy(image_3c).float().permute(2, 0, 1).abs() > 1e-6)
            .any(dim=0)
            .to(torch.long)
        )

        mapped = image_3c.transpose(2, 0, 1)
        mapped = (1 - epsilon) * mapped + epsilon
        mapped = 1 / mapped
        mapped = np.log(np.log(mapped + 1))
        return torch.from_numpy(mapped).to(_DTYPE), torch_alpha

    def torch_to_pil(self, input_tensor: torch.Tensor) -> np.ndarray:
        """Converts tensor to metric depth.
        Adapted from the tensor2numpy function from Cosmos-Tokenizer:
        https://github.com/NVIDIA/Cosmos-Tokenizer/blob/4f65b6fec939ec58e18b62143d4dd13660cca0df/cosmos_tokenizer/utils.py#L273

        Args:
            input_tensor: Input image tensor of Bx1xHxW layout
        Returns:
            A numpy image of layout BxHxWx3, range [0..255], uint8 dtype.
        """
        ndim = input_tensor.ndim

        # Undo x->log(log(x + 1)) transform
        output_image = torch.exp(torch.exp(input_tensor.float())) - 1
        # Undo x->1/x transform
        output_image = 1 / output_image
        # Undo [0, 1]->[epsilon, 1] mapping
        output_image = (output_image - self.epsilon) / (1 - self.epsilon)

        # Make sure input is in [0, 1] and take mean across channel dimension (RGB)
        # Unsqueeze to add channel dimension again (1 channel)
        output_image = output_image.clamp(0, 1).mean(dim=1).unsqueeze(1).cpu().numpy()
        output_image = output_image.transpose((0,) + tuple(range(2, ndim)) + (1,))
        # Convert back to metric depth
        return (self.depth_maximum - self.depth_minimum) * output_image[..., 0] + self.depth_minimum

    @staticmethod
    def tensor_to_image(
        input_tensor: torch.Tensor,
        depth_minimum: float = 1,
        depth_maximum: float = 3,
        epsilon: float = 1e-6,
    ) -> np.ndarray:
        # TODO: should convert torch_to_pil into a static method and use that instead
        """Same as torch_to_pil but static method."""
        ndim = input_tensor.ndim

        # Undo x->log(log(x + 1)) transform
        output_image = torch.exp(torch.exp(input_tensor.float())) - 1
        # Undo x->1/x transform
        output_image = 1 / output_image
        # Undo [0, 1]->[epsilon, 1] mapping
        output_image = (output_image - epsilon) / (1 - epsilon)

        # Make sure input is in [0, 1] and take mean across channel dimension (RGB)
        # Unsqueeze to add channel dimension again (1 channel)
        output_image = output_image.clamp(0, 1).mean(dim=1).unsqueeze(1).cpu().numpy()
        output_image = output_image.transpose((0,) + tuple(range(2, ndim)) + (1,))

        # Convert back to metric depth
        metric_depth = (depth_maximum - depth_minimum) * output_image[..., 0] + depth_minimum

        # Visualize depth image
        norm = colors.Normalize(vmin=depth_minimum, vmax=depth_maximum, clip=True)
        colored = matplotlib.colormaps["viridis"](norm(metric_depth))
        rgb = (colored[..., :3] * 255).astype(np.uint8)

        return rgb
