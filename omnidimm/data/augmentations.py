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
This module contains custom classes to provide augmentation parameters for data augmentation.

All the augmentation parameters inherit from the base class `AugmentationParams` and implement
the get_params method to return the dictionary of parameters describing the augmentation.

Code adapted from:
   https://github.com/pytorch/vision/blob/main/torchvision/transforms/transforms.py
"""

import random
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torchvision.transforms.functional as F
from torch import nn


def _check_sequence_input(x, name, req_sizes):
    msg = req_sizes[0] if len(req_sizes) < 2 else " or ".join([str(s) for s in req_sizes])
    if not isinstance(x, Sequence):
        raise TypeError(f"{name} should be a sequence of length {msg}.")
    if len(x) not in req_sizes:
        raise ValueError(f"{name} should be a sequence of length {msg}.")


def _setup_angle(x, name, req_sizes=(2,)):
    if isinstance(x, Union[int, float]):
        if x < 0:
            raise ValueError(f"If {name} is a single number, it must be positive.")
        x = [-x, x]
    else:
        _check_sequence_input(x, name, req_sizes)

    return [float(d) for d in x]


class AugmentationParams:
    """Base class for augmentations with parameters."""

    def get_params(self) -> Dict[str, Any]:
        """Get parameters for the augmentation.

        Returns:
            dict: Parameters for the augmentation.
        """
        raise NotImplementedError


class ColorJitterParams(AugmentationParams, nn.Module):
    """Randomly change the brightness, contrast, saturation and hue of an image.
    If the image is torch Tensor, it is expected
    to have [..., 1 or 3, H, W] shape, where ... means an arbitrary number of leading dimensions.
    If img is PIL Image, mode "1", "I", "F" and modes with transparency (alpha channel)
    are not supported.

    Args:
        brightness (float or tuple of float (min, max)): How much to jitter brightness.
            brightness_factor is chosen uniformly from [max(0, 1 - brightness), 1 + brightness]
            or the given [min, max]. Should be non negative numbers.
        contrast (float or tuple of float (min, max)): How much to jitter contrast.
            contrast_factor is chosen uniformly from [max(0, 1 - contrast), 1 + contrast]
            or the given [min, max]. Should be non-negative numbers.
        saturation (float or tuple of float (min, max)): How much to jitter saturation.
            saturation_factor is chosen uniformly from [max(0, 1 - saturation), 1 + saturation]
            or the given [min, max]. Should be non negative numbers.
        hue (float or tuple of float (min, max)): How much to jitter hue.
            hue_factor is chosen uniformly from [-hue, hue] or the given [min, max].
            Should have 0<= hue <= 0.5 or -0.5 <= min <= max <= 0.5.
            To jitter hue, the pixel values of the input image has to be non-negative for
            conversion to HSV space; thus it does not work if you normalize your image to an
            interval with negative values, or use an interpolation that generates negative values
            before using this function.
    """

    def __init__(
        self,
        brightness: Union[float, Tuple[float, float]] = 0.0,
        contrast: Union[float, Tuple[float, float]] = 0.0,
        saturation: Union[float, Tuple[float, float]] = 0.0,
        hue: Union[float, Tuple[float, float]] = 0.0,
    ) -> None:
        super().__init__()
        self.brightness = self._check_input(brightness, "brightness")
        self.contrast = self._check_input(contrast, "contrast")
        self.saturation = self._check_input(saturation, "saturation")
        self.hue = self._check_input(
            hue, "hue", center=0, bound=(-0.5, 0.5), clip_first_on_zero=False
        )

    @torch.jit.unused
    def _check_input(
        self,
        value: Union[float, Tuple[float, float]],
        name: str,
        center=1,
        bound=(0, float("inf")),
        clip_first_on_zero: bool = True,
    ) -> Optional[Tuple[float, float]]:
        if isinstance(value, float):
            if value < 0:
                raise ValueError(f"If {name} is a single number, it must be non negative.")
            value_list = [center - float(value), center + float(value)]
            if clip_first_on_zero:
                value_list[0] = max(value_list[0], 0.0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            value_list = [float(value[0]), float(value[1])]
        else:
            raise TypeError(f"{name} should be a single number or a list/tuple with length 2.")

        if not bound[0] <= value_list[0] <= value_list[1] <= bound[1]:
            raise ValueError(f"{name} values should be between {bound}, but got {value}.")

        # if value is 0 or (1., 1.) for brightness/contrast/saturation
        # or (0., 0.) for hue, do nothing
        if value_list[0] == value_list[1] == center:
            return None
        else:
            return (value_list[0], value_list[1])

    def get_params(
        self,
    ) -> Dict[str, Any]:
        """Get the parameters for the randomized transform to be applied on image.

        Args:
            brightness (tuple of float (min, max), optional): The range from which
                the brightness_factor is chosen uniformly. Pass None to turn off the transformation.
            contrast (tuple of float (min, max), optional): The range from which the contrast
                factor is chosen uniformly. Pass None to turn off the transformation.
            saturation (tuple of float (min, max), optional): The range from which the
                saturation_factor is chosen uniformly. Pass None to turn off the transformation.
            hue (tuple of float (min, max), optional): The range from which the hue_factor is
                chosen uniformly. Pass None to turn off the transformation.

        Returns:
            tuple: The parameters used to apply the randomized transform
            along with their random order.
        """
        fn_idx = torch.randperm(4)

        b = (
            None
            if self.brightness is None
            else float(torch.empty(1).uniform_(self.brightness[0], self.brightness[1]))
        )
        c = (
            None
            if self.contrast is None
            else float(torch.empty(1).uniform_(self.contrast[0], self.contrast[1]))
        )
        s = (
            None
            if self.saturation is None
            else float(torch.empty(1).uniform_(self.saturation[0], self.saturation[1]))
        )
        h = None if self.hue is None else float(torch.empty(1).uniform_(self.hue[0], self.hue[1]))

        return {
            "fn_idx": fn_idx.tolist(),
            "brightness_factor": b,
            "contrast_factor": c,
            "saturation_factor": s,
            "hue_factor": h,
        }

    def forward(self, img, params: Optional[Dict[str, Any]] = None):
        """
        Args:
            img (PIL Image or Tensor): Input image.

        Returns:
            PIL Image or Tensor: Color jittered image.
        """
        if params is None:
            params = self.get_params()

        fn_idx = params["fn_idx"]
        brightness_factor = params["brightness_factor"]
        contrast_factor = params["contrast_factor"]
        saturation_factor = params["saturation_factor"]
        hue_factor = params["hue_factor"]

        if img.shape[-3] == 4:
            readd_alpha = True
            # Remove alpha and add it back after color jittering
            alpha_channel = img[..., 3:, :, :]
            img = img[..., :3, :, :]
        else:
            readd_alpha = False
            alpha_channel = None

        for fn_id in fn_idx:
            if fn_id == 0 and brightness_factor is not None:
                img = F.adjust_brightness(img, brightness_factor)
            elif fn_id == 1 and contrast_factor is not None:
                img = F.adjust_contrast(img, contrast_factor)
            elif fn_id == 2 and saturation_factor is not None:
                img = F.adjust_saturation(img, saturation_factor)
            elif fn_id == 3 and hue_factor is not None:
                img = F.adjust_hue(img, hue_factor)

        if readd_alpha:
            assert alpha_channel is not None
            img = torch.cat((img, alpha_channel), dim=-3)

        return img

    def __repr__(self) -> str:
        s = (
            f"{self.__class__.__name__}("
            f"brightness={self.brightness}"
            f", contrast={self.contrast}"
            f", saturation={self.saturation}"
            f", hue={self.hue})"
        )
        return s


class Random3DRotationParams(AugmentationParams, nn.Module):
    """Rotate a 3D input by angle.

    Args:
        degrees_x (sequence or number): Range of degrees to select from for the x-axis.
            If degrees is a number instead of sequence like (min, max), the range of degrees
            will be (-degrees, +degrees).
        degrees_y (sequence or number): Range of degrees to select from for the y-axis.
            If degrees is a number instead of sequence like (min, max), the range of degrees
            will be (-degrees, +degrees).
        degrees_z (sequence or number): Range of degrees to select from for the z-axis.
            If degrees is a number instead of sequence like (min, max), the range of degrees
            will be (-degrees, +degrees).

    """

    def __init__(
        self,
        degrees_x: Union[int, float, Sequence[float]] = 0,
        degrees_y: Union[int, float, Sequence[float]] = 0,
        degrees_z: Union[int, float, Sequence[float]] = 0,
    ):
        super().__init__()

        self.degrees_x = _setup_angle(degrees_x, name="degrees", req_sizes=(2,))
        self.degrees_y = _setup_angle(degrees_y, name="degrees", req_sizes=(2,))
        self.degrees_z = _setup_angle(degrees_z, name="degrees", req_sizes=(2,))

    def get_params(self) -> Dict[str, Any]:
        """Get parameters for ``rotate`` for a random rotation.

        Returns:
            float: angle parameter to be passed to ``rotate`` for random rotation.
        """
        seq_list = ["x", "y", "z"]
        random.shuffle(seq_list)

        angle_x = float(
            torch.empty(1).uniform_(float(self.degrees_x[0]), float(self.degrees_x[1])).item()
        )
        angle_y = float(
            torch.empty(1).uniform_(float(self.degrees_y[0]), float(self.degrees_y[1])).item()
        )
        angle_z = float(
            torch.empty(1).uniform_(float(self.degrees_z[0]), float(self.degrees_z[1])).item()
        )
        return {
            "seq": "".join(seq_list),
            "angles_in_degrees": (angle_x, angle_y, angle_z),
        }

    def forward(self, img, params: Optional[Dict[str, Any]] = None):
        """
        Args:
            img (Tensor): Input 3D tensor.

        Returns:
            Tensor: Rotated 3D tensor.
        """
        raise NotImplementedError("3D rotation not implemented yet.")

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + f"(degrees_x={self.degrees_x}"
        format_string += f", degrees_y={self.degrees_y}"
        format_string += f", degrees_z={self.degrees_z}"
        format_string += ")"
        return format_string
