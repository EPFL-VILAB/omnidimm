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
Dataset providing image and Plucker rays to the feature extractor used for feature tokenization.

DINOv2 code adapted from:
    https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/transforms.py
"""

from typing import Optional, Tuple

import numpy as np
import torch
from torchvision import transforms

from omnidimm.data.utils import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from omnidimm.tokenizers.features.visualize import features_to_images
from omnidimm.tokenizers.image.data import (
    AlphaMerging,
    BlenderImageDataset,
    GSOImageDataset,
    ObjaverseImageDataset,
    OmniObject3DImageDataset,
)
from omnidimm.tokenizers.features.clip.clip import _transform


class MaybeToTensor(transforms.ToTensor, torch.nn.Module):
    """
    Convert a ``PIL Image`` or ``numpy.ndarray`` to tensor, or keep as is if already a tensor.
    """

    def __call__(self, pic):
        """
        Args:
            pic (PIL Image, numpy.ndarray or torch.tensor): Image to be converted to tensor.
        Returns:
            Tensor: Converted image.
        """
        if isinstance(pic, torch.Tensor):
            return pic
        return super().__call__(pic)


class FeaturesImageDataset(BlenderImageDataset):
    def __init__(
        self,
        feature_extractor: str,
        hflip: Optional[float] = 0.5,
        interpolation=transforms.InterpolationMode.BICUBIC,
        jitter_scale: Optional[Tuple[float, float]] = None,
        jitter_trans: Optional[Tuple[float, float]] = None,
        concat_views: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__(
            hflip=hflip,
            jitter_scale=jitter_scale,
            jitter_trans=jitter_trans,
            concat_views=concat_views,
            *args,
            **kwargs,
        )
        if jitter_scale is not None or jitter_trans is not None:
            raise ValueError(
                "Jitter scale and translation are not supported in this dataset as it "
                "interferes with other augmentations like RandomResizeCropping."
            )

        if "global" in feature_extractor:
            assert concat_views, "Global feature extractor requires concat_views to be True."

        if "DINOv2" in feature_extractor:
            transforms_list: list[torch.nn.Module] = [AlphaMerging()]
            if self.apply_augmentation:
                transforms_list.append(
                    transforms.RandomResizedCrop(self.image_size, interpolation=interpolation)
                )
                if hflip is not None and hflip > 0.0:
                    transforms_list.append(transforms.RandomHorizontalFlip(hflip))
            else:
                transforms_list.extend([
                    transforms.Resize(self.image_size, interpolation=interpolation),
                    transforms.CenterCrop(self.image_size),
                ])

            transforms_list.extend([
                MaybeToTensor(),
                transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
            ])
            self.transform = transforms.Compose(transforms_list)
        elif "CLIP" in feature_extractor:
            self.transform = _transform(self.image_size)
        else:
            raise ValueError(f"Unsupported feature extractor: {feature_extractor}")

    @staticmethod
    def image_to_feature_tensor(
        image: np.ndarray,
        feature_extractor: str,
        image_size: int,
        interpolation=transforms.InterpolationMode.BICUBIC,
    ) -> torch.Tensor:
        if "DINOv2" in feature_extractor:
            transforms_list: list[torch.nn.Module] = [AlphaMerging()]

            transforms_list.extend([
                transforms.Resize(image_size, interpolation=interpolation),
                transforms.CenterCrop(image_size),
            ])

            transforms_list.extend([
                MaybeToTensor(),
                transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
            ])
            transform = transforms.Compose(transforms_list)
        elif "CLIP" in feature_extractor:
            transform = _transform(image_size)
        else:
            raise ValueError(f"Unsupported feature extractor: {feature_extractor}")

        image_out = transform(image)

        return image_out

    @staticmethod
    def tensor_to_image(img: torch.Tensor) -> np.ndarray:
        return features_to_images(img)


class ObjaverseImageForFeaturesDataset(ObjaverseImageDataset, FeaturesImageDataset):
    pass


class GSOImageForFeaturesDataset(GSOImageDataset, FeaturesImageDataset):
    pass


class OmniObject3DImageForFeaturesDataset(OmniObject3DImageDataset, FeaturesImageDataset):
    pass
