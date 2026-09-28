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
Modality transforms for different data types.

Code adapted from:
    https://github.com/apple/ml-4m/blob/main/fourm/data/modality_transforms.py
"""

import random
from abc import ABC, abstractmethod
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchvision.transforms.functional as TF
from einops import repeat
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig
from PIL import Image
from torchvision.ops import masks_to_boxes
from torchvision.transforms.functional import to_pil_image
from torchvision.transforms.v2 import Compose, RandomResizedCrop, Resize
from torchvision.utils import draw_bounding_boxes

from ..tokenizers.image.data import AlphaMerging
from ..utils.misc import to_2tuple
from .augmentations import ColorJitterParams, Random3DRotationParams
from .utils import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    IMAGENET_INCEPTION_MEAN,
    IMAGENET_INCEPTION_STD,
)


# The @-symbol is used to specify the resolution of a modality. Syntax: modality@resolution
def get_transform_key(mod_name):
    return mod_name.split("@")[0]


def get_transform(mod_name, transforms_dict):
    transform_key = get_transform_key(mod_name)
    if transform_key not in transforms_dict:
        return IdentityTransform()
    else:
        return transforms_dict[transform_key]


def get_pil_resample_mode(resample_mode: str | None):
    """
    Returns the PIL resampling mode for the given resample mode string.

    Args:
        resample_mode: Resampling mode string
    """
    if resample_mode is None:
        return None
    elif resample_mode == "bilinear":
        return Image.Resampling.BILINEAR
    elif resample_mode == "bicubic":
        return Image.Resampling.BICUBIC
    elif resample_mode == "nearest":
        return Image.Resampling.NEAREST
    else:
        raise ValueError(f"Resample mode {resample_mode} is not supported.")


class CenterWRT2DBBoxTransform(torch.nn.Module):
    """Transform the image so that the object is centered relative to its 2d bounding box"""

    def __init__(self):
        super().__init__()

        # Set everything below the threshold to 0
        self.alpha_threshold = 5 / 255.0

        # Fill with transparent black when translating the image to avoid artifacts in the alpha channel
        self.fill_value = [0.0] * 4

        # Amount of image to take up with bounding box after scaling
        self.scale_percent = 0.95

        # Random rotation range in degrees
        self.rotation_range = (-5, 5)

    def forward(
        self,
        img: Union[Image.Image, torch.Tensor],
    ) -> torch.Tensor:

        if isinstance(img, Image.Image):
            img = TF.to_tensor(img)
        assert isinstance(img, torch.Tensor)

        if img.ndim == 3:
            unbatched = True
            assert img.shape[0] == 4, "Image tensor must have shape (4, H, W)"
            img = img.unsqueeze(0)  # Add batch dimension for masks_to_boxes
        elif img.ndim == 4:
            unbatched = False
            assert img.shape[1] == 4, "Image tensor must have shape (N, 4, H, W)"
        else:
            raise ValueError(f"Unsupported torch tensor shape for image: {img.shape}")

        img_centred = self._center_images(img)

        # Change to a fixed scale
        # The model will have to learn how images map to an 'appropriate' scale during training
        # But this means that it should also learn to handle real world inputs with weird scales in the images

        img_scaled = self._scale_images(img_centred)

        # Apply a small random rotation to simulate humans not properly taking an aligned picture of the object
        img_rotated = self._rotate_images(img_scaled)

        if unbatched:
            img_rotated = img_rotated[0]

        return img_rotated

    def _center_images(self, img):
        N, C, H, W = img.shape

        alpha_channel = img[:, 3]
        alpha_channel[alpha_channel < self.alpha_threshold] = 0
        # Get the bounding box of the non-zero region in the alpha channel for each image in the batch
        bbox = self._masks_to_boxes(alpha_channel)

        x1, y1, x2, y2 = bbox.unbind(dim=1)

        # Get bbox center and image center
        box_cx = (x1 + x2) / 2
        box_cy = (y1 + y2) / 2

        img_cx = W / 2
        img_cy = H / 2

        # Shift the image so that the bbox center is at the image center
        tx = img_cx - box_cx
        ty = img_cy - box_cy

        img_list = []
        for i in range(N):
            # torchvision uses (tx, ty) in pixels
            img_t = TF.affine(
                img[i],
                angle=0.0,
                translate=[int(tx[i]), int(ty[i])],
                scale=1.0,
                shear=[0.0, 0.0],
                fill=self.fill_value,
            )
            img_list.append(img_t)

        img_tensor = torch.stack(img_list, dim=0)

        return img_tensor

    def _scale_images(self, img):
        N, C, H, W = img.shape

        alpha_channel = img[:, 3]
        alpha_channel[alpha_channel < self.alpha_threshold] = 0
        # Get the bounding box of the non-zero region in the alpha channel for each image in the batch
        bbox = self._masks_to_boxes(alpha_channel)
        x1, y1, x2, y2 = bbox.unbind(dim=1)

        # rezise such that the bounding box goes to the bounds of the image
        scale_x = W / (x2 - x1)
        scale_y = H / (y2 - y1)
        scale = self.scale_percent * torch.min(scale_x, scale_y)

        img_list = []
        for i in range(N):
            img_s = TF.affine(
                img[i],
                angle=0.0,
                translate=[0, 0],
                scale=scale[i].item(),
                shear=[0.0, 0.0],
                fill=self.fill_value,
            )
            img_list.append(img_s)

        img_tensor = torch.stack(img_list, dim=0)

        return img_tensor

    def _rotate_images(self, img):
        N, C, H, W = img.shape

        img_list = []
        for i in range(N):
            # Sample an angle from the rotation range
            angle = random.uniform(self.rotation_range[0], self.rotation_range[1])

            img_r = TF.affine(
                img[i],
                angle=angle,
                translate=[0, 0],
                scale=1.0,
                shear=[0.0, 0.0],
                fill=self.fill_value,
            )
            img_list.append(img_r)

        img_tensor = torch.stack(img_list, dim=0)

        return img_tensor

    def _masks_to_boxes(self, masks: torch.Tensor) -> torch.Tensor:
        """
        Internal version of torchvision.ops.masks_to_boxes (fixes error when no elements in img)
        """
        N, H, W = masks.shape

        if masks.numel() == 0:
            return torch.zeros((0, 4), device=masks.device, dtype=torch.float)

        n = masks.shape[0]

        bounding_boxes = torch.zeros((n, 4), device=masks.device, dtype=torch.float)

        for index, mask in enumerate(masks):
            y, x = torch.where(mask != 0)

            if x.numel() == 0 or y.numel() == 0:
                # If there are no non-zero pixels, return a image size bbox
                bounding_boxes[index, 0] = 0
                bounding_boxes[index, 1] = 0
                bounding_boxes[index, 2] = W
                bounding_boxes[index, 3] = H
            else:
                bounding_boxes[index, 0] = torch.min(x)
                bounding_boxes[index, 1] = torch.min(y)
                bounding_boxes[index, 2] = torch.max(x)
                bounding_boxes[index, 3] = torch.max(y)

        return bounding_boxes


class BackgroundAlphaBlending(torch.nn.Module):
    def __init__(
        self,
        background_dataset: Sequence,
        image_size: int | Tuple[int, int],
        random_crop: bool = True,
        same_image_probability: float = 0.5,
        load_in_memory: bool = False,
    ):
        super().__init__()
        assert 0.0 <= same_image_probability <= 1.0
        self.same_image_probability = same_image_probability

        # Use torchvision.transforms.v2.Resize for resizing as it supports batched
        # torch tensors and is faster
        self.resize_transform = Resize(size=to_2tuple(image_size))

        self.num_random_backgrounds = len(background_dataset)  # Sequence guarantees __len__

        self.load_in_memory = load_in_memory
        self.background_dataset = background_dataset

        if random_crop:
            self.random_resize_transform = RandomResizedCrop(
                size=to_2tuple(image_size), scale=(0.5, 1.0)
            )
        else:
            self.random_resize_transform = None

        if self.load_in_memory:
            self.processed_background_dataset = torch.stack([
                TF.to_tensor(self.resize_transform(self.obtain_background(idx=idx)))
                for idx in range(self.num_random_backgrounds)
            ])

    def forward(
        self,
        img: Union[Image.Image, torch.Tensor],
    ):
        if isinstance(img, Image.Image):
            bg_idx = random.randint(0, self.num_random_backgrounds - 1)
            bg = self.obtain_background(idx=bg_idx)
            return self._process_image(img=img, bg=bg)
        elif isinstance(img, torch.Tensor):
            if img.ndim == 3:
                bg = self.obtain_background_torch(
                    idx=random.randint(0, self.num_random_backgrounds - 1)
                )
            elif img.ndim == 4:
                if random.random() < self.same_image_probability:
                    # Use the same background for all images in the batch
                    transform = True if self.random_resize_transform is None else False
                    bg = self.obtain_background_torch(
                        idx=random.randint(0, len(self.background_dataset) - 1),
                        transform=transform,
                    )
                    if transform:
                        # The background is already transformed, so we need to repeat it
                        bg = repeat(bg, "... -> num_images ...", num_images=img.shape[0])
                    else:
                        # Do the transformations independently for each image in the batch
                        assert self.random_resize_transform is not None
                        bg = torch.stack(
                            [self.random_resize_transform(bg) for _ in range(img.shape[0])]
                        )
                else:
                    bg = self.obtain_background_torch(
                        idx=torch.randint(0, len(self.background_dataset), (img.shape[0],))
                    )
            else:
                raise ValueError(f"Unsupported torch tensor shape for image: {img.shape}")
            return self._process_image(img=img, bg=bg)
        else:
            raise NotImplementedError(f"Unsupported image type: {type(img)}")

    def obtain_background(self, idx):
        bg = self.background_dataset[idx]
        if isinstance(bg, (tuple, list)):
            bg = bg[0]
        return bg

    def obtain_background_torch(self, idx, transform=True) -> torch.Tensor:
        if self.load_in_memory:
            bg = self.processed_background_dataset[idx]
        else:
            if isinstance(idx, torch.Tensor):
                bg = torch.stack(
                    # Obtain each background without transformation first
                    [self.obtain_background_torch(i, transform=False) for i in idx],
                    dim=0,
                )
            else:
                bg = self.obtain_background(idx=idx)
                if not isinstance(bg, torch.Tensor):
                    bg = TF.to_tensor(bg)

        if transform:
            if self.random_resize_transform is not None:
                bg = self.random_resize_transform(bg)
            else:
                bg = self.resize_transform(bg)
        return bg

    def _process_image(self, img, bg):
        if isinstance(img, Image.Image):
            if isinstance(bg, np.ndarray):
                bg = Image.fromarray(bg)
            elif isinstance(bg, torch.Tensor):
                bg = TF.to_pil_image(bg)
            elif not isinstance(bg, Image.Image):
                raise NotImplementedError(f"Unsupported background type: {type(bg)}")

            if bg.mode != "RGBA":
                bg = bg.convert("RGBA")
            img = Image.alpha_composite(bg, img)
            return img.convert("RGB")
        elif isinstance(img, torch.Tensor):
            assert isinstance(
                bg, torch.Tensor
            ), "Background must be a torch tensor if image is a torch tensor"
            img = self.resize_transform(img)
            if img.ndim == 3:
                assert img.shape[0] == 4, "Image tensor must have 4 channels (RGBA)"
                assert bg.ndim == 3
                assert bg.shape[0] == 3, "Background tensor must have 3 channels (RGB)"
                rgb = img[:3]
                alpha = img[-1]
            elif img.ndim == 4:
                assert img.shape[1] == 4, "Image tensor must have 4 channels (RGBA)"
                assert bg.ndim == 4
                assert bg.shape[1] == 3, "Background tensor must have 3 channels (RGB)"
                rgb = img[:, :3]
                # We need to use -1: to keep the dimensions
                alpha = img[:, -1:]
            else:
                raise ValueError(f"Unsupported torch tensor shape for image: {img.shape}")
            return rgb * alpha + (1 - alpha) * bg
        else:
            raise NotImplementedError(f"Unsupported image type: {type(img)}")


class AbstractTransform(ABC):

    @abstractmethod
    def preprocess(self, sample):
        raise NotImplementedError

    @abstractmethod
    def augment(
        self,
        v,
        params,
        rand_aug_idx: Optional[int] = None,
    ):
        raise NotImplementedError

    @abstractmethod
    def postprocess(self, v, *args, **kwargs) -> torch.Tensor | None:
        raise NotImplementedError


class ImageTransform(AbstractTransform):

    @staticmethod
    def pil_loader(path: str) -> Image.Image:
        img = Image.open(path)
        return img

    @staticmethod
    def image_hflip(img: Image.Image, flip: bool):
        """Crop and resize an image

        :param img: Image to crop and resize
        :param flip: Whether to flip the image
        :return: Flipped image (if flip = True)
        """
        if flip:
            return TF.hflip(img)  # type: ignore
        return img

    @staticmethod
    def image_crop_and_resize(
        img: Image.Image, crop_coords: Tuple, target_size: Tuple, resample_mode: str | None = None
    ):
        """Crop and resize an image

        :param img: Image to crop and resize
        :param crop_coords: Coordinates of the crop (top, left, h, w)
        :param target_size: Coordinates of the resize (height, width)
        :return: Cropped and resized image
        """

        top, left, h, w = crop_coords
        resize_height, resize_width = target_size
        img = TF.crop(img, top, left, h, w)  # type: ignore
        img = img.resize(
            (resize_width, resize_height), resample=get_pil_resample_mode(resample_mode)
        )
        return img


class RGBTransform(ImageTransform):

    def __init__(
        self,
        imagenet_default_mean_and_std: bool = True,
        use_random_background: bool = False,
        background_dataset: DictConfig | None = None,
        image_size: Optional[Tuple[int, int] | int] = None,
        center_wrt_bbox: bool = False,
        transform_colour: bool = False,
        force_single_view: bool = False,
        **kwargs,
    ):
        self.force_single_view = force_single_view

        if imagenet_default_mean_and_std:
            self.rgb_mean = list(IMAGENET_DEFAULT_MEAN)
            self.rgb_std = list(IMAGENET_DEFAULT_STD)
        else:
            self.rgb_mean = list(IMAGENET_INCEPTION_MEAN)
            self.rgb_std = list(IMAGENET_INCEPTION_STD)

        self.color_jitter = ColorJitterParams(0.4, 0.4, 0.4, 0.0)
        self.random_3d_rotation = Random3DRotationParams()

        # We either want to
        # 1. Leave an input as is or
        # 2. Center the image w.r.t. its 2d bbox and scale to a fixed size

        preprocess_transforms = []

        logger.info(
            f"Centering with respect to bbox: {center_wrt_bbox}, using random background: {use_random_background}, transform colour: {transform_colour}"
        )

        # Center first
        if center_wrt_bbox:
            # Center the image with respect to the 2D bounding box of the object to make real world inputs more similar to the object-centric training data
            preprocess_transforms.append(CenterWRT2DBBoxTransform())

        if transform_colour:
            preprocess_transforms.append(self.color_jitter)

        self.use_random_background = use_random_background
        if self.use_random_background:
            assert background_dataset is not None
            assert (
                image_size is not None
            ), "Image size must be specified if using background dataset augmentations"
            try:
                preprocess_transforms.append(
                    BackgroundAlphaBlending(
                        background_dataset=instantiate(background_dataset),
                        image_size=image_size,
                        **kwargs,
                    )
                )
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"Failed to instantiate background dataset for RGBTransform with error {e}. "
                    "If using a torchvision dataset, this could be due to missing files and "
                    "in some cases solved by adding `download: true` to the background dataset "
                    "configuration."
                )
        else:
            # Do alpha merging first to avoid resizing artifacts affecting the alpha channel
            # Use a black or white background
            preprocess_transforms.append(AlphaMerging([0.0, 1.0]))
            if image_size is not None:
                # Use torchvision.transforms.v2.Resize for resizing as it supports batched
                # torch tensors and is faster
                preprocess_transforms.append(Resize(image_size))

        self.preprocess_transform = Compose(preprocess_transforms)

    def preprocess(self, sample):
        if isinstance(sample, (Image.Image, torch.Tensor)):
            if isinstance(sample, Image.Image):
                sample = TF.to_tensor(sample)
            if isinstance(sample, torch.Tensor) and sample.ndim == 3 and self.force_single_view:
                # ``multi_img`` modalities keep a leading view dimension even when only one
                # view is requested.  This also makes single-image PNG samples consistent with
                # the batched numpy path below.
                sample = sample.unsqueeze(0)
            if isinstance(sample, torch.Tensor) and sample.ndim == 4:
                # Sample a random view
                if self.force_single_view:
                    sample_idx = torch.randint(0, sample.shape[0], (1,))
                    sample = sample[sample_idx : sample_idx + 1]

            output = self.preprocess_transform(sample)
        elif isinstance(sample, np.ndarray):
            # Process numpy arrays as tensors to speed up batch processing
            if sample.ndim == 3:
                img_tensor = TF.to_tensor(sample)
            elif sample.ndim == 4:
                if self.force_single_view:
                    sample_idx = torch.randint(0, sample.shape[0], (1,))
                    sample = sample[sample_idx : sample_idx + 1]
                img_tensor = torch.stack([TF.to_tensor(sample[i]) for i in range(sample.shape[0])])
            else:
                raise NotImplementedError(
                    f"Unsupported numpy array shape for image: {sample.shape}"
                )
            output = self.preprocess_transform(img_tensor)
        else:
            raise NotImplementedError(f"Unsupported image type: {type(sample)}")
        return output

    def augment(
        self,
        v,
        params,
        rand_aug_idx: Optional[int] = None,
    ):
        v = self.color_jitter(v, params)
        v = self.random_3d_rotation(v, params)
        return v

    def postprocess(self, sample):
        if isinstance(sample, (Image.Image, torch.Tensor)):
            return self._postprocess_image(sample)
        elif isinstance(sample, list):
            # Batch of images
            return torch.stack([self._postprocess_image(img) for img in sample], dim=0)
        else:
            raise NotImplementedError(f"Unsupported image type: {type(sample)}")

    def _postprocess_image(self, sample):
        if not isinstance(sample, torch.Tensor):
            sample = TF.to_tensor(sample)
        return TF.normalize(sample, mean=self.rgb_mean, std=self.rgb_std)


class IdentityTransform(AbstractTransform):

    def preprocess(self, sample):
        return sample

    def augment(self, v, *args, **kwargs):
        return v

    def postprocess(self, sample):
        if isinstance(sample, np.ndarray):
            return torch.tensor(sample)
        return sample


class TokTransform(AbstractTransform):

    def __init__(self):
        pass

    def preprocess(self, sample):
        return sample

    def augment(
        self,
        v,
        params,
        rand_aug_idx: Optional[int] = None,
    ):
        if rand_aug_idx is None:
            raise ValueError(
                "Crop settings / augmentation index are missing but a "
                "pre-tokenized modality is being used"
            )
        v = torch.tensor(v[rand_aug_idx])
        return v

    def postprocess(self, sample):
        return torch.as_tensor(sample)


class CaptionTransform(AbstractTransform):

    def __init__(self, aligned_captions=True, no_aug=False, multiple_captions=False):
        self.aligned_captions = aligned_captions
        self.no_aug = no_aug
        self.multiple_captions = multiple_captions

        self.default_keys = ["caption"]

    def preprocess(self, sample):
        # We want the captions here to be separate from standard augmentations, as they
        # are aligned to the objects, but different forms to sample from

        # For now just randomly sample one of the options if there are multiple captions
        sample_keys = []
        if isinstance(sample, dict) and self.multiple_captions:
            sample_keys += self.default_keys
            # For now keep all the marvel keys if they are present
            # We can filter them per modality later in masking
            if "has_marvel" in sample:
                has_marvel = sample.pop("has_marvel")
                if int(has_marvel) == 1:
                    sample_keys += [k for k in sample.keys() if "marvel" in k]

            sample = {k: sample[k] for k in sample_keys}

        return sample

    def augment(
        self,
        v,
        params,
        rand_aug_idx: Optional[int] = None,
    ):

        if isinstance(v, list) or isinstance(v, tuple):
            if self.aligned_captions:
                v = v[0] if rand_aug_idx is None else v[rand_aug_idx]
            else:
                v = random.choice(v) if not self.no_aug else v[0]

        if isinstance(v, dict):
            # If each caption is saved as a dict, extract the string
            v = v["caption"]
        assert isinstance(v, str)

        return v

    def postprocess(self, sample):
        return sample


class CaptionEmbTransform(AbstractTransform):

    def __init__(self, aligned_captions=True, no_aug=False):
        self.aligned_captions = aligned_captions
        self.no_aug = no_aug

    def preprocess(self, sample):
        return sample

    def augment(
        self,
        v,
        params,
        rand_aug_idx: Optional[int] = None,
    ):
        return v

    def postprocess(self, sample):
        return torch.tensor(sample)


class MetadataTextTransform(AbstractTransform):

    def __init__(self, aligned_captions=True, no_aug=False, multiple_captions=False):
        self.aligned_captions = aligned_captions
        self.no_aug = no_aug
        self.multiple_captions = multiple_captions

        self.default_keys = [
            "human_name",
            "human_tags",
            "human_description",
            "name_and_components",
            "shape_and_geometry",
            "texture_and_materials",
            "colors",
            "contextual_environment",
        ]

    def preprocess(self, sample):
        # Filter to only keep the metadata types that we want
        if isinstance(sample, dict) and self.multiple_captions:
            sample = {k: sample[k] for k in self.default_keys if k in sample.keys()}

        if not sample:
            return ""
        else:
            return sample

    def augment(
        self,
        v,
        params,
        rand_aug_idx: Optional[int] = None,
    ):

        return v

    def postprocess(self, sample):
        return sample


class BboxTransform(AbstractTransform):
    def __init__(self, coord_bins=1000):
        self.coord_bins = coord_bins
        logger.info(f"Initialized BboxTransform with coord_bins={coord_bins}")

    def preprocess(self, sample):
        return sample

    def augment(
        self,
        v,
        params,
        rand_aug_idx: Optional[int] = None,
    ):
        return v

    def _discretize_bbox(self, bbox_str: str) -> str:
        """
        Convert a string of six floats into a string of six vX=bin_index entries.
        Example input:  "-0.7677 -0.5597 -0.3119 0.7677 0.5597 0.3119"
        Example output: "v0=116v1=220v2=344v3=767v4=780v5=844"
        (assuming coord_bins=1000, coordinates in [-1,1])
        """
        parts = bbox_str.strip().split()
        if len(parts) != 6:
            parts = ["0.0"] * 6  # Default to a centered bbox if the input is malformed
        coords = [float(p) for p in parts]

        bins = self.coord_bins
        # Map from [-1, 1] to [0, bins-1]
        bin_indices = []
        for i, c in enumerate(coords):
            # Map from [-1,1] to [0, bins-1]
            idx = int(round((c + 1) / 2.0 * (bins - 1)))
            idx = max(0, min(bins - 1, idx))
            bin_indices.append(idx)

        # String formatting
        output = "".join([f"v{i}={idx}" for i, idx in enumerate(bin_indices)])
        return output

    def postprocess(self, sample):
        result = self._discretize_bbox(sample)
        return result


class UnifiedDataTransform(object):
    def __init__(
        self,
        transforms_dict,
        resample_mode: Optional[str] = None,
        **kwargs,
    ):
        """Unified data augmentation for FourM

        Args:
            transforms_dict (dict): Dict of transforms for each modality
            resample_mode (str, optional): Resampling mode for PIL images
                (default: None -> uses default resampling mode for data type)
                One out of ["bilinear", "bicubic", "nearest", None].
        """

        self.transforms_dict = transforms_dict
        self.resample_mode = resample_mode

    def unified_augment(self, mod_dict, augmentation_settings):
        """Apply the augmenter to all modalities where it is applicable

        Args:
            mod_dict (dict): Dict of modalities
            augmentation_settings (dict): Augmentation settings

        Returns:
            dict: Transformed dict of modalities
        """

        rand_aug_idx = np.random.randint(len(augmentation_settings))
        params = augmentation_settings[rand_aug_idx]

        mod_dict = {
            k: (
                self.transforms_dict[get_transform_key(k)].augment(
                    v=v, params=params, rand_aug_idx=rand_aug_idx
                )
            )
            for k, v in mod_dict.items()
        }

        return mod_dict

    def __call__(self, mod_dict):
        """Apply the augmentation to a dict of modalities
        (both image based and sequence based modalities)

        Args:
            mod_dict (dict): Dict of modalities

        Returns:
            dict: Transformed dict of modalities
        """
        augmentation_settings = mod_dict.pop("augmentation_settings", None)

        mod_dict = {
            k: get_transform(k, self.transforms_dict).preprocess(v) for k, v in mod_dict.items()
        }

        if augmentation_settings is not None:
            mod_dict = self.unified_augment(mod_dict, augmentation_settings)

        mod_dict = {
            k: get_transform(k, self.transforms_dict).postprocess(v) for k, v in mod_dict.items()
        }

        return mod_dict

    def __repr__(self):
        repr = "(UnifiedDataAugmentation,\n"
        repr += ")"
        return repr
