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
Dataset providing image and Plucker rays to the image tokenizer.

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

import io
import json
import os
import random
import tarfile
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from loguru import logger
from PIL import Image
from pydantic import ConfigDict
from scipy.spatial.transform import Rotation
from torchvision import transforms
from torchvision.transforms.functional import crop
from tqdm import tqdm

from omnidimm.data.dataset import GSODataset, ObjaverseDataset, OmniObject3DDataset, SpecificDataset
from omnidimm.data.utils import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    denormalize,
    tensor_to_images,
)
from omnidimm.tokenizers.nn.rays import Rays, compute_ndc_coordinates
from omnidimm.utils.distributed import is_main_process
from omnidimm.utils.misc import MAX_UINT8, LRUCacheDict

IMAGE_DATASET_METADATA: dict[str, list[str]] = {}


class PosedImage(ConfigDict):
    images: torch.Tensor
    rays: torch.Tensor
    path: str
    alphas: torch.Tensor


class AlphaMerging(torch.nn.Module):
    def __init__(self, background: Union[float, list] = 1.0):
        super().__init__()
        self.background = background

    def forward(self, img: Union[Image.Image, torch.Tensor]):
        if isinstance(self.background, list):
            # Sample a different background for each image in the batch
            background_instance = random.sample(self.background, 1)[0]
        else:
            background_instance = self.background

        if isinstance(img, Image.Image):
            if img.mode == "RGBA":
                background = int(background_instance * MAX_UINT8)
                bg = Image.new(
                    mode="RGBA",
                    size=img.size,
                    color=(background, background, background, MAX_UINT8),  # type: ignore
                )
                img = Image.alpha_composite(bg, img)
                return img.convert("RGB")
            else:
                return img.convert("RGB")
        else:
            # We are dealing with tensors after ToTensor has been applied, meaning
            # values are in [0, 1] and shape is C H W or B C H W
            if img.ndim == 3:
                # Assume shape C H W
                if img.shape[0] == 3 or img.shape[0] == 1:
                    return img
                elif img.shape[0] == 4:
                    rgb = img[:3]
                    alpha = img[-1]
                    return rgb * alpha + (1 - alpha) * background_instance
                else:
                    raise ValueError(f"Image with {img.shape[0]} channels unsupported")
            elif img.ndim == 4:
                # Assume shape B C H W
                if img.shape[1] == 3 or img.shape[1] == 1:
                    return img
                elif img.shape[1] == 4:
                    rgb = img[:, :3]
                    # We need to use -1: to keep the dimensions
                    alpha = img[:, -1:]
                    return rgb * alpha + (1 - alpha) * background_instance
                else:
                    raise ValueError(f"Image with {img.shape[1]} channels unsupported")
            else:
                raise ValueError(f"Image with {img.ndim} dimensions unsupported")


class BlenderImageDataset(SpecificDataset):
    extensions = {"rgb": ".png", "depth": ".exr", "normals": ".exr", "alpha": ".exr"}
    normalization_mean = [0.5, 0.5, 0.5]
    normalization_std = [0.5, 0.5, 0.5]

    def __init__(
        self,
        renders_path: Optional[str],
        partition: str,
        patch_size: int,
        append_ndc: bool,
        modality: str = "rgb",
        use_half_pix: bool = True,
        square_bbox_padding: float = 0.0,
        use_plucker: bool = True,
        image_size: Optional[int] = None,
        jitter_scale: Optional[Tuple[float, float]] = None,
        jitter_trans: Optional[Tuple[float, float]] = None,
        hflip: Optional[float] = None,
        min_crop_scale: Optional[float] = None,
        fast_indexing: bool = True,
        normalize: bool = True,
        concat_views: bool = True,
        cache: Optional[str] = None,
        imagenet_default_mean_and_std: bool = False,
        dummy_return: bool = False,
        use_image_metadata_global: bool = True,
        num_renders: int = 20,
        **kwargs,
    ):
        super().__init__(partition=partition, **kwargs)

        global IMAGE_DATASET_METADATA

        # Consider that partitions are train + some other partition (named val, test, or whatever)
        # Use train and val to be consistent with render subfolders
        self.partition = partition if partition == "train" else "val"

        self.modality = modality
        self.image_ds_key = f"{self.ds_key}_{self.modality}"

        self.use_image_metadata_global = use_image_metadata_global

        self.image_size = image_size
        self.use_half_pix = use_half_pix
        self.patch_size = patch_size

        if imagenet_default_mean_and_std:
            self.normalization_mean = IMAGENET_DEFAULT_MEAN
            self.normalization_std = IMAGENET_DEFAULT_STD

        if self.image_size:
            self.num_patches = self.image_size // self.patch_size

        self.append_ndc = append_ndc
        self.use_plucker = use_plucker

        self.concat_views = concat_views

        self.square_bbox_padding = square_bbox_padding
        if self.apply_augmentation:
            self.jitter_scale = jitter_scale
            self.jitter_trans = jitter_trans

        # Assume that from renders path we have sub_dir/ and inside tar.gz files
        # Inside of the tar files, we have a ./train/ and a ./val/ folder as well as
        # JSON files with the transforms for each subset

        # Renders is a either a list of lists of tuples if concat_views=True or a
        # list of tuples otherwise
        # In both cases, the tuples consists of (path to tar file, path inside tar)
        self.renders_path = renders_path

        self.renders = None
        if self.renders_path is not None:
            if (
                not self.use_image_metadata_global
                or self.image_ds_key not in IMAGE_DATASET_METADATA
            ):
                self.renders = []
                for glb_path in tqdm(
                    self.paths, desc="Traversing renders", disable=not is_main_process()
                ):
                    # Use as string, not PosixPath
                    folder_uid = self.path_to_folder_uid[glb_path]
                    assert isinstance(folder_uid, str)

                    glb_path = str(glb_path)
                    *_, sub_dir, raw_file = glb_path.split(os.path.sep)
                    uid = folder_uid.split(os.path.sep)[-1]
                    tar_file = os.path.join(self.renders_path, sub_dir, uid + ".tar.gz")
                    if not self.debug or os.path.isfile(tar_file):
                        list_of_tuples = self.index_tar_file(
                            tar_file=tar_file,
                            glb_path=glb_path,
                            fast_indexing=fast_indexing,
                            fast_indexing_num_renders=num_renders,
                        )
                        if self.concat_views:
                            self.renders.append(list_of_tuples)
                        else:
                            self.renders.extend(list_of_tuples)
                    else:
                        logger.warning(
                            f"Sample in {sub_dir}/{raw_file} has no renders in {tar_file}"
                        )

                IMAGE_DATASET_METADATA[self.image_ds_key] = self.renders
            else:
                self.renders = IMAGE_DATASET_METADATA[self.image_ds_key]
                logger.info(
                    "Using global image metadata for ObjaverseImageDataset with "
                    f"key {self.image_ds_key}."
                )

        # Consider that the transforms in the dataset use the Nerfstudio convention, where
        # +X is right, +Y is up, and +Z is pointing back and away from
        # the camera (https://docs.nerf.studio/quickstart/data_conventions.html),
        # while in Pytorch3D, +X is left, +Y is up, and +Z is pointing towards the camera.
        # The NDC operations are performed using the same convention
        # (https://pytorch3d.org/docs/cameras). Hence, apply 180 degree rotation along y
        self.extra_rotation = torch.from_numpy(
            Rotation.from_euler("y", 180, degrees=True).as_matrix()
        ).float()

        # Used in __getitem__
        # Set max size to avoid memory issues
        self.camera_transforms = LRUCacheDict(max_size=1000)

        if cache is not None:
            self.temp_dir = os.path.join(cache, self.modality)
            os.makedirs(self.temp_dir, exist_ok=True)
            logger.info(f"Using cache directory {self.temp_dir}")
        else:
            self.temp_dir = None

        transform_list = [
            transforms.ToTensor(),
            AlphaMerging(),
        ]

        need_resize = True if self.image_size is not None else False
        if self.apply_augmentation:
            if hflip is not None:
                assert 0 <= hflip <= 1, "Horizontal flip probability must be between 0 and 1"
                transform_list.append(transforms.RandomHorizontalFlip(p=hflip))
                logger.warning(
                    "Horizontal flip is applied to the images, which will result in non-coherent "
                    "cameras in case Plucker rays are used."
                )
            if min_crop_scale is not None and need_resize:
                need_resize = False
                transform_list.append(
                    transforms.RandomResizedCrop(
                        self.image_size,
                        scale=(min_crop_scale, 1.0),
                        antialias=True,
                    )
                )
                logger.warning(
                    "Random resized crop is applied to the images, which will result in "
                    "non-coherent cameras in case Plucker rays are used. Consider doing an "
                    "equivalent operation using jitter_scale and jitter_trans."
                )

        if self.renders is not None:
            logger.info(
                f"Found {sum(len(renders) for renders in self.renders):_} renders "
                f"in {len(self.renders):_} samples of partition {self.partition}"
            )

        if need_resize:
            transform_list.append(transforms.Resize(self.image_size, antialias=True))

        self.normalize = normalize
        if normalize:
            transform_list.append(
                transforms.Normalize(self.normalization_mean, self.normalization_std)
            )

        self.transform = transforms.Compose(transform_list)

        self.dummy_return = dummy_return
        if self.dummy_return:
            logger.warning("Dummy return enabled")

    def index_tar_file(
        self,
        tar_file,
        glb_path,
        fast_indexing,
        fast_indexing_num_renders=20,
        fast_indexing_skip=5,
    ):
        if fast_indexing:
            # Assume there are fast_indexing_num_renders many renders
            # Assume that the partitions are train and val, and all multiples of
            # fast_indexing_skip are assigned to val while others are assigned to train
            renders = []
            for i in range(0, fast_indexing_num_renders):
                if i % fast_indexing_skip == 0:
                    renders.append((
                        tar_file,
                        os.path.join(
                            ".",
                            self.modality,
                            "val",
                            f"{i:04d}" + self.extensions[self.modality],
                        ),
                        str(glb_path),
                    ))
                else:
                    renders.append((
                        tar_file,
                        os.path.join(
                            ".",
                            self.modality,
                            "train",
                            f"{i:04d}" + self.extensions[self.modality],
                        ),
                        str(glb_path),
                    ))

            return renders
        else:
            # The considered renders should have the suffix ./self.modality/
            # with any partition name
            with tarfile.open(tar_file) as tar:
                return [
                    (tar_file, render, str(glb_path))
                    for render in tar.getnames()
                    if f"/{self.modality}/" in render
                ]

    def __len__(self):
        return len(self.renders) if self.renders is not None else 0

    def __getitem__(self, index: int, **kwargs) -> PosedImage:
        """Return all renders (including train and test views) of a given object.

        Args:
            index: Integer between 0 and length of the dataset -1 indicating a given sample.

        Returns:
            PosedImage object with images, rays, and path.
        """
        if self.concat_views:
            return self.get_all_views(index, **kwargs)
        else:
            return self.get_view(index, **kwargs)

    def get_camera_transform(
        self, tar: tarfile.TarFile, path_to_tar: str, partition: Optional[str] = None
    ):
        if path_to_tar not in self.camera_transforms:
            self.camera_transforms[path_to_tar] = {}

        partition = partition if partition is not None else self.partition
        if partition not in self.camera_transforms[path_to_tar]:
            compressed_transforms = tar.extractfile(f"./transforms_{partition}.json")
            assert (
                compressed_transforms is not None
            ), f"No transforms for {partition} found in {path_to_tar}"
            self.camera_transforms[path_to_tar][partition] = json.loads(
                compressed_transforms.read()
            )
        return self.camera_transforms[path_to_tar][partition]

    def get_camera_transform_from_cache(
        self, path_to_cache: str, path_to_tar: str, partition: Optional[str] = None
    ):
        partition = partition if partition is not None else self.partition
        transform_file = os.path.join(path_to_cache, f"transforms_{partition}.json")
        if not os.path.isfile(transform_file):
            with tarfile.open(path_to_tar) as tar:
                compressed_transforms = tar.extractfile(f"./transforms_{partition}.json")
                assert (
                    compressed_transforms is not None
                ), f"No transforms for {self.partition} found in {path_to_tar}"
                camera_transform = json.loads(compressed_transforms.read())
        else:
            with open(os.path.join(path_to_cache, f"./transforms_{partition}.json"), "r") as f:
                camera_transform = json.load(f)
        return camera_transform

    def get_path_to_cache_and_image_file(
        self, path_to_tar: str, path_in_tar: str
    ) -> Tuple[str, str]:
        assert self.temp_dir is not None, "Cache directory not set"
        assert self.renders_path is not None, "Renders path not set"
        path_to_cache = path_to_tar.replace(self.renders_path, self.temp_dir).split(".tar.gz")[0]
        if not os.path.exists(path_to_cache):
            os.makedirs(os.path.dirname(path_to_cache), exist_ok=True)
            with tarfile.open(path_to_tar) as tar:
                # Extract all files to the cache directory
                # The extractall method can fail due to several reasons, so we extract
                # the relevant files individually
                for member in tar.getmembers():
                    if self.modality in member.name or "transforms" in member.name:
                        tar.extract(member, path_to_cache)

        # path_in_tar is relative to the tar file and starts with "./" which needs to be removed
        image_file = os.path.join(path_to_cache, path_in_tar.split("./")[1])
        if not os.path.isfile(image_file) or os.path.getsize(image_file) == 0:
            with tarfile.open(path_to_tar) as tar:
                contents = tar.getnames()
                if path_in_tar not in contents:
                    logger.error(f"No render {path_in_tar} found in {path_to_tar}")
                else:
                    logger.warning(
                        f"Render {path_in_tar} found in {path_to_tar} was not cached even though "
                        f"{path_to_cache} exists. Extracting it individually"
                    )
                    tar.extract(path_in_tar, path_to_cache)
            if not os.path.isfile(image_file):
                logger.critical(f"Extracted file {path_in_tar} not found in {image_file}")
        return path_to_cache, image_file

    def get_image_and_rays(
        self, tar: tarfile.TarFile, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        compressed_render = tar.extractfile(path_in_tar)
        assert compressed_render is not None, f"No render {path_in_tar} found in {path_to_tar}"
        image = Image.open(io.BytesIO(compressed_render.read()))

        partition = path_in_tar.split(os.path.sep)[-2]
        image, rays_tensor, alpha = self._transform_image_and_get_rays(
            image=image,
            camera_transform=self.get_camera_transform(tar, path_to_tar, partition),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )
        return image, rays_tensor, alpha

    def get_image_and_rays_from_cache(
        self, path_to_tar: str, path_in_tar: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path_to_cache, image_file = self.get_path_to_cache_and_image_file(
            path_to_tar=path_to_tar, path_in_tar=path_in_tar
        )
        image = Image.open(image_file)

        partition = path_in_tar.split(os.path.sep)[-2]
        image, rays_tensor, alpha = self._transform_image_and_get_rays(
            image=image,
            camera_transform=self.get_camera_transform_from_cache(
                path_to_cache=path_to_cache, path_to_tar=path_to_tar, partition=partition
            ),
            path_to_tar=path_to_tar,
            path_in_tar=path_in_tar,
        )
        return image, rays_tensor, alpha

    def get_cam_transform_for_views(self, index: int) -> Dict:
        assert self.renders is not None
        path_to_tar, path_in_tar, _ = self.renders[index][0]  # First render should have transform
        partition = "all"  # Use "all" to get the transform for all views
        if self.temp_dir is not None:
            path_to_cache, _ = self.get_path_to_cache_and_image_file(
                path_to_tar=path_to_tar, path_in_tar=path_in_tar
            )
            camera_transform = self.get_camera_transform_from_cache(
                path_to_cache=path_to_cache, path_to_tar=path_to_tar, partition=partition
            )
        else:
            with tarfile.open(path_to_tar) as tar:
                camera_transform = self.get_camera_transform(tar, path_to_tar, partition)
        return camera_transform

    def get_view(self, index: int) -> PosedImage:
        assert self.renders is not None
        path_to_tar, path_in_tar, path_to_raw = self.renders[index]

        if self.dummy_return:
            return PosedImage(
                images=torch.zeros(1), rays=torch.zeros(1), path=path_to_raw, alphas=torch.zeros(1)
            )
        if self.temp_dir is not None:
            image, rays_tensor, alpha = self.get_image_and_rays_from_cache(
                path_to_tar=path_to_tar, path_in_tar=path_in_tar
            )
        else:
            with tarfile.open(path_to_tar) as tar:
                image, rays_tensor, alpha = self.get_image_and_rays(
                    tar=tar, path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )
        return PosedImage(images=image, rays=rays_tensor, path=path_to_raw, alphas=alpha)

    def get_specific_view_number(self, index: int, view_number: int) -> PosedImage:
        assert self.renders is not None
        path_to_tar, path_in_tar, path_to_raw = self.renders[index][view_number]

        if self.dummy_return:
            return PosedImage(
                images=torch.zeros(1), rays=torch.zeros(1), path=path_to_raw, alphas=torch.zeros(1)
            )
        if self.temp_dir is not None:
            image, rays_tensor, alpha = self.get_image_and_rays_from_cache(
                path_to_tar=path_to_tar, path_in_tar=path_in_tar
            )
        else:
            with tarfile.open(path_to_tar) as tar:
                image, rays_tensor, alpha = self.get_image_and_rays(
                    tar=tar, path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )
        return PosedImage(images=image, rays=rays_tensor, path=path_to_raw, alphas=alpha)

    def get_all_views(self, index: int) -> PosedImage:
        images = []
        rays = []
        alphas = []

        path = None
        tar = None
        global_path_to_tar = None

        assert self.renders is not None
        for renders in self.renders[index]:
            path_to_tar, path_in_tar, path_to_raw = renders

            if path is None:
                path = path_to_raw
            else:
                assert (
                    path == path_to_raw
                ), f"Sample in {path_in_tar}/{path_in_tar} has inconsistent path to raw object."

            if self.dummy_return:
                return PosedImage(
                    images=torch.zeros(1), rays=torch.zeros(1), path=path, alphas=torch.zeros(1)
                )

            if self.temp_dir is not None:
                image, rays_tensor, alpha = self.get_image_and_rays_from_cache(
                    path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )
            else:
                if tar is None:
                    global_path_to_tar = path_to_tar
                    tar = tarfile.open(path_to_tar)
                else:
                    assert global_path_to_tar == path_to_tar

                image, rays_tensor, alpha = self.get_image_and_rays(
                    tar=tar, path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )

            images.append(image)
            rays.append(rays_tensor)
            alphas.append(alpha)

        if tar is not None:
            tar.close()

        assert path is not None
        return PosedImage(
            images=torch.stack(images),
            rays=torch.stack(rays),
            path=path,
            alphas=torch.stack(alphas),
        )

    def torch_to_pil(self, img: torch.Tensor):
        if self.normalize:
            img = denormalize(img, mean=self.normalization_mean, std=self.normalization_std)
        return (MAX_UINT8 * tensor_to_images(img.clamp(0, 1))).astype(np.uint8)

    def _crop_image(self, image, bbox):
        image_crop = crop(
            image,
            top=bbox[1],
            left=bbox[0],
            height=bbox[3] - bbox[1],
            width=bbox[2] - bbox[0],
        )
        return image_crop

    def _transform_image_and_get_rays(
        self,
        image: Union[np.ndarray, Image.Image],
        camera_transform: Dict,
        path_to_tar: str,
        path_in_tar: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current_transform = [
            frame for frame in camera_transform["frames"] if frame["file_path"] in path_in_tar
        ]
        assert (
            len(current_transform) == 1
        ), f"{len(current_transform)} found for {path_in_tar} in {path_to_tar}"
        c2w_matrix_nerfstudio = torch.tensor(current_transform[0]["transform_matrix"])

        # Determine crop, Resnet wants square images
        # TODO: Should we add bbox annotations as in RayDiffusion?
        if isinstance(image, Image.Image):
            width, height = image.width, image.height
        elif isinstance(image, np.ndarray):
            height, width = image.shape[:2]
        else:
            raise ValueError(f"Image type {type(image)} not supported")

        bbox_init = [0, 0, width, height]
        bbox = self.square_bbox(np.array(bbox_init))
        if (
            self.apply_augmentation
            and self.jitter_scale is not None
            and self.jitter_trans is not None
        ):
            bbox = self.jitter_bbox(
                bbox,
            )
        bbox = np.around(bbox).astype(int)

        # Crop parameters
        crop_center = (bbox[:2] + bbox[2:]) / 2
        # convert crop center to correspond to a "square" image
        length = max(width, height)
        s = length / min(width, height)
        crop_center = crop_center + (length - np.array([width, height])) / 2
        # convert to NDC
        cc = s - 2 * s * crop_center / length
        crop_width = 2 * s * (bbox[2] - bbox[0]) / length
        crop_params = torch.tensor([-cc[0], -cc[1], crop_width, s])

        # Crop and normalize image
        if (
            self.apply_augmentation
            and self.jitter_scale is not None
            and self.jitter_trans is not None
        ):
            image = self._crop_image(image, bbox)  # type: ignore

        image = self.transform(image)

        # NDC coordinates in xyd_grid have +x pointing to right, +y pointing up,
        # and z pointing towards the object (with a constant value of z=1)
        # Note that since z=1 there is no need to divide the values by z
        # Shape is (num_patches_x, num_patches_y, 3)
        xyd_grid = compute_ndc_coordinates(
            crop_parameters=crop_params,
            use_half_pix=self.use_half_pix,
            num_patches_x=self.num_patches,
            num_patches_y=self.num_patches,
        )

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
        origins = c2w_matrix_nerfstudio[:3, 3].unsqueeze(0).repeat(self.num_patches**2, 1)

        directions = unprojected - origins
        rays_object = Rays(
            origins=origins,
            directions=directions,
            crop_parameters=crop_params,
            num_patches_x=self.num_patches,
            num_patches_y=self.num_patches,
        )
        if self.use_plucker:
            rays_object = rays_object.to_plucker()

        rays_tensor = rays_object.to_spatial(include_ndc_coordinates=self.append_ndc)

        assert isinstance(image, torch.Tensor)

        # for compatibility
        alpha = torch.ones_like(image[0:1, :, :])

        return image, rays_tensor, alpha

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
        crop_params=torch.tensor([0, 0, 2, 1]),
    ):
        c2w_matrix_nerfstudio = transform_matrix

        # NDC coordinates in xyd_grid have +x pointing to right, +y pointing up,
        # and z pointing towards the object (with a constant value of z=1)
        # Note that since z=1 there is no need to divide the values by z
        # Shape is (num_patches_x, num_patches_y, 3)
        xyd_grid = compute_ndc_coordinates(
            crop_parameters=crop_params,
            use_half_pix=use_half_pix,
            num_patches_x=num_patches_x,
            num_patches_y=num_patches_y,
        )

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
        rays_object = Rays(
            origins=origins,
            directions=directions,
            crop_parameters=crop_params,
            num_patches_x=num_patches_x,
            num_patches_y=num_patches_y,
        )
        if use_plucker:
            rays_object = rays_object.to_plucker()

        rays_tensor = rays_object.to_spatial(include_ndc_coordinates=append_ndc)

        return rays_tensor

    @staticmethod
    def image_to_tensor(
        image: np.ndarray,
        image_size: Optional[int] = 224,
        normalize: bool = True,
        imagenet_default_mean_and_std: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        normalization_mean = (
            IMAGENET_DEFAULT_MEAN if imagenet_default_mean_and_std else [0.5, 0.5, 0.5]
        )
        normalization_std = (
            IMAGENET_DEFAULT_STD if imagenet_default_mean_and_std else [0.5, 0.5, 0.5]
        )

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
        alpha = torch.ones_like(image[0:1, :, :])

        return image, alpha

    def square_bbox(self, bbox, astype=None):
        """
        Computes a square bounding box, with optional padding parameters.
        Args:
            bbox: Bounding box in xyxy format (4,).
        Returns:
            square_bbox in xyxy format (4,).
        """
        if astype is None:
            astype = type(bbox[0])
        bbox = np.array(bbox)
        center = (bbox[:2] + bbox[2:]) / 2
        extents = (bbox[2:] - bbox[:2]) / 2
        s = max(extents) * (1 + self.square_bbox_padding)
        square_bbox = np.array(
            [center[0] - s, center[1] - s, center[0] + s, center[1] + s],
            dtype=astype,
        )
        return square_bbox

    def jitter_bbox(self, square_bbox):
        assert self.jitter_scale is not None and self.jitter_trans is not None
        square_bbox = np.array(square_bbox.astype(float))
        s = np.random.uniform(self.jitter_scale[0], self.jitter_scale[1])
        tx, ty = np.random.uniform(self.jitter_trans[0], self.jitter_trans[1], size=2)
        side_length = square_bbox[2] - square_bbox[0]
        center = (square_bbox[:2] + square_bbox[2:]) / 2 + np.array([tx, ty]) * side_length
        extent = side_length / 2 * s
        ul = center - extent
        lr = ul + 2 * extent
        return np.concatenate((ul, lr))


class ObjaverseImageDataset(ObjaverseDataset, BlenderImageDataset):
    pass


class GSOImageDataset(GSODataset, BlenderImageDataset):
    pass


class OmniObject3DImageDataset(OmniObject3DDataset, BlenderImageDataset):
    pass
