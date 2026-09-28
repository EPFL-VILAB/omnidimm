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
import os
import tarfile
from typing import Dict, List, Tuple, Union

import numpy as np
import torch
from loguru import logger
from PIL import Image
from scipy.spatial.transform import Rotation
from torchvision import transforms

from omnidimm.tokenizers.image.data import (
    BlenderImageDataset,
    GSOImageDataset,
    ObjaverseImageDataset,
    OmniObject3DImageDataset,
)
from omnidimm.tokenizers.nn.rays import Rays, compute_ndc_coordinates


class RawRGBDataset(BlenderImageDataset):
    def __init__(
        self,
        image_sizes: List[int],
        patch_sizes: List[int],
        tokens_root: str | None = None,
        *args,
        **kwargs,
    ):
        # Set normalize=False so that the raw RGB values are preserved
        # Set concat_views=True so that all views are returned and the overriden
        # get_all_views method is used
        # Use first image and patch size but overwrite them to avoid confusions
        super().__init__(
            normalize=False,
            concat_views=True,
            image_size=image_sizes[0],
            patch_size=patch_sizes[0],
            *args,
            **kwargs,
        )
        self.patch_size = None
        self.image_size = None
        self.num_patches = None

        max_image_size = max(image_sizes)
        self.resize_transform = transforms.Resize(max_image_size)

        self.crop_params = {}
        self.xyd_grids = {}
        self.num_patches_by_key = {}

        data_split = "train" if self.partition == "train" else "test"

        self.image_sizes = image_sizes
        self.patch_sizes = patch_sizes

        # Init ray parameters with the original image resolution we typically use
        # If some dataset images have different resolutions, the ray parameters will be recomputed
        self.init_ray_parameters(width=512, height=512)

        self.token_path_root = None
        if tokens_root is not None:
            token_path_root = os.path.join(
                tokens_root,
                self.dataset_name,
                data_split,
                "raw_rgb",
            )
            self.token_path_cache = set()

            if not self.dummy_return and os.path.isdir(token_path_root):
                self.token_path_root = token_path_root
                for sub_dir in os.listdir(token_path_root):
                    self.token_path_cache.update(
                        os.path.join(token_path_root, sub_dir, f)
                        for f in os.listdir(os.path.join(token_path_root, sub_dir))
                        if f.endswith(".npz")
                    )

    def init_ray_parameters(self, width, height):
        for image_size in self.image_sizes:
            for patch_size in self.patch_sizes:
                # Key to identify the original image resolution
                res_key = f"{width}_{height}"

                if res_key not in self.xyd_grids:
                    self.xyd_grids[res_key] = {}

                bbox_init = [0, 0, width, height]
                bbox = self.square_bbox(np.array(bbox_init))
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
                self.crop_params[res_key] = torch.tensor([-cc[0], -cc[1], crop_width, s])

                # Key to identify combination of image and patch size
                key = f"{image_size}_{patch_size}"

                # Assume square images
                self.num_patches_by_key[key] = image_size // patch_size

                # NDC coordinates in xyd_grid have +x pointing to right, +y pointint up,
                # and z pointing towards the object (with a constant value of z=1)
                # Note that since z=1 there is no need to divide the values by z
                # Shape is (num_patches_x, num_patches_y, 3)
                self.xyd_grids[res_key][key] = compute_ndc_coordinates(
                    crop_parameters=self.crop_params[res_key],
                    use_half_pix=self.use_half_pix,
                    num_patches_x=self.num_patches_by_key[key],
                    num_patches_y=self.num_patches_by_key[key],
                )

    def _transform_image_and_get_rays(  # type: ignore
        self,
        image: Union[np.ndarray, Image.Image],
        camera_transform: Dict,
        path_to_tar: str,
        path_in_tar: str,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        current_transform = [
            frame for frame in camera_transform["frames"] if frame["file_path"] in path_in_tar
        ]
        assert (
            len(current_transform) == 1
        ), f"{len(current_transform)} found for {path_in_tar} in {path_to_tar}"
        c2w_matrix_nerfstudio = torch.tensor(current_transform[0]["transform_matrix"])

        if isinstance(image, Image.Image):
            width, height = image.width, image.height
        elif isinstance(image, np.ndarray):
            height, width = image.shape[:2]
        else:
            raise ValueError(f"Unsupported image type {type(image)}")

        image = self.resize_transform(image)

        res_key = f"{width}_{height}"

        rays_np = {}

        for key, xyd_grid in self.xyd_grids[res_key].items():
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

            num_patches = self.num_patches_by_key[key]

            # Origin of the camera in world coordinates
            origins = c2w_matrix_nerfstudio[:3, 3].unsqueeze(0).repeat(num_patches**2, 1)

            directions = unprojected - origins
            rays_object = Rays(
                origins=origins,
                directions=directions,
                crop_parameters=self.crop_params[res_key],
                num_patches_x=num_patches,
                num_patches_y=num_patches,
            )
            if self.use_plucker:
                rays_object = rays_object.to_plucker()

            rays_np[key] = rays_object.to_spatial(include_ndc_coordinates=self.append_ndc).numpy()

        if isinstance(image, Image.Image):
            image = np.asarray(image)

        alpha = np.zeros_like(image[..., 0:1]) + 255

        return image, rays_np, alpha

    @staticmethod
    def tf_matrix_to_rays(
        transform_matrix: torch.Tensor,
        image_sizes: List[int],
        patch_sizes: List[int],
        width: int = 512,
        height: int = 512,
        camera_angle_x: float = 60 / 180 * np.pi,
        append_ndc: bool = True,
        use_plucker: bool = True,
        use_half_pix: bool = True,
        square_bbox_padding: float = 0.0,
        extra_rotation: torch.Tensor = torch.from_numpy(
            Rotation.from_euler("y", 180, degrees=True).as_matrix()
        ).float(),
    ) -> Dict[str, torch.Tensor]:
        """Static version of ray computation for an arbitrary posed image.

        Mirrors `_transform_image_and_get_rays` but does not depend on `self`. Returns a
        dict of spatial ray tensors keyed by ``f"{image_size}_{patch_size}"``, since the
        raw_rgb pipeline emits rays at multiple resolutions for a single input image.
        """
        c2w_matrix_nerfstudio = transform_matrix

        # Inline of init_ray_parameters' crop_params logic for the original image
        # resolution. Note that, unlike the cosmos pipeline (which always uses
        # [0, 0, crop_width, s]), raw_rgb folds in a center offset from square_bbox.
        bbox_init = np.array([0, 0, width, height])
        center = (bbox_init[:2] + bbox_init[2:]) / 2
        extents = (bbox_init[2:] - bbox_init[:2]) / 2
        s_bbox = max(extents) * (1 + square_bbox_padding)
        bbox = np.around(
            np.array([center[0] - s_bbox, center[1] - s_bbox, center[0] + s_bbox, center[1] + s_bbox])
        ).astype(int)

        crop_center = (bbox[:2] + bbox[2:]) / 2
        length = max(width, height)
        s = length / min(width, height)
        crop_center = crop_center + (length - np.array([width, height])) / 2
        cc = s - 2 * s * crop_center / length
        crop_width = 2 * s * (bbox[2] - bbox[0]) / length
        crop_params = torch.tensor([-cc[0], -cc[1], crop_width, s])

        rays_dict: Dict[str, torch.Tensor] = {}
        for image_size in image_sizes:
            for patch_size in patch_sizes:
                num_patches = image_size // patch_size

                xyd_grid = compute_ndc_coordinates(
                    crop_parameters=crop_params,
                    use_half_pix=use_half_pix,
                    num_patches_x=num_patches,
                    num_patches_y=num_patches,
                )

                xyz_camera = (
                    torch.FloatTensor([
                        np.tan(0.5 * camera_angle_x),
                        np.tan(0.5 * camera_angle_x),
                        1,
                    ])
                    * xyd_grid
                )

                xyz_camera_nerfstudio = (extra_rotation @ xyz_camera.reshape(-1, 3).T).T

                homogenous_camera_nerfstudio = torch.cat(
                    (
                        xyz_camera_nerfstudio,
                        torch.ones(size=(len(xyz_camera_nerfstudio), 1)),
                    ),
                    dim=1,
                )
                unprojected = (c2w_matrix_nerfstudio @ homogenous_camera_nerfstudio.T).T[:, :3]

                origins = c2w_matrix_nerfstudio[:3, 3].unsqueeze(0).repeat(num_patches**2, 1)

                directions = unprojected - origins
                rays_object = Rays(
                    origins=origins,
                    directions=directions,
                    crop_parameters=crop_params,
                    num_patches_x=num_patches,
                    num_patches_y=num_patches,
                )
                if use_plucker:
                    rays_object = rays_object.to_plucker()

                key = f"{image_size}_{patch_size}"
                rays_dict[key] = rays_object.to_spatial(include_ndc_coordinates=append_ndc)

        return rays_dict

    @staticmethod
    def image_to_tensor(
        image: Union[np.ndarray, Image.Image],
        max_image_size: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize a raw RGB image and return (image, alpha) for generation.

        Unlike the cosmos counterpart, the raw_rgb pipeline preserves the original
        uint8 [0, 255] HWC values (no normalization to [-1, 1], no spatial-align
        padding) and synthesizes a fully-opaque alpha. We resize with the same
        torchvision transform used at runtime so the ray crop_params stay in sync.
        """
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            pil_image = image
        else:
            raise ValueError(f"Unsupported image type {type(image)}")

        pil_image = transforms.Resize(max_image_size)(pil_image)
        image_np = np.asarray(pil_image)

        alpha = np.zeros_like(image_np[..., 0:1]) + 255

        return image_np, alpha

    def get_all_views(self, index: int, verify_npz: bool = False) -> Dict:  # type: ignore
        all_images: List[np.ndarray] = []
        all_rays_dict_np: Dict[str, List[np.ndarray]] = {}

        path = None
        tar = None
        global_path_to_tar = None

        for renders in self.renders[index]:
            path_to_tar, path_in_tar, path_to_raw = renders

            if path is None:
                path = path_to_raw
            else:
                assert (
                    path == path_to_raw
                ), f"Sample in {path_in_tar}/{path_in_tar} has inconsistent path to raw object."

            if self.dummy_return:
                return {
                    "path": path,
                    "is_dummy": True,
                    "raw_rgb": {
                        "images": np.zeros((20, 512, 512, 4), dtype=np.uint8),
                        **{
                            k: np.zeros((20, 8, num_patches, num_patches))
                            for k, num_patches in self.num_patches_by_key.items()
                        },
                    },
                }

            if self.token_path_root is not None:
                *_, sub_dir, file_name = path_to_tar.split(os.path.sep)
                token_path = os.path.join(
                    self.token_path_root,
                    sub_dir,
                    file_name.replace(".tar.gz", ".npz"),
                )

                if (
                    self.token_path_cache is not None and token_path in self.token_path_cache
                ) or os.path.isfile(token_path):
                    try:
                        if verify_npz:
                            np.load(token_path)
                        return {
                            "path": path,
                            "is_dummy": True,
                            "raw_rgb": {
                                "images": np.zeros((20, 512, 512, 4), dtype=np.uint8),
                                **{
                                    k: np.zeros((20, 8, num_patches, num_patches))
                                    for k, num_patches in self.num_patches_by_key.items()
                                },
                            },
                        }
                    except Exception as e:
                        logger.warning(f"Skipping precomputed {token_path} with error {e}")
                        os.remove(token_path)

            if self.temp_dir is not None:
                image, rays_dict_np, alpha = self.get_image_and_rays_from_cache(
                    path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )
            else:
                if tar is None:
                    global_path_to_tar = path_to_tar
                    tar = tarfile.open(path_to_tar)
                else:
                    assert global_path_to_tar == path_to_tar

                image, rays_dict_np, alpha = self.get_image_and_rays(
                    tar=tar, path_to_tar=path_to_tar, path_in_tar=path_in_tar
                )

            all_images.append(image)  # type: ignore

            for k, rays in rays_dict_np.items():  # type: ignore
                if k not in all_rays_dict_np:
                    all_rays_dict_np[k] = []
                all_rays_dict_np[k].append(rays)

        if tar is not None:
            tar.close()

        assert path is not None

        # The save_tokens script expects the batch to have the keys "path" and modality,
        # in this case modality being "raw_rgb". The contents of batch[modality] can be
        # a dictionary, in which case all elements should be accessible with __getitem__, e.g.,
        # numpy arrays, lists, or tensors.
        return {
            "path": path,
            "is_dummy": False,
            "raw_rgb": {
                "images": np.stack(all_images),
                **{k: np.stack(v) for k, v in all_rays_dict_np.items()},
            },
        }


class ObjaverseRawRGBDataset(ObjaverseImageDataset, RawRGBDataset):
    pass


class GSORawRGBDataset(GSOImageDataset, RawRGBDataset):
    pass


class OmniObject3DRawRGBDataset(OmniObject3DImageDataset, RawRGBDataset):
    pass
