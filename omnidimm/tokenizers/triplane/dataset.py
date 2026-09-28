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

import numpy as np
import torch
from accelerate import Accelerator
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors.torch import load_model
from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.tokenizers.lrm.datasets import MVObjaverseDataset
from omnidimm.tokenizers.lrm.models.modeling_mvlrm import ModelMVLRM


def _pca_point_feature_colours(point_feat: np.ndarray, reduce: str = "pca") -> np.ndarray:
    """Tiny PCA-to-RGB helper. Inlined here (rather than imported from
    `slmm.tokenization.partfield.utils`) so that loading triplane doesn't drag
    in the partfield package's heavy native deps (mesh2sdf, libigl, ...) on
    inference-only environments like the HF Space.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    data_scaled = point_feat / np.linalg.norm(point_feat, axis=-1, keepdims=True)
    if reduce == "pca":
        reducer = PCA(n_components=3)
    elif reduce == "tsne":
        reducer = TSNE(n_components=3)
    else:
        raise ValueError(f"unknown reduce: {reduce}")
    data_reduced = reducer.fit_transform(data_scaled)
    data_reduced = (data_reduced - data_reduced.min()) / (data_reduced.max() - data_reduced.min())
    return (data_reduced * 255).astype(np.uint8)


class TriplaneDataset(ObjaverseDataset):
    def __init__(
        self,
        cache: str,
        lrm: ModelMVLRM,
        lrm_ckpt: str,
        mv_dataset: MVObjaverseDataset,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.cache = cache
        self.mv_dataset = mv_dataset

        self.lrm_ckpt = lrm_ckpt

        self.accelerator = Accelerator()  # Needs to be called before instantiating MVLRM
        self.lrm = instantiate(lrm, _target_=ModelMVLRM)
        if self.lrm_ckpt and os.path.isfile(self.lrm_ckpt):
            load_model(self.lrm, self.lrm_ckpt, strict=True)
            self.loaded_lrm = True
        else:
            self.loaded_lrm = False
        (
            self.lrm,
            self.mv_dataset,
        ) = self.accelerator.prepare(
            self.lrm,
            self.mv_dataset,
        )

        if isinstance(self.lrm, torch.nn.parallel.distributed.DistributedDataParallel):
            self.lrm = self.lrm.module

        self.lrm = self.lrm.eval()

        self.folders_and_ids = [self.path_to_folder_uid[path] for path in self.paths]

        self.triplane_paths = []
        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")
            self.triplane_paths.append(
                os.path.join(
                    cache,
                    "triplanes",
                    f"{folder}",
                    f"{uid}.npz",
                )
            )

    def __getitem__(self, index):
        path = self.triplane_paths[index]
        uid = path.split("/")[-1].split(".")[0]
        glb_path = self.uid_to_path[uid]

        if not os.path.exists(path):
            self.make_triplanes([index])

        # do the reshape here e.g. rearrange(triplane, "d c h w -> "(d c) h w")
        plane = torch.from_numpy(np.load(path)["tokens"]).reshape(-1, 64, 64)

        return_dict = {
            "uid": uid,
            "path": str(glb_path),
            "plane": plane,
        }

        return return_dict

    def make_triplanes(self, indices: list[int]):
        assert self.loaded_lrm, "LRM model is not loaded"
        path_list = [self.triplane_paths[i] for i in indices]
        image_batch = []
        camera_batch = []
        for i in indices:
            inp = self.mv_dataset[i]
            image_batch.append(inp["source_image"])
            camera_batch.append(inp["source_camera"])

        images = torch.stack(image_batch).to(self.accelerator.device)
        cameras = torch.stack(camera_batch).to(self.accelerator.device)

        assert (
            images.shape[0] == cameras.shape[0]
        ), "Batch size mismatch for image and source_camera"

        with torch.no_grad():
            triplane = self.lrm.forward_planes(image=images, camera=cameras)
        for i in range(len(indices)):
            self.save_triplane(path_list[i], triplane[i])

    def save_triplane(self, path: str, triplane: torch.Tensor):
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))

        np.savez(path, tokens=triplane.cpu().detach().numpy())

    @staticmethod
    def get_pca_plane_image(plane: np.ndarray) -> np.ndarray:
        """
        Convert a single plane to a PCA image.
        """
        C, H, W = plane.shape
        pca_flat = _pca_point_feature_colours(plane.reshape(C, -1).T)
        pca_image = pca_flat.reshape(H, W, 3)  # Reshape to image format
        return pca_image
