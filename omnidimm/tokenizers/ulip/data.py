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

import torch
from hydra.utils import instantiate
from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.tokenizers.point_cloud.data import ObjaversePointCloudDataset
from omnidimm.tokenizers.ulip.adapted_ulip.models.ULIP_models import ULIP2_WITH_OPENCLIP
from omnidimm.tokenizers.ulip.adapted_ulip.utils import utils as utils_file
from omnidimm.tokenizers.ulip.adapted_ulip.utils.tokenizer import SimpleTokenizer
from omnidimm.tokenizers.ulip.utils import init_ulip_model, pc_norm


class ObjaverseULIPDataset(ObjaverseDataset):
    def __init__(
        self,
        point_cloud_dataset: ObjaversePointCloudDataset,
        ulip_model_name: str,
        ulip_model_checkpoint: str,
        n_points: int,
        use_color: bool,
        cache: str,
        return_ulip_features: bool = True,
        device: str = "cpu",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.pcl_dataset = point_cloud_dataset

        self.ulip_model_name = ulip_model_name
        self.ulip_model_checkpoint = ulip_model_checkpoint

        self.n_points = n_points
        self.use_color = use_color

        # Default color is this shade of grey, can be changed if wanted
        self.blank_color = torch.tensor([0.8, 0.8, 0.8], dtype=torch.float32)

        self.cache = cache
        self.return_ulip_features = return_ulip_features

        # The encoder is built on FIRST USE, not here. See `model`.
        self.device = device
        self._model = None

        # Tokenizer
        self.text_tokenizer = SimpleTokenizer()

        self.folders_and_ids = [self.path_to_folder_uid[path] for path in self.paths]

        self.ulip_paths = []
        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")

            self.ulip_paths.append(
                os.path.join(
                    cache,
                    f"ulip_{self.ulip_model_name}",
                    f"{folder}",
                    f"{uid}.npz",
                )
            )

    def __getitem__(self, idx: int):
        ulip_path = self.ulip_paths[idx]
        uid = ulip_path.split("/")[-1].split(".")[0]
        mesh_path = self.uid_to_path[uid]

        out = self.preprocess_pcl(idx)

        # This is done so that if accelerate is used, device handling can be done correctly
        # by first getting the batch, then post processing with the `get_ulip_features` func externally
        if self.return_ulip_features:
            out = self.get_ulip_features(out.unsqueeze(0))[0]

        output = {
            "data": out,
            "path": str(mesh_path),
        }

        return output

    def preprocess_pcl(self, idx: int) -> torch.Tensor:
        """Preprocess the point cloud data for a given index."""
        pcl_data = self.pcl_dataset[idx]
        pcl_points = pcl_data["points"]
        if torch.isnan(pcl_data["points"]).any():
            raise ValueError(
                f"NaN values found in point cloud position for index {idx}, path {self.pcl_dataset.paths[idx]}"
            )

        # Normalize the point cloud
        pcl_points = pc_norm(pcl_points)

        if self.use_color:
            if "colors" in pcl_data:
                pcl_colors = pcl_data["colors"]
                # this gives the (row, col) of the nans as a tuple of tensors
                nans = torch.where(torch.isnan(pcl_colors))
                if nans[0].numel() > 0:
                    # If there are NaN values in the colour of a point at all,
                    # replace that colour with the blank color
                    pcl_colors[nans[0]] = self.blank_color.repeat(nans[0].numel(), 1)
            else:
                pcl_colors = self.blank_color.repeat(pcl_points.shape[0], 1)

            pcl_points = torch.cat([pcl_points, pcl_colors], dim=1)

        return pcl_points.float().contiguous()

    def get_ulip_features(self, pcl_points: torch.Tensor) -> torch.Tensor:
        """Generate ULIP features from the preprocessed point cloud."""
        with torch.no_grad():
            if self.return_ulip_features:
                pcl_points = pcl_points.to(self.device)
            pc_features = utils_file.get_model(self.model).encode_pc(pcl_points)
            pc_features = pc_features / pc_features.norm(dim=-1, keepdim=True)

        # need to unsqueeze to give a shape dimension
        # To make this work nicely with the rest of the code, we treat this as a 1x1 image
        ulip_features = pc_features[..., None, None]  # shape: (C, 1, 1)

        return ulip_features

    def init_model(self) -> ULIP2_WITH_OPENCLIP:
        """Initialize the model if not already done."""
        checkpoint = self.ulip_model_checkpoint
        if not os.path.isfile(checkpoint):
            # Not our model: Salesforce publish ULIP-2 in a HF *dataset* repo, and nothing in this
            # repo ever wrote the path the YAMLs name. Fetch it rather than failing on a path the
            # user was never told to populate.
            from omnidimm.tokenizers.hf_assets import ensure_ulip_backbone

            fetched = ensure_ulip_backbone(destination=checkpoint)
            if fetched is None:
                raise FileNotFoundError(
                    f"the ULIP-2 encoder checkpoint is not at {checkpoint} and could not be "
                    f"downloaded. It is a third-party model (SFXX/ulip, a HF *dataset* repo); set "
                    f"OMNIDIMM_ULIP_CHECKPOINT to a local copy, or allow the download. Only *encoding* "
                    f"a point cloud needs it — decoding ulip tokens does not."
                )
            checkpoint = str(fetched)

        model = init_ulip_model(
            ulip_model_name=self.ulip_model_name, ulip_model_checkpoint=checkpoint
        )

        return model

    @property
    def model(self) -> ULIP2_WITH_OPENCLIP:
        """Return the lazily initialized ULIP-2 point encoder on ``self.device``."""
        if self._model is None:
            self._model = self.init_model()
            self._model.to(self.device)
        return self._model

    @staticmethod
    def get_class_matches(
        features: torch.Tensor, classes: dict, top_k: int = 5, add_target_dim: bool = False
    ) -> list:
        features = features.squeeze(-1).squeeze(-1)  # Flatten the features to (B, C)
        text_features = classes["text_features"]

        logits = features @ text_features.t()

        ordering = torch.argsort(logits, descending=True).cpu()
        top_k_ordering = ordering[:, :top_k]

        # Get the class labels for the top-k predictions
        # For each element in the batch, we should have one string with space separated class labels
        class_labels = [
            " ".join([classes["labels_no_spaces"][i] for i in batch_el])
            for batch_el in top_k_ordering
        ]

        # This is for the BLEU metric, which expects a list of lists for the gts
        if add_target_dim:
            class_labels = [[x] for x in class_labels]

        return class_labels
