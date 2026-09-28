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
from typing import Dict, List, Optional, Set

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

from omnidimm.tokenizers.text.marvel_data import ObjaverseMarvelTextDataset
from omnidimm.tokenizers.text_embedding.t5_embedding import T5Embedder
from omnidimm.utils.distributed import init_distributed_mode


class ObjaverseMarvelT5EmbeddingDataset(ObjaverseMarvelTextDataset):
    """
    Two intended modes:

    1) Generation mode
       - load_t5_model=True
       - filter_mode="all"
       - if cache missing, generate it
       - caller records success/failure manifests

    2) Consumption mode (later tar-writing stage)
       - load_t5_model=False
       - filter_mode="success_only"
       - dataset exposes only known-good samples
       - no runtime generation, no bad-sample exceptions from known failures

    Manifest files are stored under:
        {cache}/t5_embedding/manifests/
            success_uids.txt
            failed_uids.txt
    """

    SUCCESS_FILENAME = "success_uids.txt"
    FAILED_FILENAME = "failed_uids.txt"

    def __init__(
        self,
        cache: str,
        caption_path: str,
        marvel_text_path: str,
        load_t5_model: bool = True,
        t5_model_name: str = "google/t5-v1_1-xxl",
        dtype: str = "float32",
        distributed_cfg: DictConfig = DictConfig({
            "world_size": 1,
            "local_rank": 0,
            "backend": "nccl",
            "url": "env://",
            "find_unused_parameters": False,
        }),
        filter_mode: str = "all",  # "all" | "success_only" | "exclude_failed"
        verify_success_manifest: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(
            caption_path=caption_path,
            marvel_text_path=marvel_text_path,
            *args,
            **kwargs,
        )

        self.sequence_max_length_tmp = 256

        self.cache = cache
        self.load_t5_model = load_t5_model
        self.t5_model_name = t5_model_name
        self.dtype = dtype
        self.distributed_cfg = distributed_cfg
        self.filter_mode = filter_mode
        self.verify_success_manifest = verify_success_manifest

        if self.load_t5_model:
            self.device = init_distributed_mode(self.distributed_cfg)
            self.init_t5_model()

        self.folders_and_ids = [self.path_to_folder_uid[path] for path in self.paths]

        self.uids_t5: List[str] = []
        self.groups: List[str] = []
        self.t5_embedding_paths: List[str] = []

        for folder_uid in self.folders_and_ids:
            folder, uid = folder_uid.split("/")
            self.groups.append(folder)
            self.uids_t5.append(uid)
            self.t5_embedding_paths.append(
                os.path.join(
                    self.cache,
                    "t5_embedding",
                    folder,
                    f"{uid}.npz",
                )
            )

        self.uid_to_dataset_index = {uid: i for i, uid in enumerate(self.uids_t5)}

        self.manifest_dir = os.path.join(self.cache, "t5_embedding", "manifests")
        self.success_manifest_path = os.path.join(self.manifest_dir, self.SUCCESS_FILENAME)
        self.failed_manifest_path = os.path.join(self.manifest_dir, self.FAILED_FILENAME)
        os.makedirs(self.manifest_dir, exist_ok=True)

        self.active_indices = self._build_active_indices()

    def init_t5_model(self):
        self.t5 = T5Embedder(
            device=self.device,
            model_name=self.t5_model_name,
            torch_dtype=self.dtype,
            sequence_max_length=self.sequence_max_length_tmp,
        )

    def gen_t5_embedding(self, text_data, embedding_path, caption: Optional[str] = None):
        """Generate one cached embedding, preserving the historical Marvel default.

        Existing training caches intentionally remain based on Marvel level 1. Callers that have
        another caption can pass it explicitly; when no Marvel row exists, the ordinary Cap3D
        caption in the same sample is used instead of rejecting the object.
        """
        if caption is None:
            marvel = text_data.get("marvel_text", {})
            if marvel.get("has_marvel") == "1":
                caption = marvel.get("marvel_level_1")
            else:
                caption = marvel.get("caption") or text_data.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            print(f"Caption not found for {text_data['path']}, cannot generate t5")
            raise ValueError("a non-empty caption is required to generate a t5 embedding")

        text_embedding, _, _ = self.t5.get_text_embeddings([caption])

        # NumPy has no bfloat16 dtype. Cast after moving out of the model so both the historical
        # float32 cache path and the RCP bfloat16 path produce the same float16 shard payload.
        embedding = {
            "t5_marvel": text_embedding.detach().float().cpu().numpy()[0].astype(np.float16)
        }

        os.makedirs(os.path.dirname(embedding_path), exist_ok=True)
        np.savez(embedding_path, **embedding)

        return embedding

    @staticmethod
    def _read_uid_manifest(path: str) -> Set[str]:
        if not os.path.isfile(path):
            return set()

        uids = set()
        with open(path, "r") as f:
            for line in f:
                uid = line.strip()
                if uid:
                    uids.add(uid)
        return uids

    @staticmethod
    def _append_uid_manifest(path: str, uid: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(f"{uid}\n")

    @staticmethod
    def _is_valid_embedding_file(path: str) -> bool:
        if not os.path.isfile(path):
            return False

        try:
            with np.load(path) as data:
                return "t5_marvel" in data
        except Exception:
            return False

    def _build_active_indices(self) -> List[int]:
        if self.filter_mode == "all":
            return list(range(len(self.paths)))

        success_uids = self._read_uid_manifest(self.success_manifest_path)
        failed_uids = self._read_uid_manifest(self.failed_manifest_path)

        active = []

        if self.filter_mode == "exclude_failed":
            for i, uid in enumerate(self.uids_t5):
                if uid not in failed_uids:
                    active.append(i)
            return active

        if self.filter_mode == "success_only":
            for i, uid in enumerate(self.uids_t5):
                if uid not in success_uids:
                    continue

                if self.verify_success_manifest:
                    emb_path = self.t5_embedding_paths[i]
                    if not self._is_valid_embedding_file(emb_path):
                        continue

                active.append(i)
            return active

        raise ValueError(
            f"Unknown filter_mode={self.filter_mode}. "
            f"Expected one of: 'all', 'success_only', 'exclude_failed'."
        )

    def refresh_active_indices(self):
        self.active_indices = self._build_active_indices()

    def __len__(self):
        return len(self.active_indices)

    def _get_real_index(self, idx: int) -> int:
        return self.active_indices[idx]

    def gen_sample_by_real_index(self, real_idx: int):
        """
        Operate directly on the original dataset index space.
        Useful during preprocessing before any filtering is applied.
        """
        t5_embedding_path = self.t5_embedding_paths[real_idx]
        uid = self.uids_t5[real_idx]
        mesh_path = self.uid_to_path[uid]

        text_data = super().__getitem__(real_idx)

        if not os.path.isfile(t5_embedding_path):
            if not self.load_t5_model:
                raise FileNotFoundError(
                    f"Missing cached t5 embedding for {mesh_path} at {t5_embedding_path}"
                )
            embedding = self.gen_t5_embedding(text_data, t5_embedding_path)
        else:
            embedding = np.load(t5_embedding_path)

        if "t5_marvel" not in embedding:
            raise ValueError(
                f"t5_marvel embedding not found for {mesh_path} at {t5_embedding_path}"
            )

        t5_embedding = torch.tensor(embedding["t5_marvel"], dtype=torch.float16)

        return {
            "t5_embedding": t5_embedding,
            "path": str(mesh_path),
            "uid": uid,
        }

    def __getitem__(self, idx: int):
        real_idx = self._get_real_index(idx)
        return self.gen_sample_by_real_index(real_idx)
