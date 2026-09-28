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
Dataset for metadata tokenization, with manifest-based filtering of successful samples.

Intended usage:

1) Scan mode
   - filter_mode="all"
   - iterate over all samples
   - record success/failure manifests based on whether metadata can be produced

2) Consume mode
   - filter_mode="success_only"
   - dataset exposes only samples known to have valid metadata
   - downstream DataLoader only sees good samples
"""

import os
import re
from typing import Dict, List, Set

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset


class ObjaverseMetadataDataset(ObjaverseDataset):
    SUCCESS_FILENAME = "success_uids.txt"
    FAILED_FILENAME = "failed_uids.txt"
    SUCCESS_INDICES_FILENAME = "success_indices.npy"

    def __init__(
        self,
        caption_path: str,
        marvel_text_path: str,
        metadata_cache_dir: str,
        filter_mode: str = "all",  # "all" | "success_only" | "exclude_failed"
        use_cached_success_indices: bool = True,
        rebuild_success_indices: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.caption_path = caption_path
        self.caption_csv = pd.read_csv(self.caption_path)

        self.marvel_text_csv = pd.read_csv(marvel_text_path)

        self.metadata_cache_dir = metadata_cache_dir
        self.filter_mode = filter_mode
        self.use_cached_success_indices = use_cached_success_indices
        self.rebuild_success_indices = rebuild_success_indices

        self.manifest_dir = os.path.join(self.metadata_cache_dir, "manifests")
        os.makedirs(self.manifest_dir, exist_ok=True)

        self.success_manifest_path = os.path.join(self.manifest_dir, self.SUCCESS_FILENAME)
        self.failed_manifest_path = os.path.join(self.manifest_dir, self.FAILED_FILENAME)
        self.success_indices_path = os.path.join(self.manifest_dir, self.SUCCESS_INDICES_FILENAME)

        self.id_to_caption = {x[0]: x[1] for x in self.caption_csv.values}
        self.marvel_id_to_idx = {x: i for i, x in enumerate(self.marvel_text_csv["id"])}

        self.all_possible_keys = {
            "human_name": 0,
            "human_tags": 1,
            "human_description": 2,
            "name_and_components": 3,
            "shape_and_geometry": 4,
            "texture_and_materials": 5,
            "colors": 6,
            "contextual_environment": 7,
        }

        self.uids_met: List[str] = [self.path_to_uid[path] for path in self.paths]
        self.uid_to_dataset_index = {uid: i for i, uid in enumerate(self.uids_met)}

        self.active_indices = self._build_active_indices()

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

    def _save_success_indices(self, indices: List[int]):
        np.save(self.success_indices_path, np.asarray(indices, dtype=np.int64))

    def _load_success_indices(self):
        if not os.path.isfile(self.success_indices_path):
            return None
        arr = np.load(self.success_indices_path)
        return arr.astype(np.int64).tolist()

    def _build_active_indices(self) -> List[int]:
        if self.filter_mode == "all":
            return list(range(len(self.paths)))

        failed_uids = self._read_uid_manifest(self.failed_manifest_path)

        if self.filter_mode == "exclude_failed":
            return [i for i, uid in enumerate(self.uids_met) if uid not in failed_uids]

        if self.filter_mode == "success_only":
            if self.use_cached_success_indices and not self.rebuild_success_indices:
                cached = self._load_success_indices()
                if cached is not None:
                    return cached

            success_uids = self._read_uid_manifest(self.success_manifest_path)
            indices = [i for i, uid in enumerate(self.uids_met) if uid in success_uids]

            if self.use_cached_success_indices:
                self._save_success_indices(indices)

            return indices

        raise ValueError(
            f"Unknown filter_mode={self.filter_mode}. "
            f"Expected one of: 'all', 'success_only', 'exclude_failed'."
        )

    def refresh_active_indices(self):
        self.active_indices = self._build_active_indices()

    def rebuild_success_indices_cache(self):
        success_uids = self._read_uid_manifest(self.success_manifest_path)
        indices = [i for i, uid in enumerate(self.uids_met) if uid in success_uids]
        self._save_success_indices(indices)
        self.active_indices = indices

    def __len__(self):
        return len(self.active_indices)

    def _get_real_index(self, idx: int) -> int:
        return self.active_indices[idx]

    def _build_metadata_from_real_index(self, real_idx: int):
        object_path = self.paths[real_idx]
        object_id = self.path_to_uid[object_path]

        output_txt: Dict[str, str] = {}

        if object_id in self.marvel_id_to_idx:
            marvel_idx = self.marvel_id_to_idx[object_id]

            filtered_name = self.marvel_text_csv.iloc[marvel_idx]["filtered_name"]
            if isinstance(filtered_name, str):
                output_txt["human_name"] = filtered_name

            filtered_tags = self.marvel_text_csv.iloc[marvel_idx]["filtered_tags"]
            if isinstance(filtered_tags, str):
                output_txt["human_tags"] = " ".join(filtered_tags.split("|"))

            filtered_description = self.marvel_text_csv.iloc[marvel_idx]["filtered_description"]
            if isinstance(filtered_description, str):
                output_txt["human_description"] = filtered_description

            rolling_text = self.marvel_text_csv.iloc[marvel_idx]["marvel_dense_description"]
            if isinstance(rolling_text, str):
                ready_to_split = None

                splits_1 = rolling_text.split("Name and Components")
                if not len(splits_1) > 1:
                    splits_1 = rolling_text.split("Name:")
                else:
                    ready_to_split = "name_and_components"
                    rolling_text = "Name and Components".join(splits_1[1:])

                if len(splits_1) > 1:
                    ready_to_split = "name_and_components"
                    rolling_text = "Name:".join(splits_1[1:])

                splits_2 = rolling_text.split("Shape and Geometry")
                if len(splits_2) > 1:
                    if ready_to_split is not None:
                        output_txt[ready_to_split] = splits_2[0]
                    ready_to_split = "shape_and_geometry"
                    rolling_text = "Shape and Geometry".join(splits_2[1:])

                splits_3 = rolling_text.split("Texture and Materials")
                if not len(splits_3) > 1:
                    splits_3 = rolling_text.split("Textures and Materials")
                else:
                    if ready_to_split is not None:
                        output_txt[ready_to_split] = splits_3[0]
                    ready_to_split = "texture_and_materials"
                    rolling_text = "Texture and Materials".join(splits_3[1:])

                if len(splits_3) > 1:
                    if ready_to_split is not None:
                        output_txt[ready_to_split] = splits_3[0]
                    ready_to_split = "texture_and_materials"
                    rolling_text = "Textures and Materials".join(splits_3[1:])

                splits_4 = rolling_text.split("Colors")
                if len(splits_4) > 1:
                    if ready_to_split is not None:
                        output_txt[ready_to_split] = splits_4[0]
                    ready_to_split = "colors"
                    rolling_text = "Colors".join(splits_4[1:])

                splits_5 = rolling_text.split("Contextual Environment")
                if len(splits_5) > 1:
                    if ready_to_split is not None:
                        output_txt[ready_to_split] = splits_5[0]
                    ready_to_split = "contextual_environment"
                    rolling_text = "Contextual Environment".join(splits_5[1:])

                if ready_to_split is not None:
                    output_txt[ready_to_split] = rolling_text

        for key in list(output_txt.keys()):
            caption = output_txt[key]

            if not isinstance(caption, str):
                del output_txt[key]
                continue

            caption = caption.strip()
            if not caption:
                del output_txt[key]
                continue

            caption = caption.lower()

            # Get rid of any special characters at the start except for - or *
            caption = re.sub(r"^[^a-zA-Z0-9-*]+", "", caption)

            # Get rid of any special characters at the end except for .
            caption = re.sub(r"[^a-zA-Z0-9.]+$", "", caption)
            caption = caption.strip()

            if not caption:
                del output_txt[key]
                continue

            # Add an extra token to indicate the type of caption
            key_idx = self.all_possible_keys[key]
            caption = f"v0={key_idx} " + caption

            output_txt[key] = caption

        if not output_txt:
            raise KeyError(f"No captions found for object {object_id} at path {object_path}")

        output = {
            "metadata_text": output_txt,
            "path": str(object_path),
            "uid": object_id,
        }

        return output

    def __getitem__(self, idx: int):
        real_idx = self._get_real_index(idx)
        return self._build_metadata_from_real_index(real_idx)

    def get_by_real_index(self, real_idx: int):
        return self._build_metadata_from_real_index(real_idx)

    def mark_success(self, uid: str):
        self._append_uid_manifest(self.success_manifest_path, uid)

    def mark_failure(self, uid: str):
        self._append_uid_manifest(self.failed_manifest_path, uid)

    def load_processed_uids(self):
        success = self._read_uid_manifest(self.success_manifest_path)
        failed = self._read_uid_manifest(self.failed_manifest_path)
        return success, failed


def scan_dataset_and_record_manifests(dataset: ObjaverseMetadataDataset):
    """
    Full scan over the original dataset index space.
    Records success/failure manifests by UID.
    Also writes success_indices.npy at the end for faster later startup.
    """
    success_uids, failed_uids = dataset.load_processed_uids()
    already_processed = success_uids | failed_uids

    for real_idx in tqdm(range(len(dataset.paths))):
        uid = dataset.uids_met[real_idx]
        if uid in already_processed:
            continue

        try:
            _ = dataset.get_by_real_index(real_idx)
            dataset.mark_success(uid)
        except Exception:
            dataset.mark_failure(uid)

    dataset.rebuild_success_indices_cache()
