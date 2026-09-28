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
Dataset for the bounding box coordinates tokenizer.
"""

import os
from typing import Dict

from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset


class ObjaverseBboxDataset(ObjaverseDataset):
    def __init__(
        self,
        bbox_root: str,
        *args,
        **kwargs,
    ):
        """
        Args:
            bbox_root: Directory containing <uid>.txt files with bbox coordinates.
            *args, **kwargs: Passed to parent ObjaverseDataset.
        """
        super().__init__(*args, **kwargs)
        self.bbox_root = bbox_root

    def __getitem__(self, idx: int) -> Dict[str, str]:
        """
        Returns:
            dict with keys:
                "bbox": string containing the raw line from the .txt file (six floats)
                "path": string path to the 3D object file
        """
        object_path = self.paths[idx]
        object_id = self.path_to_uid[object_path]

        bbox_file = os.path.join(self.bbox_root, f"{object_id}.txt")

        try:
            with open(bbox_file, "r") as f:
                bbox_str = f.readline().strip()
        except FileNotFoundError:
            raise FileNotFoundError(f"Bbox file missing for UID {object_id}: {bbox_file}")

        return {
            "bbox": bbox_str,
            "path": str(object_path),
        }
