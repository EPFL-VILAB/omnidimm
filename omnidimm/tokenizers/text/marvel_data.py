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
Dataset for the text tokenizer.
"""

import os
from typing import Dict

import pandas as pd
from hydra.utils import instantiate
from tqdm import tqdm

from omnidimm.data.dataset import ObjaverseDataset

Caption = Dict[str, str]


class ObjaverseMarvelTextDataset(ObjaverseDataset):
    def __init__(
        self,
        caption_path: str,
        marvel_text_path: str,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        # Both are public, so a missing copy is a download rather than a dead end. MARVEL is 3.6 GB.
        if not os.path.isfile(caption_path):
            from omnidimm import assets

            caption_path = assets.captions()
        if not os.path.isfile(marvel_text_path):
            from omnidimm import assets

            marvel_text_path = assets.marvel_captions()
        self.caption_path = caption_path
        self.caption_csv = pd.read_csv(self.caption_path)

        self.marvel_text_csv = pd.read_csv(marvel_text_path)

        self.id_to_caption = {x[0]: x[1] for x in self.caption_csv.values}

        self.marvel_id_to_idx = {x: i for i, x in enumerate(self.marvel_text_csv["id"])}

    def __getitem__(self, idx: int) -> Caption:
        object_path = self.paths[idx]

        output_txt = {}

        object_id = self.path_to_uid[object_path]
        output_txt["caption"] = self.id_to_caption[object_id]

        if object_id in self.marvel_id_to_idx:
            marvel_idx = self.marvel_id_to_idx[object_id]
            has_marvel = "1"
            output_txt["marvel_level_1"] = self.marvel_text_csv.iloc[marvel_idx]["marvel_level_1"]
            output_txt["marvel_level_2"] = self.marvel_text_csv.iloc[marvel_idx]["marvel_level_2"]
            output_txt["marvel_level_3"] = self.marvel_text_csv.iloc[marvel_idx]["marvel_level_3"]
            output_txt["marvel_level_4"] = self.marvel_text_csv.iloc[marvel_idx]["marvel_level_4"]
            output_txt["marvel_level_5"] = self.marvel_text_csv.iloc[marvel_idx]["marvel_level_5"]
        else:
            has_marvel = "0"
            output_txt["marvel_level_1"] = "."
            output_txt["marvel_level_2"] = "."
            output_txt["marvel_level_3"] = "."
            output_txt["marvel_level_4"] = "."
            output_txt["marvel_level_5"] = "."

        for i, key in enumerate(output_txt):
            caption = output_txt[key]
            # Lower case only for simplicity
            caption = caption.lower()

            # Crop off quotation marks if they are on the captions
            if caption[0] == '"' or caption[0] == "'":
                caption = caption[1:]
            if caption[-1] == '"' or caption[-1] == "'":
                caption = caption[:-1]

            # Add a full stop at the end of the caption if it is missing
            if caption[-1] != ".":
                caption = caption + "."

            # Add an extra token to indicate the type of caption
            caption = f"v0={i} " + caption

            output_txt[key] = caption

        output_txt["has_marvel"] = has_marvel

        output = {
            "marvel_text": output_txt,
            # Path is original object, so we can tell what object a caption is for
            "path": str(object_path),
        }

        return output
