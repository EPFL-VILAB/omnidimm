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
import gzip
import json
from pathlib import Path

MODELNET_TEMPLATES_PATH = Path(__file__).parent / "adapted_ulip/data/templates.json"
MODELNET_LABELS_PATH = Path(__file__).parent / "adapted_ulip/data/labels.json"

LVIZ_ANNOTATIONS_PATH = Path(__file__).parent / "adapted_ulip/data/lvis-annotations.json.gz"


def get_modelnet_metadata():
    with open(MODELNET_TEMPLATES_PATH) as f:
        templates = json.load(f)["modelnet40_64"]

    with open(MODELNET_LABELS_PATH) as f:
        labels = json.load(f)["modelnet40"]

    return templates, labels


def get_lvis_metadata():
    with gzip.open(LVIZ_ANNOTATIONS_PATH, "r") as f:
        lvis_metadata = json.loads(f.read().decode("utf-8"))

    lvis_labels = [x.replace("_", " ") for x in lvis_metadata]

    return lvis_labels
