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
"""Modality predicates: which axes a modality has."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Mapping

# A modality with a per-view axis: one payload per camera.
VIEW_DEPENDENT_TYPES = ("multi_non_seq", "multi_img", "pose")

# A modality that is a sequence of text tokens.
TEXT_TYPES = ("seq_text", "seq_token", "input_only_seq_token")


def is_view_dependent(modality: str, modality_info: Mapping[str, Any]) -> bool:
    """Modality has a per-view axis (multi-image, per-pose conditioning, ...)."""
    return modality_info[modality]["type"] in VIEW_DEPENDENT_TYPES


def is_text_modality(modality: str, modality_info: Mapping[str, Any]) -> bool:
    """Modality is a sequence (caption, metadata, palette, bbox)."""
    return modality_info[modality]["type"] in TEXT_TYPES


def can_be_pose_free(modality: str, modality_info: Mapping[str, Any]) -> bool:
    """Modality's encoder was trained to mask its camera, so it can be conditioned pose-free."""
    embedding = modality_info[modality].get("encoder_embedding") or {}
    if bool(embedding.get("always_mask_centers", False)):
        return True
    return float(embedding.get("mask_centers_prob", 0.0) or 0.0) > 0.0


# Per 2D modality type dataset classes
IMAGE_DATASET = ("omnidimm.tokenizers.image.cosmos_nvidia_data", "ObjaverseImageCosmosDataset")
DEPTH_DATASET = ("omnidimm.tokenizers.depth.cosmos_nvidia_data", "ObjaverseDepthCosmosDataset")
CANNY_DATASET = ("omnidimm.tokenizers.canny_edges.data", "ObjaverseCannyEdgesDataset")
MASK_DATASET = ("omnidimm.tokenizers.mask.data", "ObjaverseMaskDataset")
NORMALS_DATASET = ("omnidimm.tokenizers.normals.data", "ObjaverseNormalsDataset")
FEATURES_DATASET = ("omnidimm.tokenizers.features.data", "ObjaverseImageForFeaturesDataset")

# Image modality datasets. These implement image methods and can accept raw pictures as input
COSMOS_DATASETS: Dict[str, tuple] = {
    "image_cosmos": IMAGE_DATASET,
    "image_cosmos_448": IMAGE_DATASET,
    "unposed_image_cosmos": IMAGE_DATASET,
    "depth_cosmos": DEPTH_DATASET,
    "depth_cosmos_224_8": DEPTH_DATASET,
    "canny_edges": CANNY_DATASET,
    "mask": MASK_DATASET,
    "normals_v2": NORMALS_DATASET,
    "normals_v2@224": NORMALS_DATASET,
    "CLIP-B16": FEATURES_DATASET,
    "CLIP-B16-224": FEATURES_DATASET,
    "DINOv2-B14": FEATURES_DATASET,
    "DINOv2-B14-224": FEATURES_DATASET,
}

# What a raw picture for each of these must LOOK like
RAW_IMAGE_CONVENTIONS: Dict[str, str] = {
    "image_cosmos": "RGB, any size; alpha is composited onto black",
    "image_cosmos_448": "RGB, any size; alpha is composited onto black",
    "unposed_image_cosmos": "RGB, any size; no camera is used",
    "mask": (
        "WHITE is the object. `tensor_to_image` inverts for display, so a decoded mask PNG "
        "must be inverted before it can be fed back in."
    ),
    "canny_edges": "WHITE edges on BLACK, as `cv2.Canny` emits. A pencil sketch is inverted.",
    "depth_cosmos": (
        "NORMALISED depth in [0, 1], 0 = nearest. Pass depth_minimum/depth_maximum to "
        "hand in metres instead; normalising by a map's own min/max is a different map."
    ),
    "depth_cosmos_224_8": "as depth_cosmos",
    "normals_v2": (
        "VIEW-SPACE normals in the [-1,1] -> [0,1] encoding. World-space normals look "
        "plausible and are wrong for every camera but the identity."
    ),
    "normals_v2@224": "as normals_v2",
}


# Actually get the dataset class for a modality, or None if it is not a 2D modality
def _load(mapping: Mapping[str, tuple], modality: str):
    target = mapping.get(modality)
    if target is None:
        return None
    module_name, class_name = target
    return getattr(importlib.import_module(module_name), class_name)


def cosmos_dataset_class(modality: str):
    return _load(COSMOS_DATASETS, modality)


RAY_DATASET_CLASSES: Dict[str, tuple] = {
    "DINOv2-B14-global": FEATURES_DATASET,
}


def ray_dataset_class(modality: str):
    """The class whose `tf_matrix_to_rays` this modality's rays come from, or None for an instance."""
    return _load(COSMOS_DATASETS, modality) or _load(RAY_DATASET_CLASSES, modality)
