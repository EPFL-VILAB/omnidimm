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
from typing import List

import numpy as np
import torch
from einops import rearrange
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler


def features_to_images(features: torch.Tensor) -> np.ndarray:
    if len(features.shape) == 4:
        return_list = []
        for i in range(features.shape[0]):
            return_list.append(features_to_images(features[i]))
        return np.vstack(return_list)
    elif len(features.shape) != 3:
        raise ValueError(f"Features with shape {features.shape} not supported")

    _, height, width = features.shape
    features_np = rearrange(features.detach().cpu().numpy(), "dim h w -> (h w) dim")

    # Apply PCA to get the first 3 components
    pca = PCA(n_components=3)
    features_pca = pca.fit_transform(features_np)

    # Normalize to [0, 255] for RGB
    scaler = MinMaxScaler(feature_range=(0, 255))
    features_rgb = scaler.fit_transform(features_pca).astype(np.uint8)  # Shape: [P, 3]

    return rearrange(features_rgb, "(h w) c -> h w c", h=height, w=width)[None, ...]


def visualize_features(features: torch.Tensor) -> List[Image.Image]:
    return [Image.fromarray(features_to_images(feats)) for feats in features]
