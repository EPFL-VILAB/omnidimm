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
from collections import OrderedDict

import numpy as np
import torch
from accelerate import Accelerator
from hydra.utils import instantiate
from tqdm import tqdm

import omnidimm.tokenizers.ulip.adapted_ulip.models.ULIP_models as ulip_models
from omnidimm.data.dataset import ObjaverseDataset
from omnidimm.tokenizers.point_cloud.data import ObjaversePointCloudDataset
from omnidimm.tokenizers.ulip.adapted_ulip.models.ULIP_models import ULIP2_WITH_OPENCLIP
from omnidimm.tokenizers.ulip.adapted_ulip.utils import utils as utils_file
from omnidimm.tokenizers.ulip.adapted_ulip.utils.tokenizer import SimpleTokenizer


def pc_norm(pc: torch.Tensor) -> torch.Tensor:
    """pc: NxC, return NxC"""
    centroid = torch.mean(pc, dim=0)
    pc = pc - centroid
    m = torch.max(torch.sqrt(torch.sum(pc**2, dim=1)))
    pc = pc / m
    return pc


def init_ulip_model(ulip_model_name, ulip_model_checkpoint) -> ULIP2_WITH_OPENCLIP:
    """Initialize the model if not already done."""
    ckpt = torch.load(ulip_model_checkpoint, map_location="cpu")
    state_dict = OrderedDict()
    for k, v in ckpt["state_dict"].items():
        state_dict[k.replace("module.", "")] = v

    model = getattr(ulip_models, ulip_model_name)(args={})
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    return model
