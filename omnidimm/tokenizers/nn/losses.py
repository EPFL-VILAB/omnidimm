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
from enum import Enum

import torch
import torch.nn.functional as F
from einops import rearrange


class LossType(Enum):
    l2 = "l2"
    l1 = "l1"
    bce_logits = "bce_logits"
    focal_bce_logits = "focal_bce_logits"
    cosine_1d = "cosine_1d"


class LossFunctions:
    def __init__(self, loss_type: LossType, device, **kwargs):
        self.loss_type = loss_type
        self.loss_args = kwargs
        self.device = device

        if "pos_weight" in self.loss_args:
            self.loss_args["pos_weight"] = torch.tensor(self.loss_args["pos_weight"]).to(
                self.device
            )

    @property
    def loss_functional(self):
        if self.loss_type == LossType.l2:
            return F.mse_loss
        elif self.loss_type == LossType.l1:
            return F.l1_loss
        elif self.loss_type == LossType.bce_logits:
            return F.binary_cross_entropy_with_logits
        elif self.loss_type == LossType.focal_bce_logits:
            return self.focal_bce_with_logits
        elif self.loss_type == LossType.cosine_1d:
            return self.cosine_1d
        else:
            raise ValueError(f"Loss type {self.loss_type} is not supported")

    def __call__(self, *args, **kwargs):
        return self.loss_functional(*args, **kwargs, **self.loss_args)

    @staticmethod
    def cosine_1d(x1, x2):
        """
        Computes the cosine similarity between two batched 1D tensors of shape (B, C, L).

        Assumes the channel dimension is the second dim by default (dim=1).

        Returns the cosine distance, 1 - cosine similarity as we want a loss.
        """
        return (
            1
            - F.cosine_similarity(
                rearrange(x1, "b c h w -> b c (h w)"),
                rearrange(x2, "b c h w -> b c (h w)"),
                dim=1,
            ).mean()
        )

    @staticmethod
    def focal_bce_with_logits(logits, targets, alpha=0.75, gamma=2.0):
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1-targets)
        loss = alpha * (1 - p_t).pow(gamma) * ce
        return loss.mean()
