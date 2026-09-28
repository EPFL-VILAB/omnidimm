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
import torch.nn.functional as F
from torch import nn

from omnidimm.utils.misc import get_filtered_kwargs


class PerceptualLoss(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # No transform by default
        self.percept_transform = lambda x: x


class SmoothL1Loss(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SmoothL1Loss, self).__init__()
        self.loss_fn = nn.SmoothL1Loss(*args, **get_filtered_kwargs(nn.SmoothL1Loss, kwargs))

    def forward(self, pred, target):
        return self.loss_fn(pred, target)


class MSELoss(nn.Module):
    def __init__(self, *args, **kwargs):
        super(MSELoss, self).__init__()
        self.loss_fn = nn.MSELoss(*args, **get_filtered_kwargs(nn.MSELoss, kwargs))

    def forward(self, pred, target):
        return self.loss_fn(pred, target)


class BinaryCrossEntropyLoss(nn.Module):
    def __init__(self, *args, **kwargs):
        super(BinaryCrossEntropyLoss, self).__init__()

    def forward(self, pred, target):
        return F.binary_cross_entropy_with_logits(pred, target)
