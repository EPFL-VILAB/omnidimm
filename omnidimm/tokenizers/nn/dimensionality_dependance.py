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
from typing import Callable, Dict

import torch.nn.functional as F
from torch import Tensor, nn


class Dim(Enum):
    ONE_D = 1
    TWO_D = 2
    THREE_D = 3


conv_classes: Dict[Dim, type] = {
    Dim.ONE_D: nn.Conv1d,
    Dim.TWO_D: nn.Conv2d,
    Dim.THREE_D: nn.Conv3d,
}

conv_funcs: Dict[Dim, Callable] = {
    Dim.ONE_D: F.conv1d,
    Dim.TWO_D: F.conv2d,
    Dim.THREE_D: F.conv3d,
}

avg_pool_funcs: Dict[Dim, Callable] = {
    Dim.ONE_D: F.avg_pool1d,
    Dim.TWO_D: F.avg_pool2d,
    Dim.THREE_D: F.avg_pool3d,
}

einops_axes_str: Dict[Dim, str] = {
    Dim.ONE_D: "l",
    Dim.TWO_D: "h w",
    Dim.THREE_D: "h w l",
}

interp_modes: Dict[Dim, str] = {
    Dim.ONE_D: "linear",
    Dim.TWO_D: "bicubic",
    Dim.THREE_D: "trilinear",
}
