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
"""The ``Tokenizer`` interface implemented by every codec.

``tokenize`` and ``decode_tokens`` handle modality tokens; ``is_loaded`` reports checkpoint state.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class Tokenizer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_loaded = False

    def forward(self, inp: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def tokenize(self, inp: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.Tensor,
        centers: Optional[torch.Tensor],
        *args,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError
