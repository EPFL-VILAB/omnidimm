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
from typing import Dict, Optional, Tuple
from warnings import warn

import torch
import torch.nn.functional as F

from omnidimm.tokenizers._loading import load_checkpoint_with_diagnostics
from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.nn.vqvae import VQVAE
from omnidimm.tokenizers.voxel_grid.data import VoxelGrid

class Voxel3DVQVAETokenizer(Tokenizer):
    def __init__(
        self,
        quantizer: VQVAE,
        quantizer_checkpoint: Optional[str] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.quantizer = quantizer

        if quantizer_checkpoint and os.path.isfile(quantizer_checkpoint):
            load_checkpoint_with_diagnostics(self.quantizer, quantizer_checkpoint)
            loaded_quantizer = True
            print("Loaded voxel 3dvqvae quantizer")
        else:
            warn("No voxel 3dvqvae quantizer checkpoint provided, model not loaded!")
            loaded_quantizer = False

        # Ensure that quantizer is in eval mode
        self.quantizer.eval()

        self.is_loaded = loaded_quantizer

    @torch.no_grad()
    def tokenize(
        self,
        inp: Dict[str, torch.Tensor],
    ) -> Tuple[torch.LongTensor, Optional[torch.Tensor]]:
        voxels = inp["voxels"]  # (B, 1, H, W, D)

        # Squeeze the blank dimension
        voxel_tokens = self.quantizer.tokenize(voxels).squeeze(1)  # (B, Q_H, Q_W, Q_D)

        # # Aligned centers
        xs = torch.linspace(-1, 1, voxel_tokens.shape[1] + 1)
        xs = xs[:-1] + (xs[1] - xs[0]) / 2

        ys = torch.linspace(-1, 1, voxel_tokens.shape[2] + 1)
        ys = ys[:-1] + (ys[1] - ys[0]) / 2

        zs = torch.linspace(-1, 1, voxel_tokens.shape[3] + 1)
        zs = zs[:-1] + (zs[1] - zs[0]) / 2

        positions = (
            torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij")).reshape(3, -1).T
        )  # (N, 3)
        positions = positions.unsqueeze(0).repeat(voxel_tokens.shape[0], 1, 1)  # (B, N, 3)
        voxel_tokens = voxel_tokens.flatten(start_dim=1).long()  # (B, N)

        return voxel_tokens, positions.to(voxels.device)

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.LongTensor,  # (B, N)
        centers: torch.Tensor,  # (B, N, 3)
    ) -> Dict[str, torch.Tensor]:

        # In the earlier code, we assumed cubic patches i.e. x,y,z all have the same resolution
        # Here we'll try and relax that assumption.
        # Assume that:
        # 1. We have all tokens and centers (decoding doesnt work regardless otherwise)
        # 2. The centers and tokens are aligned

        # What we can do then to get the size for each axis is to get the unique values
        # in the centers tensor for each axis

        # A concern might be the performance of np.unique. If it's too slow an alternative might be
        # to get the smallest gap between the centers and use that as the resolution for each axis

        voxels_out = []
        for tok, cent in zip(tokens, centers):
            # Unique values method:
            x_size = torch.unique(cent[:, 0]).shape[0]
            y_size = torch.unique(cent[:, 1]).shape[0]
            z_size = torch.unique(cent[:, 2]).shape[0]

            # Map centers from [-1, 1] to [0, token_grid_res - 1]
            centers_scaled = torch.clone(cent)
            centers_scaled[:, 0] = torch.round((cent[:, 0] + 1) / 2 * (x_size - 1))
            centers_scaled[:, 1] = torch.round((cent[:, 1] + 1) / 2 * (y_size - 1))
            centers_scaled[:, 2] = torch.round((cent[:, 2] + 1) / 2 * (z_size - 1))

            x_idx, y_idx, z_idx = centers_scaled.T.long()
            voxel_token_grid = torch.zeros([x_size, y_size, z_size]).long().to(tok.device)
            voxel_token_grid[x_idx, y_idx, z_idx] = tok
            voxel_token_grid = voxel_token_grid[None, ...]  # (1, x_size, y_size, z_size)

            voxels = self.quantizer.decode_tokens(voxel_token_grid.to(tok.device))

            voxels_out.append(voxels.squeeze(0))

        voxels_out = torch.stack(voxels_out)

        return {"voxels": voxels_out.to(tokens.device)}
