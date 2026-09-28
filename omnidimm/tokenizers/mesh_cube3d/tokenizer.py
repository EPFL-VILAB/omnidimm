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
### PIECES OF CODE FROM CUBE_3D REPOSITORY (https://github.com/Roblox/cube)

import os
from typing import Dict, Optional, Tuple
from warnings import warn

import torch
import trimesh
from hydra import compose, initialize
from hydra.utils import instantiate

from omnidimm.tokenizers._loading import load_checkpoint_with_diagnostics
from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.mesh_cube3d.cube3d.utils import (
    load_config,
    parse_structured,
    select_device,
)
from omnidimm.tokenizers.mesh_cube3d.cube3d.model.autoencoder.one_d_autoencoder import OneDAutoEncoder


class MeshCube3DTokenizer(Tokenizer):
    def __init__(
        self,
        quantizer: OneDAutoEncoder,
        quantizer_checkpoint: Optional[str] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.quantizer = quantizer

        if quantizer_checkpoint and os.path.isfile(quantizer_checkpoint):
            load_checkpoint_with_diagnostics(self.quantizer, quantizer_checkpoint)
            loaded_quantizer = True
            print("Loaded mesh cube3d quantizer")
        else:
            warn("No mesh cube3d quantizer checkpoint provided, model not loaded!")
            loaded_quantizer = False

        # Ensure that quantizer is in eval mode
        self.quantizer.eval()

        self.is_loaded = loaded_quantizer

    @torch.no_grad()
    def tokenize(
        self,
        inp: Dict[str, torch.Tensor],
    ) -> Tuple[torch.LongTensor, Optional[torch.Tensor]]:
        point_cloud = inp["data"]

        output = self.quantizer.encode(point_cloud)
        tokens = output[3]["indices"]

        return tokens, None

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.LongTensor,
        centers: torch.Tensor = None,
        resolution_base: float = 8.0,
        chunk_size: int = 100_000,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            resolution_base (float, optional): The base resolution for geometry extraction. Defaults to 8.0.
            chunk_size (int, optional): The chunk size for processing. Defaults to 100,000.
        """

        shape_ids = (
            tokens[:, : self.quantizer.cfg.num_encoder_latents, ...]
            .clamp_(0, self.quantizer.cfg.num_codes - 1)
            .view(-1, self.quantizer.cfg.num_encoder_latents)
        )
        latents = self.quantizer.decode_indices(shape_ids)

        return {"data": latents.to(tokens.device)}

    def infer_mesh(
        self,
        latents: torch.Tensor,
        resolution_base: float = 8.0,
        chunk_size: int = 100_000,
    ):
        mesh_v_f, _ = self.quantizer.extract_geometry(
            latents,
            resolution_base=resolution_base,
            chunk_size=chunk_size,
            use_warp=True,
        )
        num_batches = len(mesh_v_f)
        meshes = []
        for idx in range(num_batches):
            vertices, faces = mesh_v_f[idx][0], mesh_v_f[idx][1]
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            meshes.append(mesh)

        return meshes
