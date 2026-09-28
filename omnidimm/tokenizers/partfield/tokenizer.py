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

import numpy as np
import torch
import trimesh
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from einops import rearrange
from hydra import compose, initialize
from hydra.utils import instantiate
from plyfile import PlyData, PlyElement
from safetensors.torch import load_model

from omnidimm.data.geometry import load_trimesh, normalize_trimesh, prepare_trimesh_mesh
from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.nn.divae import DiVAE
from omnidimm.tokenizers.partfield.data import ObjaversePartFieldDataset
from omnidimm.tokenizers.partfield.utils import (
    partfield_mesh_preprocessing,
    prepare_mesh_no_bleed,
    prepare_scene_no_bleed,
)
from omnidimm.utils.tensors import unwrap


class PartfieldTokenizer(Tokenizer):
    def __init__(
        self,
        quantizer: DiVAE,
        input_size_decode: int,
        num_decode_timesteps: int,
        decode_noise_schedule: SchedulerMixin,
        quantizer_checkpoint: Optional[str] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.quantizer = quantizer

        self.input_size_decode = input_size_decode
        self.num_decode_timesteps = num_decode_timesteps
        self.decode_noise_schedule = decode_noise_schedule

        if quantizer_checkpoint and os.path.isfile(quantizer_checkpoint):
            # `weights_only=False` is required because the .pth contains numpy
            # objects (training metadata pickled alongside the model state).
            # Torch 2.6+ defaults `weights_only=True`, which rejects them.
            checkpoint = torch.load(quantizer_checkpoint, map_location="cpu", weights_only=False)
            self.quantizer.load_state_dict(checkpoint["model"])

            loaded_quantizer = True
            print("Loaded partfield quantizer")
        else:
            warn("No partfield quantizer checkpoint provided, model not loaded!")
            loaded_quantizer = False

        # Ensure that quantizer is in eval mode
        self.quantizer.eval()

        self.is_loaded = loaded_quantizer

        self.views = 3  # Assuming 3 "views" (each one triplane) as per the original context
        self.patch_size = self.quantizer.patch_size

    @torch.no_grad()
    def tokenize(
        self,
        inp: Dict[str, torch.Tensor],
    ) -> Tuple[torch.LongTensor, Optional[torch.Tensor]]:

        b, views, c, h, w = inp["images"].shape

        assert views == self.views, "Partfield tokenizer expects 3 views per sample"

        images = rearrange(inp["images"], "b views c h w -> (b views) c h w")

        tokens = unwrap(self.quantizer).tokenize(images)  # ((B, views), Q)

        # shape: (B, N) == (B, (views, Q))
        tokens = rearrange(tokens, "(b views) qh qw -> b (views qh qw)", b=b, views=views).long()

        return tokens, None

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.LongTensor,  # (B, N)
        **kwargs,
    ) -> Dict[str, torch.Tensor]:

        quant_size = self.input_size_decode // self.patch_size

        tokens = rearrange(
            tokens,
            "b (views qh qw) -> (b views) qh qw",
            views=self.views,
            qh=quant_size,
            qw=quant_size,
        )

        scheduler = kwargs.get("decode_noise_schedule", self.decode_noise_schedule)
        timesteps = kwargs.get("num_decode_timesteps", self.num_decode_timesteps)
        input_size_decode = kwargs.get("input_size_decode", self.input_size_decode)

        output = unwrap(self.quantizer).decode_tokens(
            tokens=tokens,
            orig_res=None,  # self.quantizer.image_size, # Wasn't trained with conditioning
            scheduler=scheduler,
            timesteps=timesteps,
            image_size=input_size_decode,
        )

        recon_planes = rearrange(output, "(b views) c h w -> b views c h w", views=self.views)

        return {"images": recon_planes}
