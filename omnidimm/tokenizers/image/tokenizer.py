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
"""
File used to tokenize images and its camera position using Plucker rays.

Tokenizer adapted from
https://github.com/jasonyzhang/RayDiffusion/blob/main/ray_diffusion/model/diffuser.py

Feature extractor adapted from
https://github.com/jasonyzhang/RayDiffusion/blob/main/ray_diffusion/model/feature_extractors.py
"""

from typing import Dict, Optional, Tuple

import torch
from einops import rearrange
from loguru import logger

from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.image.data import PosedImage
from omnidimm.tokenizers.nn.divae import DiVAE


class PosedImageTokenizer(Tokenizer):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        num_tokens: int,
        tokens_dims: int,
        append_ndc: bool,
        pretrained_model: str,
        timesteps: int,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.ray_dim = 6

        self.append_ndc = append_ndc

        self.timesteps = timesteps

        self.divae_model = DiVAE.from_pretrained(pretrained_model)
        logger.success(f"Successfully loaded DiVAE from pretrained {pretrained_model}")

        # Make some attributes and methods from divae_model visible
        self.noise_scheduler = self.divae_model.noise_scheduler
        self.encode = self.divae_model.encode
        self.decode_quant = self.divae_model.decode_quant
        self.autoencode = self.divae_model.autoencode

        self.is_loaded = True

        assert num_tokens == self.divae_model.quantize.codebook_size, (
            f"Number of tokens in config {num_tokens} does not coincide with pretrained model "
            f"quantizer codebook size of {self.divae_model.quantize.codebook_size}. "
            "Change the configuration value or the pretrained model."
        )
        assert tokens_dims == self.divae_model.quantize.input_dim, (
            f"Token dimension in config {tokens_dims} does not coincide with pretrained model "
            f"quantizer codebook dimension of {self.divae_model.quantize.input_dim}. "
            "Change the configuration value or the pretrained model."
        )

        assert patch_size == self.divae_model.encoder.P_W, (
            f"Patch size in config {patch_size} does not coincide with pretrained model patch "
            f"size along width dimension of {self.divae_model.encoder.P_W}. "
            "Change the configuration value or the pretrained model."
        )
        assert patch_size == self.divae_model.encoder.P_H, (
            f"Patch size in config {patch_size} does not coincide with pretrained model patch "
            f"size along height dimension of {self.divae_model.encoder.P_H}. "
            "Change the configuration value or the pretrained model."
        )

        self.image_size = image_size
        assert image_size % patch_size == 0, "Image size must be divisible by patch size."

        self.patch_size = patch_size

        self.centers_dim = self.ray_dim
        if self.append_ndc:
            self.centers_dim += 2

    @property
    def quantizer(self):
        return self.divae_model

    @property
    def quantize(self):
        return self.divae_model.quantize

    def get_batched_views(self, inp: PosedImage) -> Tuple[torch.Tensor, Optional[int]]:
        if len(inp["images"].shape) == 4:
            num_views = None
            images = inp["images"]
        elif len(inp["images"].shape) == 5:
            # Images contain several views per sample. Consider them in the batch size dimension.
            num_views = inp["images"].shape[1]
            images = rearrange(inp["images"], "b views c h w -> (b views) c h w")
        else:
            raise ValueError(
                f"Input PosedImage with images having shape {inp['images'].shape} not supported"
            )
        return images, num_views

    def forward(self, inp: PosedImage, *args, **kwargs) -> Dict[str, torch.Tensor]:
        images, _ = self.get_batched_views(inp)
        dec, code_loss = self.divae_model(x=images, *args, **kwargs)
        return {"pred": dec, "code_loss": code_loss}

    @torch.no_grad()
    def tokenize(self, inp: PosedImage, *args, **kwargs) -> Tuple[torch.LongTensor, torch.Tensor]:
        images, num_views = self.get_batched_views(inp)

        _, _, tokens_grid = self.divae_model.encode(images)

        if num_views is None:
            tokens = rearrange(tokens_grid, "b patch_h patch_w -> b (patch_h patch_w)")
            centers = rearrange(inp["rays"], "b dim patch_h patch_w -> b (patch_h patch_w) dim")
        else:
            tokens = rearrange(
                tokens_grid,
                "(b views) patch_h patch_w -> b views (patch_h patch_w)",
                views=num_views,
            )
            centers = rearrange(
                inp["rays"], "b views dim patch_h patch_w -> b views (patch_h patch_w) dim"
            )

        batch_size_centers, *_, centers_dim = centers.shape
        batch_size = tokens.shape[0]

        assert batch_size_centers == batch_size and centers_dim == self.centers_dim

        return tokens, centers  # type: ignore

    @torch.no_grad()
    def decode_tokens(
        self, tokens: torch.LongTensor, centers: Optional[torch.Tensor] = None, *args, **kwargs
    ) -> Dict[str, torch.Tensor]:
        batch_size = tokens.shape[0]

        image_size = kwargs.pop("image_size", self.image_size)
        num_patches = image_size // self.patch_size

        if len(tokens.shape) == 2:
            tokens_grid = rearrange(
                tokens,
                "b (patch_h patch_w) -> b patch_h patch_w",
                patch_h=num_patches,
                patch_w=num_patches,
            )
            num_views = None
        elif len(tokens.shape) == 3:
            # Tokens contain several views per sample. Consider them in the batch size dimension.
            batch_size, num_views, _ = tokens.shape
            tokens_grid = rearrange(
                tokens,
                "b views (patch_h patch_w) -> (b views) patch_h patch_w",
                b=batch_size,
                views=num_views,
                patch_h=num_patches,
                patch_w=num_patches,
            )
        else:
            raise ValueError(f"Input tokens having shape {tokens.shape} not supported")

        if "timesteps" not in kwargs:
            kwargs["timesteps"] = self.timesteps

        dec = self.divae_model.decode_tokens(tokens_grid, image_size=image_size, *args, **kwargs)

        if num_views is not None:
            _, *last_dims = dec.shape
            dec = dec.view(
                batch_size,
                num_views,
                *last_dims,
            )
        return {"pred": dec}
