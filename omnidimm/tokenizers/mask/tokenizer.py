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
File used to tokenize segmentation masks and its camera position using Plucker rays.
"""

from typing import Dict, Optional, Tuple

import torch
from einops import rearrange
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.image.data import PosedImage
from omnidimm.tokenizers.nn.vqvae import VQVAE
from omnidimm.utils.distributed import is_main_process


class PosedMaskTokenizer(Tokenizer):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        num_tokens: int,
        tokens_dims: int,
        append_ndc: bool,
        pretrained_model: str,
        ray_dim: int = 6,
        use_pretrained: Optional[bool] = True,
        coef_ema_dead_code: Optional[float] = None,
        total_batch_size: Optional[int] = None,
        vqvae_model: Optional[DictConfig] = None,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.append_ndc = append_ndc

        if use_pretrained:
            self.vqvae_model = VQVAE.from_pretrained(pretrained_model)
            if is_main_process():
                logger.success(f"Successfully loaded VQVAE from pretrained {pretrained_model}")
        else:
            assert vqvae_model is not None, "If not using pretrained model, must provide a config"
            if total_batch_size is not None:
                assert (
                    coef_ema_dead_code is not None
                ), "If not using pretrained model, must provide coef_ema_dead_code"
                self.vqvae_model = instantiate(
                    vqvae_model,
                    coef_ema_dead_code=coef_ema_dead_code,
                    total_batch_size=total_batch_size,
                )
            else:
                if is_main_process():
                    logger.warning(
                        "If not using pretrained model, it is recommended to "
                        "provide total_batch_size. "
                        "Otherwise, threshold_ema_dead_code will be set to the default value."
                        "This does not affect inference, but it may affect training."
                    )
                self.vqvae_model = instantiate(vqvae_model)
            if is_main_process():
                logger.success("Created VQVAE model initialized from scratch")

        self.is_loaded = True

        assert num_tokens == self.vqvae_model.quantize.codebook_size, (
            f"Number of tokens in config {num_tokens} does not coincide with pretrained model "
            f"quantizer codebook size of {self.vqvae_model.quantize.codebook_size}. "
            "Change the configuration value or the pretrained model."
        )
        assert tokens_dims == self.vqvae_model.quantize.input_dim, (
            f"Token dimension in config {tokens_dims} does not coincide with pretrained model "
            f"quantizer codebook dimension of {self.vqvae_model.quantize.input_dim}. "
            "Change the configuration value or the pretrained model."
        )

        assert patch_size == self.vqvae_model.encoder.P_W, (
            f"Patch size in config {patch_size} does not coincide with pretrained model patch "
            f"size along width dimension of {self.vqvae_model.encoder.P_W}. "
            "Change the configuration value or the pretrained model."
        )
        assert patch_size == self.vqvae_model.encoder.P_H, (
            f"Patch size in config {patch_size} does not coincide with pretrained model patch "
            f"size along height dimension of {self.vqvae_model.encoder.P_H}. "
            "Change the configuration value or the pretrained model."
        )
        if image_size != self.vqvae_model.image_size and is_main_process():
            logger.warning(
                f"Image size in config {image_size} does not coincide with pretrained model image "
                f"size of {self.vqvae_model.image_size}."
            )

        assert image_size % patch_size == 0, "Image size must be divisible by patch size."

        self.num_patches = image_size // patch_size

        self.centers_dim = ray_dim
        if self.append_ndc:
            self.centers_dim += 2

    @property
    def quantizer(self):
        return self.vqvae_model

    @property
    def quantize(self):
        return self.vqvae_model.quantize

    def get_batched_views(self, inp: PosedImage) -> Tuple[torch.Tensor, int, Optional[int]]:
        if len(inp["images"].shape) == 4:
            images = inp["images"]
            batch_size = inp["images"].shape[0]
            num_views = None
        elif len(inp["images"].shape) == 5:
            # Images contain several views per sample. Consider them in the batch size dimension.
            batch_size, num_views, *_ = inp["images"].shape
            images = rearrange(inp["images"], "b views c h w -> (b views) c h w")
        else:
            raise ValueError(
                f"Input PosedImage with images having shape {inp['images'].shape} not supported"
            )
        return images, batch_size, num_views

    def forward(self, inp: PosedImage, *args, **kwargs) -> Dict[str, torch.Tensor]:
        images, *_ = self.get_batched_views(inp)
        dec, code_loss = self.vqvae_model(images, *args, **kwargs)
        return {"pred": dec, "code_loss": code_loss}

    @torch.no_grad()
    def tokenize(self, inp: PosedImage, *args, **kwargs) -> Tuple[torch.LongTensor, torch.Tensor]:
        images, batch_size, num_views = self.get_batched_views(inp)
        _, _, tokens_grid = self.vqvae_model.encode(images)

        if num_views is None:
            tokens = rearrange(tokens_grid, "b patch_h patch_w -> b (patch_h patch_w)")
            centers = rearrange(inp["rays"], "b dim patch_h patch_w -> b (patch_h patch_w) dim")
        else:
            tokens = rearrange(
                tokens_grid,
                "(b views) patch_h patch_w -> b views (patch_h patch_w)",
                b=batch_size,
            )
            centers = rearrange(
                inp["rays"], "b views dim patch_h patch_w -> b views (patch_h patch_w) dim"
            )

        batch_size_centers, *_, centers_dim = centers.shape
        assert batch_size_centers == batch_size and centers_dim == self.centers_dim

        return tokens, centers

    @torch.no_grad()
    def decode_tokens(
        self, tokens: torch.LongTensor, centers: Optional[torch.Tensor] = None, *args, **kwargs
    ) -> Dict[str, torch.Tensor]:
        batch_size = tokens.shape[0]
        if len(tokens.shape) == 2:
            tokens_grid = rearrange(
                tokens,
                "b (patch_h patch_w) -> b patch_h patch_w",
                patch_h=self.num_patches,
                patch_w=self.num_patches,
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
                patch_h=self.num_patches,
                patch_w=self.num_patches,
            )
        else:
            raise ValueError(f"Input tokens having shape {tokens.shape} not supported")

        dec = self.vqvae_model.decode_tokens(tokens_grid, *args, **kwargs)

        if num_views is not None:
            _, *last_dims = dec.shape
            dec = dec.view(
                batch_size,
                num_views,
                *last_dims,
            )

        # Apply sigmoid to the output logits
        # This is not applied in forward as losses expect logits to avoid numerical issues
        dec = torch.sigmoid(dec)

        return {"pred": dec}
