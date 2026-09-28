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
File used to tokenize features and its camera position using Plucker rays.

Feature extractor model loading adapted from:
https://github.com/apple/ml-4m/blob/main/save_vq_tokens.py
"""

import warnings
from typing import Dict, Optional, Tuple

import torch
from einops import rearrange, repeat
from loguru import logger

from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.features.clip import clip
from omnidimm.tokenizers.image.data import PosedImage
from omnidimm.tokenizers.nn.vqvae import VQVAE


class PosedFeatureTokenizer(Tokenizer):
    def __init__(
        self,
        feature_extractor: str,
        image_size: int,
        patch_size: int,
        num_tokens: int,
        tokens_dims: int,
        append_ndc: bool,
        pretrained_model: str,
        ray_dim: Optional[int] = 6,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor

        if "DINOv2-B14" in self.feature_extractor:
            # Temporarily ignore warnings as DINOv2 model loading throws some regarding xformers
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                feature_extractor_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        elif self.feature_extractor == "CLIP-B16":
            feature_extractor_model = clip.load("ViT-B/16", device="cpu", jit=False)[0].visual
        else:
            raise ValueError(f"Feature extractor {self.feature_extractor} not supported")

        assert isinstance(feature_extractor_model, torch.nn.Module)
        self.feature_extractor_model: torch.nn.Module = feature_extractor_model.eval()

        self.vqvae_model = VQVAE.from_pretrained(pretrained_model)
        logger.success(f"Successfully loaded VQVAE from pretrained {pretrained_model}")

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
        assert patch_size == self.feature_extractor_model.patch_size, (
            f"Patch size in config {patch_size} does not coincide with "
            "pretrained {self.feature_extractor} feature extractor"
            f" patch size of {self.feature_extractor_model.patch_size}. "
            "Change the configuration value or the pretrained feature extractor."
        )

        assert image_size % patch_size == 0, "Image size must be divisible by patch size."

        self.num_patches = image_size // patch_size

        if ray_dim is not None:
            self.centers_dim = ray_dim
            if append_ndc:
                self.centers_dim += 2
        else:
            self.centers_dim = None

    @property
    def quantizer(self):
        return self.vqvae_model

    @torch.no_grad()
    def obtain_features(self, images: torch.Tensor) -> torch.Tensor:
        *_, H, W = images.shape
        if "CLIP" in self.feature_extractor:
            P_H, P_W = self.feature_extractor_model.conv1.kernel_size
            N_H, N_W = H // P_H, W // P_W
            features = self.feature_extractor_model(images, return_final_tokens_no_cls=True)
            features = rearrange(features, "b (nh nw) d -> b d nh nw", nh=N_H, nw=N_W)
        elif "DINO" in self.feature_extractor:
            features = self.feature_extractor_model(images, is_training=True)
            if "global" in self.feature_extractor:
                features = features["x_norm_clstoken"]
                features = features.unsqueeze(2).unsqueeze(2)
            else:
                features = features["x_norm_patchtokens"]
                P_H, P_W = self.feature_extractor_model.patch_embed.proj.kernel_size
                N_H, N_W = H // P_H, W // P_W
                features = rearrange(features, "b (nh nw) d -> b d nh nw", nh=N_H, nw=N_W)
        else:
            raise ValueError(f"Feature extractor {self.feature_extractor} not supported")
        return features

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
        features = self.obtain_features(images)
        dec, code_loss = self.vqvae_model(input_clean=features, *args, **kwargs)
        return {"pred": dec, "code_loss": code_loss}

    @torch.no_grad()
    def tokenize(
        self, inp: PosedImage, *args, **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        images, batch_size, num_views = self.get_batched_views(inp)
        features = self.obtain_features(images)

        return self._tokenize_feature_maps(
            features, inp["rays"], batch_size=batch_size, num_views=num_views
        )

    @torch.no_grad()
    def tokenize_features(
        self,
        features: torch.Tensor,
        rays: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Tokenize feature maps that were generated and saved separately."""
        if features.ndim == 3:
            features = features.unsqueeze(0)
            batch_size, num_views = features.shape[0], None
        elif features.ndim == 4:
            batch_size, num_views = features.shape[0], None
        elif features.ndim == 5:
            batch_size, num_views = features.shape[:2]
            features = rearrange(features, "b views c h w -> (b views) c h w")
        else:
            raise ValueError(
                "precomputed feature maps must have shape (C, H, W), (B, C, H, W), or "
                f"(B, V, C, H, W); got {tuple(features.shape)}"
            )
        return self._tokenize_feature_maps(
            features, rays, batch_size=batch_size, num_views=num_views
        )

    def _tokenize_feature_maps(
        self,
        features: torch.Tensor,
        rays: torch.Tensor,
        *,
        batch_size: int,
        num_views: Optional[int],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply the VQ codec and arrange its output with the matching camera rays."""
        _, _, unarranged_tokens = self.vqvae_model.encode(features)

        if "global" in self.feature_extractor:
            tokens, centers = self._rearrange_global_tokens(
                global_tokens=unarranged_tokens,
                rays=rays,
                batch_size=batch_size,
                num_views=num_views,
            )
        else:
            tokens, centers = self._rearrange_tokens_grid(
                tokens_grid=unarranged_tokens,
                rays=rays,
                batch_size=batch_size,
                num_views=num_views,
            )

        if self.centers_dim is not None:
            assert centers is not None, (
                "Centers should not be None if centers_dim is not None. "
                "Check the input rays in PosedImage."
            )
            batch_size_centers, *_, centers_dim = centers.shape
            logger.debug(f"Centers shape {centers.shape}.")
            assert (
                batch_size_centers == batch_size
            ), f"Batch size of centers {batch_size_centers} does not match tokens {batch_size}."
            assert (
                centers_dim == self.centers_dim
            ), f"Centers dimension {centers_dim} does not match expected {self.centers_dim}."
        return tokens, centers

    def _rearrange_global_tokens(
        self,
        global_tokens: torch.Tensor,
        rays: torch.Tensor,
        batch_size: int,
        num_views: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if num_views is None:
            tokens = global_tokens.squeeze((-2, -1))

            if self.centers_dim is not None:
                # For global feature extractors, average the rays
                # Only take first 3 dimensions of rays as the other components are zero
                # when averaging Plucker rays.
                centers = rays[:, :3].mean(dim=(-2, -1))
                # Repeat the centers for each of the tokens
                centers = repeat(centers, "b dim -> b num_tokens dim", num_tokens=tokens.shape[-1])
            else:
                centers = None
        else:
            tokens = rearrange(
                global_tokens.squeeze((-2, -1)),
                "(b views) tokens -> b views tokens",
                b=batch_size,
            )
            if self.centers_dim is not None:
                # For global feature extractors, average the rays
                # Only take first 3 dimensions of rays as the other components are zero
                # when averaging Plucker rays.
                centers = rays[:, :, :3].mean(dim=(-2, -1))
                # Repeat the centers for each of the tokens
                centers = repeat(
                    centers, "b views dim -> b views num_tokens dim", num_tokens=tokens.shape[-1]
                )
            else:
                centers = None

        return tokens, centers

    def _rearrange_tokens_grid(
        self,
        tokens_grid: torch.Tensor,
        rays: torch.Tensor,
        batch_size: int,
        num_views: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if num_views is None:
            tokens = rearrange(tokens_grid, "b patch_h patch_w -> b (patch_h patch_w)")
            centers = rearrange(rays, "b dim patch_h patch_w -> b (patch_h patch_w) dim")
        else:
            tokens = rearrange(
                tokens_grid,
                "(b views) patch_h patch_w -> b views (patch_h patch_w)",
                b=batch_size,
            )
            centers = rearrange(
                rays, "b views dim patch_h patch_w -> b views (patch_h patch_w) dim"
            )

        return tokens, centers

    def _rearrange_tokens_to_grid(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_views: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(tokens.shape) == 2:
            num_views = None
            tokens_grid = rearrange(
                tokens,
                "b (patch_h patch_w) -> b patch_h patch_w",
                patch_h=self.num_patches,
                patch_w=self.num_patches,
            )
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

        return tokens_grid, num_views

    @torch.no_grad()
    def decode_tokens(self, tokens: torch.LongTensor, *args, **kwargs) -> Dict[str, torch.Tensor]:
        batch_size = tokens.shape[0]
        if "global" in self.feature_extractor:
            # Global tokens come back from `_rearrange_global_tokens` as
            # `(B, num_tokens)` or `(B, V, num_tokens)` — they're already
            # 1-D per sample (the encoder squeezed the 1×1 spatial dims
            # at line 178). Unsqueezing here to (..., 1, 1) made the
            # quantizer's `indices_to_embedding` see a 5-D index tensor
            # → its `rearrange "b h w c -> b c h w"` blew up with
            # "Index tensor must have the same number of dimensions as
            # input tensor". Pass the tokens through as-is and let the
            # quantizer's 1-D path handle it.
            tokens_grid = tokens
            num_views = tokens.shape[1] if len(tokens.shape) == 3 else None
        else:
            tokens_grid, num_views = self._rearrange_tokens_to_grid(
                tokens=tokens,
                batch_size=batch_size,
            )
        dec = self.vqvae_model.decode_tokens(tokens_grid, *args, **kwargs)

        if num_views is not None:
            _, *last_dims = dec.shape
            dec = dec.view(
                batch_size,
                num_views,
                *last_dims,
            )
        return {"pred": dec}
