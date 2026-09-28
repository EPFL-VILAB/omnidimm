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
from typing import Optional, Tuple

import numpy as np
import torch
from cosmos_tokenizer.image_lib import ImageTokenizer
from einops import rearrange
from huggingface_hub import snapshot_download
from loguru import logger

from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.image.data import PosedImage
from omnidimm.utils.misc import get_filtered_kwargs


class CosmosTokenizer(Tokenizer):
    def __init__(
        self,
        append_ndc: bool,
        pretrained_model: str,
        patch_size: int,
        num_tokens: int,
        load_decoder: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.ray_dim = 6

        self.append_ndc = append_ndc

        if not os.path.isdir(pretrained_model):
            model_name = pretrained_model.split("/")[-1]
            hf_repo = "nvidia/" + model_name
            os.makedirs(pretrained_model, exist_ok=True)
            print(f"downloading {model_name} to {pretrained_model}...")
            snapshot_download(repo_id=hf_repo, local_dir=pretrained_model)

        filtered_kwargs = get_filtered_kwargs(ImageTokenizer, kwargs)

        self.cosmos_encoder = ImageTokenizer(
            checkpoint_enc=f"{pretrained_model}/encoder.jit", **filtered_kwargs
        )
        if load_decoder:
            self.cosmos_decoder = ImageTokenizer(
                checkpoint_dec=f"{pretrained_model}/decoder.jit", **filtered_kwargs
            )
        else:
            self.cosmos_decoder = None
        logger.success(f"Successfully loaded Cosmos tokenizer from pretrained {pretrained_model}")

        self.is_loaded = True

        cosmos_quantizer = self.cosmos_encoder._enc_model.quantizer  # type: ignore
        num_tokens_model = cosmos_quantizer.implicit_codebook.shape[0]

        assert num_tokens == num_tokens_model, (
            f"Number of tokens {num_tokens} does not match model {num_tokens_model}. "
            "Please update the configuration"
        )

        self.codebook_size = num_tokens

        self.patch_size = patch_size

        self.centers_dim = self.ray_dim
        if self.append_ndc:
            self.centers_dim += 2

        # For compatibility with other scripts
        self.quantizer = cosmos_quantizer
        self.quantizer.codebook_size = self.codebook_size

    @torch.no_grad()
    def tokenize(self, inp: PosedImage, *args, **kwargs) -> Tuple[torch.LongTensor, torch.Tensor]:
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

        # Cosmos encoder can throw:
        # RuntimeError: input tensor must fit into 32-bit index math
        # which can be due to the number of elements in images being larger than 32-bit integer
        # limit, which can be solved by reducing batch size or image size
        # Note that in case several views are provided, the effective batch size is multiplied by
        # the number of views
        tokens_grid = self.cosmos_encoder.encode(images)[0]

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

        return tokens.long(), centers  # type: ignore

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.LongTensor,
        centers: Optional[torch.Tensor] = None,
        original_shape=None,
        *args,
        **kwargs,
    ):
        batch_size = tokens.shape[0]

        num_tokens = tokens.shape[-1]
        if original_shape is None:
            # Assume square image
            patches_h = np.sqrt(num_tokens)
            assert patches_h.is_integer(), f"Number of tokens {num_tokens} is not a square number"
            patches_h = int(patches_h)
            patches_w = patches_h
        else:
            patches_h = original_shape[0] // self.patch_size
            patches_w = original_shape[1] // self.patch_size

        if len(tokens.shape) == 2:
            tokens_grid = rearrange(
                tokens,
                "b (patch_h patch_w) -> b patch_h patch_w",
                patch_h=patches_h,
                patch_w=patches_w,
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
                patch_h=patches_h,
                patch_w=patches_w,
            )
        else:
            raise ValueError(f"Input tokens having shape {tokens.shape} not supported")

        assert self.cosmos_decoder is not None, "Decoder was not loaded"
        dec = self.cosmos_decoder.decode(tokens_grid, *args, **kwargs)

        if num_views is not None:
            _, *last_dims = dec.shape
            dec = dec.view(
                batch_size,
                num_views,
                *last_dims,
            )
        return {"pred": dec}
