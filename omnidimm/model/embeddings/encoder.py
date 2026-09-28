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
Embed tokens and add positional encoding to them

Code adapted from: https://github.com/apple/ml-4m/blob/main/fourm/models/encoder_embeddings.py
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch.nn.parameter import Parameter

from ..base import EncoderEmbedding
from ..blocks import build_1d_sincos_posemb, build_2d_sincos_posemb, build_nd_sincos_posemb, pair


class Dense3DEncoderEmbedding(EncoderEmbedding):
    """Embedding module for tokenized dense inputs.

    Args:
        vocab_size: Vocabulary size
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 3D sin-cos positional embeddings.
        learnable_pos_embed_hidden_dim: Hidden dimension of the learnable position embedding MLP.
        temperature: Temperature used to compute the sin-cos positional embeddings.
        centers_dim: Dimension of the centers.
    """

    def __init__(
        self,
        vocab_size: Optional[int] = None,
        dim_tokens: Optional[int] = None,
        sincos_pos_emb: bool = True,
        learnable_pos_embed_hidden_dim: int = 128,
        temperature: float = 10000.0,
        centers_dim: int = 3,
        separate_ndc: bool = False,
        patches_per_dim: Optional[Union[int, Tuple[int, int]]] = None,
        **kwargs,
    ):

        super().__init__()
        self.vocab_size = vocab_size
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.centers_dim = centers_dim

        self.separate_ndc = separate_ndc
        self.patches_per_dim = pair(patches_per_dim) if patches_per_dim is not None else None

        if self.sincos_pos_emb:
            self.temperature = temperature
        else:
            self.learnable_pos_embed_hidden_dim = learnable_pos_embed_hidden_dim

        if dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        self.dim_tokens = dim_tokens

        # Task embedding identifying from which task a given token comes from
        if self.sincos_pos_emb:
            pass
        else:
            if self.separate_ndc:
                assert self.centers_dim == 8
                assert (
                    self.patches_per_dim is not None
                ), "patches_per_dim must be provided if separate_ndc is True"
                ndc_emb = build_2d_sincos_posemb(
                    h=self.patches_per_dim[0], w=self.patches_per_dim[1], embed_dim=self.dim_tokens
                )
                self.register_buffer("ndc_emb", ndc_emb)  # self.ndc_emb is now a buffer for FSDP

            # Learnable "positional embedding" used in Point-BERT
            # https://github.com/Julie-tang00/Point-BERT/blob/master/models/Point_BERT.py#L256
            input_dim = self.centers_dim if not self.separate_ndc else self.centers_dim - 2
            self.pos_emb = nn.Sequential(
                nn.Linear(input_dim, self.learnable_pos_embed_hidden_dim),
                nn.GELU(),
                nn.Linear(self.learnable_pos_embed_hidden_dim, self.dim_tokens),
            )

        self.mod_emb = Parameter(torch.zeros(1, 1, self.dim_tokens))
        nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        if self.vocab_size is None:
            self.token_emb = None
        else:
            self.token_emb = nn.Embedding(
                num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens
            )

    def compute_pos_emb(self, centers: torch.Tensor, B: int) -> torch.Tensor:
        if self.sincos_pos_emb:
            # Shape (D/6,)
            assert self.dim_tokens is not None

            offset = self.dim_tokens % (self.centers_dim * 2)
            pos_dim = self.dim_tokens // (self.centers_dim * 2)

            omega = torch.arange(pos_dim, dtype=torch.float32, device=centers.device) / pos_dim
            omega = 1.0 / (self.temperature**omega)

            outs = [
                torch.einsum("bn,d->bnd", [centers[..., dim], omega])
                for dim in range(self.centers_dim)
            ]
            sincos = []
            for out in outs:
                sincos.extend([torch.sin(out), torch.cos(out)])
            pos_emb = torch.cat(sincos, dim=-1)

            if offset > 0:
                pad = torch.zeros(
                    pos_emb.shape[0],
                    pos_emb.shape[1],
                    offset,
                    dtype=pos_emb.dtype,
                    device=pos_emb.device,
                )
                pos_emb = torch.cat([pos_emb, pad], dim=-1)
        else:
            if self.separate_ndc:
                pos_emb = self.pos_emb(centers[..., :-2])  # Exclude NDC coordinates
                assert isinstance(self.patches_per_dim, tuple)
                pos_emb += repeat(
                    self.ndc_emb,
                    "() patches d -> b (patches views) d",
                    b=B,
                    views=pos_emb.shape[1] // (self.patches_per_dim[0] * self.patches_per_dim[1]),
                )
            else:
                pos_emb = self.pos_emb(centers)

        # Create positional embedding + modality embedding
        return repeat(self.mod_emb, "() n d -> b n d", b=B) + pos_emb

    def forward(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image tokens
        to a sequence of embeddings. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tensor' (torch.Tensor): Input image tokens for each batch. Shape (B, N)
                    where B is the batch size, and N the number of tokens per sample.
                - 'centers' (torch.Tensor): Input centers for the tensor. Shape (B, N, centers_dim)
                    where B is the batch size, N the number of tokens per sample,
                    and last dimension represents 3D coordinates.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dictionary with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, H*W, D).
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input
                    sequence. Shape (B, H*W, D).
        """
        assert "centers" in d, "Centers are needed for the Dense3DEncoderEmbedding"
        ids = d["tensor"]

        # Map to embedding
        assert self.token_emb is not None, "Token embedding is not initialized"
        x = self.token_emb(ids)

        d["x"] = x
        d["emb"] = self.compute_pos_emb(centers=d["centers"], B=ids.shape[0])

        return d


class GridTokenEncoderEmbedding(EncoderEmbedding):
    """Embedding module for tokenized spatial inputs.

    Args:
        vocab_size: Vocabulary size
        dims: Int or tuple of the dimensions of the grid.
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 2D sin-cos positional embeddings
    """

    def __init__(
        self,
        vocab_size: int,
        image_size: int,
        patch_size: int,
        depth: int = 3,  # 3 for triplanes, but this can be set for other use cases too
        dim_tokens: Optional[int] = None,
        sincos_pos_emb: bool = True,
        **kwargs,
    ):

        super().__init__()
        self.vocab_size = vocab_size
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb

        self.image_size = pair(image_size)
        self.patch_size = pair(patch_size)
        self.depth = depth

        if dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02, d_posemb: int | None = None):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
            d_posemb: Dimension of the positional embedding in the depth axis
        """
        self.dim_tokens = dim_tokens

        # Task embedding identifying from which task a given token comes from
        # Fixed-size positional embeddings. Can be interpolated to different input sizes
        h_posemb = self.image_size[0] // self.patch_size[0]
        w_posemb = self.image_size[1] // self.patch_size[1]

        # If this value isn't overridden, use the depth of the grid
        if d_posemb is None:
            d_posemb = self.depth

        if self.sincos_pos_emb:
            pos_emb, pos_emb_grid = build_nd_sincos_posemb(
                [d_posemb, h_posemb, w_posemb], embed_dim=self.dim_tokens
            )
            self.register_buffer("pos_emb", pos_emb)  # self.pos_emb is now a buffer for FSDP
            self.register_buffer(
                "pos_emb_grid", pos_emb_grid
            )  # self.pos_emb_grid is now a buffer for FSDP
        else:
            self.pos_emb = Parameter(
                torch.zeros(1, (d_posemb * h_posemb * w_posemb), self.dim_tokens)
            )
            nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = Parameter(torch.zeros(1, 1, self.dim_tokens))
        nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        self.token_emb = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens)

    def forward(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image tokens
        to a sequence of embeddings. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tensor' (torch.Tensor): Input image tokens for each batch. Shape (B, H, W)
                    where B is the batch size, and H, W are height and width of the tokenized image.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dictionary with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, H*W, D).
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input
                    sequence. Shape (B, H*W, D).
        """
        ids = d["tensor"]
        B = ids.shape[0]
        ids = ids.reshape(B, -1)

        # Map to embedding
        x = self.token_emb(ids)

        # Create positional embedding + modality embedding
        x_emb = repeat(self.pos_emb + self.mod_emb, "() n d -> b n d", b=B)

        d["x"] = x
        d["emb"] = x_emb

        return d


class SequenceEncoderEmbedding(EncoderEmbedding):
    """Embedding module for encoding sequence inputs, like captions or a sequence of objects.

    Args:
        vocab_size: Vocabulary size
        max_length: Maximum number of tokens in the sequence
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 1D sin-cos positional embeddings
        max_sincos_pos_emb: Maximum allowed length for sin-cos positional embeddings
        padding_idx: Padding index for word embedding
    """

    def __init__(
        self,
        vocab_size: int,
        max_length: int,
        dim_tokens: Optional[int] = None,
        sincos_pos_emb: bool = True,
        max_sincos_pos_emb: int = 512,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.padding_idx = padding_idx
        self.max_sincos_pos_emb = max_sincos_pos_emb

        if self.dim_tokens is not None:
            self.init(dim_tokens=self.dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of embedding module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        self.dim_tokens = dim_tokens

        # Task embedding identifying from which task a given token comes from
        # Fixed-size positional embeddings. Can be interpolated to different input sizes
        if self.sincos_pos_emb:
            if self.max_length > self.max_sincos_pos_emb:
                raise ValueError(
                    f"Max length ({self.max_length}) is greater than the number of posembs "
                    f"({self.max_sincos_pos_emb}"
                )
            pos_emb = build_1d_sincos_posemb(
                max_len=self.max_sincos_pos_emb, embed_dim=self.dim_tokens
            )[: self.max_length]
            self.register_buffer("pos_emb", pos_emb)  # self.pos_emb is now a buffer for FSDP
        else:
            self.pos_emb = Parameter(torch.zeros(1, self.max_length, self.dim_tokens))
            nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = Parameter(torch.zeros(1, 1, self.dim_tokens))
        nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        self.token_emb = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.dim_tokens,
            padding_idx=self.padding_idx,
        )

    def forward(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming sequence of ids to sequence
        of embeddings. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following keys:
                - 'tensor' (torch.Tensor): Input token sequence for each batch.
                    Shape (B, L) where B is the batch size and L is the sequence length.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, L, D) where
                    D is the embedding dimension.
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the
                    input sequence. Shape (B, L, D).
        """
        ids = d["tensor"]
        B = ids.shape[0]
        assert self.dim_tokens is not None, "Need to call init(dim_tokens) function first"

        # Map to embedding
        x = self.token_emb(ids)

        expanded_pos_emb = repeat(self.pos_emb, "() n d -> b n d", b=B)
        # Input pos encoding
        input_mask = d["input_mask"]
        input_pos_id = (~input_mask).int().cumsum(dim=1) - 1
        input_pos_id[input_mask] = 0
        input_pos_emb = torch.gather(
            expanded_pos_emb,
            dim=1,
            index=repeat(input_pos_id, "b n -> b n d", d=expanded_pos_emb.shape[2]),
        )
        input_pos_emb[input_mask] = 0

        x_emb = input_pos_emb + self.mod_emb

        d["x"] = x
        d["emb"] = x_emb
        return d


class ImageTokenEncoderEmbedding(EncoderEmbedding):
    """Embedding module for tokenized spatial inputs.

    Args:
        vocab_size: Vocabulary size
        patch_size: Int or tuple of the patch size over the full image size.
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 2D sin-cos positional embeddings
        image_size: Default image size. Used to initialize size of positional embeddings.
    """

    def __init__(
        self,
        vocab_size: int,
        patch_size: Union[int, Tuple[int, int]] = 16,
        dim_tokens: Optional[int] = None,
        sincos_pos_emb: bool = True,
        image_size: Union[int, Tuple[int]] = 224,
        **kwargs,
    ):

        super().__init__()
        self.vocab_size = vocab_size
        self.patch_size = pair(patch_size)
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.image_size = pair(image_size)
        self.num_patches = (self.image_size[0] // self.patch_size[0]) * (
            self.image_size[1] // self.patch_size[1]
        )

        if dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        self.dim_tokens = dim_tokens

        # Task embedding identifying from which task a given token comes from
        # Fixed-size positional embeddings. Can be interpolated to different input sizes
        h_posemb = self.image_size[0] // self.patch_size[0]
        w_posemb = self.image_size[1] // self.patch_size[1]
        if self.sincos_pos_emb:
            pos_emb = build_2d_sincos_posemb(h=h_posemb, w=w_posemb, embed_dim=self.dim_tokens)
            self.register_buffer("pos_emb", pos_emb)  # self.pos_emb is now a buffer for FSDP
        else:
            self.pos_emb = Parameter(torch.zeros(1, (h_posemb * w_posemb), self.dim_tokens))
            nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = Parameter(torch.zeros(1, 1, self.dim_tokens))
        nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        self.token_emb = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens)

    def forward(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image tokens
        to a sequence of embeddings. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tensor' (torch.Tensor): Input image tokens for each batch. Shape (B, H, W)
                    where B is the batch size, and H, W are height and width of the tokenized image.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dictionary with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, H*W, D).
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input
                    sequence. Shape (B, H*W, D).
        """
        ids = d["tensor"]
        B = ids.shape[0]
        ids = ids.reshape(B, -1)

        # Map to embedding
        x = self.token_emb(ids)

        # Create positional embedding + modality embedding
        x_emb = repeat(self.pos_emb + self.mod_emb, "() n d -> b n d", b=B)

        d["x"] = x
        d["emb"] = x_emb

        return d


class PosedGlobalTokenEncoderEmbedding(EncoderEmbedding):
    """
    Encoder for global tokens extracted from pose dependent inputs.
    This is a mix of Dense3DEncoderEmbedding (as it takes in the "centers" variable
    containing information about the camera pose) and SequenceEncoderEmbedding (as it supports
    1D sequences and adds positional embeddings on top).

    Note that the camera pose is the same for all the tokens of a given input,
    so both view dependent and in-sequence positional embedddings are needed.
    """

    def __init__(
        self,
        vocab_size: int,
        max_length: int,
        dim_tokens: Optional[int] = None,
        sincos_pos_emb: bool = True,
        sincos_pos_emb_view: bool = True,
        learnable_pos_embed_hidden_dim: int = 128,
        temperature: float = 10000.0,
        centers_dim: int = 3,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.vocab_size = vocab_size
        self.dim_tokens = dim_tokens

        # Parameters for sequence positional embeddings
        self.max_length = max_length
        self.sincos_pos_emb = sincos_pos_emb

        # Parameters for view dependent positional embeddings
        self.sincos_pos_emb_view = sincos_pos_emb_view
        self.centers_dim = centers_dim

        if sincos_pos_emb_view:
            self.temperature = temperature
        else:
            self.learnable_pos_embed_hidden_dim = learnable_pos_embed_hidden_dim

        if dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        self.dim_tokens = dim_tokens

        # Fixed-size positional embeddings
        if self.sincos_pos_emb:
            pos_emb = build_1d_sincos_posemb(max_len=self.max_length, embed_dim=self.dim_tokens)[
                : self.max_length
            ]
            self.register_buffer("pos_emb", pos_emb)  # self.pos_emb is now a buffer for FSDP
        else:
            self.pos_emb = Parameter(torch.zeros(1, self.max_length, self.dim_tokens))
            nn.init.normal_(self.pos_emb, std=init_std)

        if self.sincos_pos_emb_view:
            pass
        else:
            # Learnable "positional embedding" used in Point-BERT
            # https://github.com/Julie-tang00/Point-BERT/blob/master/models/Point_BERT.py#L256
            self.pos_emb_view = nn.Sequential(
                nn.Linear(self.centers_dim, self.learnable_pos_embed_hidden_dim),
                nn.GELU(),
                nn.Linear(self.learnable_pos_embed_hidden_dim, self.dim_tokens),
            )

        self.mod_emb = Parameter(torch.zeros(1, 1, self.dim_tokens))
        nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        self.token_emb = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens)

    def forward(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image tokens
        to a sequence of embeddings. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tensor' (torch.Tensor): Input image tokens for each batch. Shape (B, N)
                    where B is the batch size, and N the number of tokens per sample.
                - 'centers' (torch.Tensor): Input centers for the tensor. Shape (B, N, centers_dim)
                    where B is the batch size, N the number of tokens per sample,
                    and last dimension represents 3D coordinates.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dictionary with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, H*W, D).
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input
                    sequence. Shape (B, H*W, D).
        """
        assert "centers" in d, "Centers are needed for the PosedGlobalTokenEncoderEmbedding"
        assert self.dim_tokens is not None, "Need to call init(dim_tokens) function first"
        ids = d["tensor"]
        centers = d["centers"]
        num_tokens = ids.shape[-1]

        # Map to embedding
        x = self.token_emb(ids)

        if self.sincos_pos_emb_view:
            # Shape (D/6,)
            assert self.dim_tokens is not None

            pos_dim = self.dim_tokens // (self.centers_dim * 2)

            omega = torch.arange(pos_dim, dtype=torch.float32, device=centers.device) / pos_dim
            omega = 1.0 / (self.temperature**omega)

            outs = [
                torch.einsum("bn,d->bnd", [centers[..., dim], omega])
                for dim in range(self.centers_dim)
            ]
            sincos = []
            for out in outs:
                sincos.extend([torch.sin(out), torch.cos(out)])
            view_pos_emb = torch.cat(sincos, dim=-1)
        else:
            view_pos_emb = self.pos_emb_view(centers)

        # Check number of views based on number of tokens and max length of each view
        num_views = num_tokens // self.max_length

        # Repeat positional embedding for each view considering they were stacked
        # This means a pos_emb[0, :] corresponds to the positional embedding
        # corresponding to positions
        # 0, 1, 2, ..., self.max_length, 0, 1, 2, ..., self.max_length, ...
        pos_emb = repeat(self.pos_emb, "1 s d -> 1 (v s) d", v=num_views, s=self.max_length)
        # Create sequence positional embedding + view positional embedding + modality embedding
        x_emb = self.mod_emb + pos_emb + view_pos_emb

        d["x"] = x
        d["emb"] = x_emb

        return d


class MultiviewImageEncoderEmbedding(Dense3DEncoderEmbedding):
    """Embedding module for multi-view spatial inputs, like images or feature maps.
    Creates tokens from patches over the image and uses precomputed rays to compute
    positional embeddings. Inherit from Dense3DEncoderEmbedding to reuse the
    positional embedding code.

    This is a modified version to the 4M equivalent for single view raw image inputs
    named ImageEncoderEmbedding in the 4M codebase:
        https://github.com/apple/ml-4m/blob/main/fourm/models/encoder_embeddings.py#L214

    Args:
        num_channels: Number of input channels of the image/feature map
        patch_size: Int or tuple of the patch size over the full image size.
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 2D sin-cos positional embeddings
        image_size: Default image size. Used to initialize size of positional embeddings.
        mask_centers_prob: During training, probability of dropping centers entirely.
            When triggered, 50% of the time all tokens are masked, 50% of the time a
            random fraction of tokens are masked. Masked tokens have their centers
            replaced by a per-patch learnable parameter (tiled across views) and pass
            through a separate pos_emb MLP so the encoder can handle pose-less inputs.
        always_mask_centers: If True, ALWAYS fully mask the centers (all tokens, every
            sample, in train AND eval), making this a pose-free (unposed) multi-view
            input. Overrides the probabilistic `mask_centers_prob` behaviour. Default
            False (old behaviour: obey `mask_centers_prob`, and only during training).
    """

    def __init__(
        self,
        num_channels: int,
        patch_size: Union[int, Tuple[int, int]],
        image_size: Union[int, Tuple[int]] = 224,
        mask_centers_prob: float = 0.0,
        always_mask_centers: bool = False,
        *args,
        **kwargs,
    ):

        self.num_channels = num_channels
        self.patch_size = pair(patch_size)
        self.image_size = pair(image_size)
        self.mask_centers_prob = mask_centers_prob
        self.always_mask_centers = always_mask_centers
        patches_per_dim = (
            self.image_size[0] // self.patch_size[0],
            self.image_size[1] // self.patch_size[1],
        )
        self.num_patches = patches_per_dim[0] * patches_per_dim[1]
        super().__init__(patches_per_dim=patches_per_dim, *args, **kwargs)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of encoder that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        super().init(dim_tokens=dim_tokens, init_std=init_std)

        assert (
            self.dim_tokens is not None
        ), f"The attribute dim_tokens cannot be None. Init was called with dim_tokens={dim_tokens}"
        # Image -> tokens projection
        # No bias term here, so modality embedding fully comes from self.mod_emb
        self.proj = nn.Linear(
            self.num_channels * self.patch_size[0] * self.patch_size[1], self.dim_tokens, bias=False
        )

        if self.mask_centers_prob > 0 or self.always_mask_centers:
            # Match the input dim of the parent's learnable centers MLP
            input_dim = self.centers_dim if not self.separate_ndc else self.centers_dim - 2
            hidden_dim = getattr(self, "learnable_pos_embed_hidden_dim", 128)
            # Per-patch learnable replacement values, tiled across views in forward
            self.centers_mask_token = Parameter(torch.zeros(1, self.num_patches, input_dim))
            nn.init.normal_(self.centers_mask_token, std=init_std)
            # Separate pos_emb path used only for masked tokens
            self.pos_emb_masked = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.dim_tokens),
            )

    def _sample_centers_mask(self, centers: torch.Tensor) -> Optional[torch.Tensor]:
        """Sample a per-sample, per-token bool mask (True = masked), or None when disabled.

        Each sample independently has probability `mask_centers_prob` of being masked.
        Conditional on masking, 50% of those samples are fully masked and 50% have a
        per-sample uniformly-random fraction of their tokens masked. (The
        `always_mask_centers` full-mask case is handled by a short-circuit in forward and
        never reaches this method.)
        """
        if not self.training or self.mask_centers_prob <= 0:
            return None
        B, num_tokens = centers.shape[:2]
        device = centers.device

        do_mask = torch.rand(B, device=device) < self.mask_centers_prob
        is_full = torch.rand(B, device=device) < 0.5
        rand_mask_prob = torch.rand(B, device=device)

        # Per-sample effective mask probability: 0 if not masked, 1 if fully masked,
        # else a uniform random fraction.
        full_or_rand = torch.where(is_full, torch.ones_like(rand_mask_prob), rand_mask_prob)
        sample_mask_prob = torch.where(do_mask, full_or_rand, torch.zeros_like(full_or_rand))

        return torch.rand(B, num_tokens, device=device) < sample_mask_prob.unsqueeze(1)

    def _compute_pos_emb_with_mask(
        self, centers: torch.Tensor, mask: torch.Tensor, B: int
    ) -> torch.Tensor:
        """compute_pos_emb but masked tokens go through pos_emb_masked on per-patch tokens."""
        pos_emb = self.compute_pos_emb(centers=centers, B=B)
        # Per-patch masked embedding (broadcast over batch via torch.where), tiled across views
        pos_emb_masked = self.pos_emb_masked(self.centers_mask_token) + self.mod_emb  # (1, N, D)
        num_views = pos_emb.shape[1] // self.num_patches
        pos_emb_masked = repeat(pos_emb_masked, "b n d -> b (v n) d", v=num_views)

        return torch.where(
            mask.unsqueeze(-1),
            pos_emb_masked,
            pos_emb,
        )

    def forward(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image to sequence of tokens.
        Creates corresponding modality and positional embeddings and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tensor' (torch.Tensor): Input image for each batch. Shape (B, V, C, H, W)
                    where B is the batch size, V the maximum number of views per sample
                    (some of them possibly padded with zeros to allow for batching),
                    C is the number of channels,
                    and H, W are height and width of the image.
                - 'centers' (torch.Tensor): Input centers for the tensor. Shape (B, N, centers_dim)
                    where B is the batch size, N the number of tokens per sample,
                    and last dimension represents 3D coordinates.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, (H / PH) * (W / PW), D),
                    where PH and PW are the patch sizes
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for
                    the input sequence. Shape (B, (H / PH) * (W / PW), D)
        """
        x = d["tensor"]
        B, V, C, H, W = x.shape
        assert (
            C == self.num_channels
        ), f"Number of channels of input {C} does not match expected {self.num_channels}"
        assert self.dim_tokens is not None, "Need to call init(dim_tokens) function first"
        assert (H % self.patch_size[0] == 0) and (W % self.patch_size[1] == 0), (
            f"Image sizes {H}x{W} must be divisible by patch sizes "
            f"{self.patch_size[0]}x{self.patch_size[1]}"
        )

        # Create patches [B, C, H, W] -> [(B * V), (H*W), C]
        x_patch = self.proj(
            rearrange(
                x,
                "b views d (nh ph) (nw pw) -> b (views nh nw) (ph pw d)",
                views=V,
                ph=self.patch_size[0],
                pw=self.patch_size[1],
            )
        )

        centers = d["centers"]
        if self.always_mask_centers:
            # Fully pose-free (unposed): every token uses the learnable masked-centers
            # embedding. Short-circuit self.compute_pos_emb — its real-centers MLP output
            # would be entirely discarded by an all-True mask — to skip a wasted
            # Linear/GELU/Linear over B*V*num_patches tokens. Numerically identical to
            # _compute_pos_emb_with_mask with a full mask.
            pos_emb_masked = self.pos_emb_masked(self.centers_mask_token) + self.mod_emb  # (1,P,D)
            emb = repeat(pos_emb_masked, "1 n d -> b (v n) d", b=B, v=V)
        else:
            mask = self._sample_centers_mask(centers)
            if mask is None:
                emb = self.compute_pos_emb(centers=centers, B=B)
            else:
                emb = self._compute_pos_emb_with_mask(centers, mask, B)

        d["x"] = x_patch
        d["emb"] = emb

        return d


class SequenceEmbEncoderEmbedding(nn.Module):
    """Adapter for sequence emb inputs, like T5-XXL, CLIP text embeddings.

    Args:
        max_length: Maximum number of tokens in the sequence
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 1D sin-cos positional embeddings
        padding_idx: Padding index for word embedding
        orig_emb_dim: Dimension of original embeddings
        bottleneck_dim: Dimension of bottleneck layer
        use_bottleneck: Set to True to use bottleneck layer
    """

    def __init__(
        self,
        max_length: int,
        dim_tokens: Optional[int] = None,
        sincos_pos_emb: bool = True,
        max_sincos_pos_emb: int = 512,
        padding_idx: int = 0,
        orig_emb_dim: int = 4096,
        bottleneck_dim: int = 64,
        use_bottleneck: bool = False,
    ):
        super().__init__()
        self.max_length = max_length
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.padding_idx = padding_idx
        self.max_sincos_pos_emb = max_sincos_pos_emb
        self.orig_emb_dim = orig_emb_dim
        self.use_bottleneck = use_bottleneck
        if self.use_bottleneck:
            self.bottleneck_dim = bottleneck_dim

        if dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of embedding module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        self.dim_tokens = dim_tokens

        # Task embedding identifying from which task a given token comes from
        # Fixed-size positional embeddings. Can be interpolated to different input sizes
        if self.sincos_pos_emb:
            if self.max_length > self.max_sincos_pos_emb:
                raise ValueError(
                    f"Max length ({self.max_length}) is greater than the number of posembs "
                    f"({self.max_sincos_pos_emb}"
                )
            pos_emb = build_1d_sincos_posemb(
                max_len=self.max_sincos_pos_emb, embed_dim=self.dim_tokens
            )[: self.max_length]
            self.register_buffer("pos_emb", pos_emb)  # self.pos_emb is now a buffer for FSDP
        else:
            self.pos_emb = Parameter(torch.zeros(1, self.max_length, self.dim_tokens))
            nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = Parameter(torch.zeros(1, 1, self.dim_tokens))
        nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding projection
        if self.use_bottleneck:
            self.emb_proj = nn.Sequential(
                nn.Linear(self.orig_emb_dim, self.bottleneck_dim),
                nn.Linear(self.bottleneck_dim, self.dim_tokens),
            )
        else:
            self.emb_proj = nn.Linear(self.orig_emb_dim, self.dim_tokens)

    def forward(self, d):
        """
        Forward pass through embedding module, projecting original embeddings
        to the Transformer dimension. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following keys:
                - 'tensor' (torch.Tensor): Input token sequence for each batch. Shape (B, L, E)
                    where B is the batch size and L is the sequence length, and E is the dimension
                    of the original embeddings.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, L, D) where D is
                    the Transformer embedding dimension.
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings
                    for the input sequence. Shape (B, L, D).
        """
        orig_emb = d["tensor"]
        B = orig_emb.shape[0]
        assert self.dim_tokens is not None, "Need to call init(dim_tokens) function first"

        # Map to embedding
        x = self.emb_proj(orig_emb)

        expanded_pos_emb = repeat(self.pos_emb, "() n d -> b n d", b=B)
        # Input pos encoding
        input_mask = d["input_mask"]
        input_pos_id = (~input_mask).int().cumsum(dim=1) - 1
        input_pos_id[input_mask] = 0
        input_pos_emb = torch.gather(
            expanded_pos_emb,
            dim=1,
            index=repeat(input_pos_id, "b n -> b n d", d=expanded_pos_emb.shape[2]),
        )
        input_pos_emb[input_mask] = 0

        x_emb = input_pos_emb + self.mod_emb

        d["x"] = x
        d["emb"] = x_emb
        return d
