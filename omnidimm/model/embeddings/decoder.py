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
Embed tokens for the decoder and add positional encoding to them
These classes are very similar to their EncoderEmbedding counterparts so we inherit from them
and add the additional methods for DecoderEmbedding (forward_embed) and the to_logits Module

Code adapted from: https://github.com/apple/ml-4m/blob/main/fourm/models/encoder_embeddings.py
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
from einops import repeat

from ..base import DecoderEmbedding
from .encoder import (
    Dense3DEncoderEmbedding,
    GridTokenEncoderEmbedding,
    ImageTokenEncoderEmbedding,
    PosedGlobalTokenEncoderEmbedding,
    SequenceEncoderEmbedding,
)


class Dense3DDecoderEmbedding(Dense3DEncoderEmbedding, DecoderEmbedding):
    """Embedding module for tokenized dense inputs.

    Args:
        share_embedding: Set to True to share input and output embedding weights
    """

    def __init__(self, share_embedding: bool = True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.share_embedding = share_embedding

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        super().init(dim_tokens=dim_tokens, init_std=init_std)

        # Output projection layer
        assert self.dim_tokens is not None
        assert self.vocab_size is not None
        self.to_logits = nn.Linear(self.dim_tokens, self.vocab_size, bias=False)

        if self.share_embedding:
            # Share input and output embedding weights
            assert self.token_emb is not None
            self.to_logits.weight = self.token_emb.weight

    def forward_embed(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image tokens
        to a sequence of embeddings. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tensor' (torch.Tensor): Input image tokens for each batch. Shape (B, N)
                    where B is the batch size, and N the number of tokens per sample.
                - 'centers' (torch.Tensor): Input centers for the tensor. Shape (B, N, 3)
                    where B is the batch size, N the number of tokens per sample,
                    and last dimension represents 3D coordinates.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dictionary with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, H*W, D).
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input
                    sequence. Shape (B, H*W, D).
                - 'ids' (torch.Tensor): Original token sequence from input dict. Shape (B, N).
        """
        ids = d["tensor"]
        d = super().forward(d)
        d["ids"] = ids

        return d


class GridTokenDecoderEmbedding(GridTokenEncoderEmbedding, DecoderEmbedding):
    """Embedding module for tokenized spatial inputs.

    Args:
        share_embedding: Set to True to share input and output embedding weights
    """

    def __init__(
        self,
        share_embedding: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.share_embedding = share_embedding

    def init(self, dim_tokens: int = 768, init_std=0.02, d_posemb=None):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
            d_posemb: Dimension of the positional embedding in the depth axis
        """
        super().init(dim_tokens=dim_tokens, init_std=init_std, d_posemb=d_posemb)

        # Output projection layer
        assert self.dim_tokens is not None
        self.to_logits = nn.Linear(self.dim_tokens, self.vocab_size, bias=False)

        if self.share_embedding:
            # Share input and output embedding weights
            self.to_logits.weight = self.token_emb.weight

    def forward_embed(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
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
        d = super().forward(d)
        d["ids"] = ids
        return d


class SequenceDecoderEmbedding(SequenceEncoderEmbedding, DecoderEmbedding):
    """Embedding module for sequence inputs, like captions or a sequence of objects.

    Args:
        vocab_size: Vocabulary size
        max_length: Maximum number of tokens in the sequence
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 1D sin-cos positional embeddings
        padding_idx: Padding index for word embedding
        share_embedding: Set to True to share input and output embedding weights
    """

    def __init__(self, share_embedding: bool = True, *args, **kwargs):
        self.share_embedding = share_embedding
        super().__init__(*args, **kwargs)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of embedding module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        super().init(dim_tokens=dim_tokens, init_std=init_std)

        # Output projection layer
        assert self.dim_tokens is not None and isinstance(self.vocab_size, int)
        self.to_logits = nn.Linear(self.dim_tokens, self.vocab_size, bias=False)

        if self.share_embedding:
            # Share input and output embedding weights
            self.to_logits.weight = self.token_emb.weight  # type: ignore

    def forward_embed(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming sequence of ids to
        sequence of embeddings.
        Creates corresponding modality and positional embeddings and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict, with at least the following keys:
                - 'tensor' (torch.Tensor): Token sequence for each batch. Shape (B, L)
                    where B is the batch size and L is the sequence length.
                - 'target_mask' (torch.Tensor): Mask for valid tokens in the target sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, L, D) where D is the
                    embedding dimension.
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for
                    the target sequence. Shape (B, L, D).
                - 'ids' (torch.Tensor): Original token sequence from input dict. Shape (B, L).
        """
        ids = d["tensor"]

        d = super().forward(d)
        d["ids"] = ids

        return d


class ImageTokenDecoderEmbedding(ImageTokenEncoderEmbedding, DecoderEmbedding):
    """Embedding module for tokenized spatial inputs.

    Args:
        vocab_size: Vocabulary size
        patch_size: Int or tuple of the patch size over the full image size.
        dim_tokens: Dimension of output tokens. Can be set using init method.
        sincos_pos_emb: Set to True (default) to use fixed 2D sin-cos positional embeddings
        image_size: Default image size. Used to initialize size of positional embeddings.
        share_embedding: Set to True to share input and output embedding weights
    """

    def __init__(
        self,
        share_embedding: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.share_embedding = share_embedding

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        super().init(dim_tokens=dim_tokens, init_std=init_std)

        # Output projection layer
        assert self.dim_tokens is not None
        self.to_logits = nn.Linear(self.dim_tokens, self.vocab_size, bias=False)

        if self.share_embedding:
            # Share input and output embedding weights
            self.to_logits.weight = self.token_emb.weight

    def forward_embed(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the embedding module, transforming
        tokenized spatial inputs to embeddings.
        Creates corresponding modality and positional embeddings and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict, with at least the following key:
                - 'tensor' (torch.Tensor): Modality tokens for each batch
                    (e.g. from tokenized images). Shape (B, H, W) where B is the batch size,
                    H and W are height and width after tokenization.


        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence, which is replaced by mask tokens
                    in the 4M decoder. Shape (B, H*W, D) where D is the embedding dimension.
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings
                    for the token sequence. Shape (B, H*W, D).
                - 'ids' (torch.Tensor): Reshaped token sequence from input dict, flattened
                    in the spatial dimensions. Shape (B, H*W).
        """
        ids = d["tensor"]
        B = ids.shape[0]
        ids = ids.reshape(B, -1)

        d = super().forward(d)
        d["ids"] = ids
        return d


class PosedGlobalTokenDecoderEmbedding(PosedGlobalTokenEncoderEmbedding, DecoderEmbedding):
    """Embedding module for tokenized global inputs with pose information.

    Args:
        share_embedding: Set to True to share input and output embedding weights
    """

    def __init__(self, share_embedding: bool = True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.share_embedding = share_embedding

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        super().init(dim_tokens=dim_tokens, init_std=init_std)

        # Output projection layer
        assert self.dim_tokens is not None
        self.to_logits = nn.Linear(self.dim_tokens, self.vocab_size, bias=False)

        if self.share_embedding:
            # Share input and output embedding weights
            self.to_logits.weight = self.token_emb.weight

    def forward_embed(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image tokens
        to a sequence of embeddings. Creates corresponding modality and positional embeddings
        and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tensor' (torch.Tensor): Input image tokens for each batch. Shape (B, N)
                    where B is the batch size, and N the number of tokens per sample.
                - 'centers' (torch.Tensor): Input centers for the tensor. Shape (B, N, 3)
                    where B is the batch size, N the number of tokens per sample,
                    and last dimension represents 3D coordinates.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence
                    (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dictionary with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, H*W, D).
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input
                    sequence. Shape (B, H*W, D).
                - 'ids' (torch.Tensor): Original token sequence from input dict. Shape (B, N).
        """
        ids = d["tensor"]
        d = super().forward(d)
        d["ids"] = ids

        return d
