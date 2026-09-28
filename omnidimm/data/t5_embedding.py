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
"""Encode captions into hidden states for the input-only ``t5_embedding`` modality."""

from __future__ import annotations

import os
from typing import Sequence

import torch

from ..tokenizers.text_embedding.t5_embedding import (
    DEFAULT_T5_MODEL,
    T5Embedder,
    resolve_torch_dtype,
)

DEFAULT_T5_MAX_LENGTH = 256
DEFAULT_T5_HIDDEN_SIZE = 4096


def normalise_caption(caption: str) -> str:
    """Return a stable, non-empty caption suitable for the T5 tokenizer."""
    if not isinstance(caption, str):
        raise TypeError(f"caption must be a string, got {type(caption).__name__}")
    caption = " ".join(caption.split()).strip()
    if not caption:
        raise ValueError("caption must not be empty")
    return caption


class CaptionT5Encoder:
    """Encode captions into hidden states and valid-token masks."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        model_name: str | None = None,
        dtype: str | torch.dtype | None = None,
        max_length: int = DEFAULT_T5_MAX_LENGTH,
        cache_dir: str | os.PathLike[str] | None = None,
        embedder: T5Embedder | None = None,
    ) -> None:
        if max_length < 1:
            raise ValueError(f"max_length must be positive, got {max_length}")
        self.device = torch.device(device)
        self.model_name = model_name or os.environ.get("OMNIDIMM_T5_MODEL_NAME", DEFAULT_T5_MODEL)
        self.dtype = resolve_torch_dtype(
            dtype or os.environ.get("OMNIDIMM_T5_DTYPE"), default=torch.bfloat16
        )
        self.max_length = int(max_length)
        cache_dir = cache_dir or os.environ.get("OMNIDIMM_T5_CACHE_DIR") or os.environ.get(
            "OMNIDIMM_CACHE"
        )
        self.embedder = embedder or T5Embedder(
            device=self.device,
            model_name=self.model_name,
            torch_dtype=self.dtype,
            sequence_max_length=self.max_length,
            cache_dir=cache_dir,
        )

    def encode(
        self, captions: str | Sequence[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one or more captions as ``(hidden_states, valid_mask)``."""
        if isinstance(captions, str):
            captions = [captions]
        captions = [normalise_caption(caption) for caption in captions]
        if not captions:
            raise ValueError("at least one caption is required")

        with torch.inference_mode():
            hidden, _, attention_mask = self.embedder.get_text_embeddings(captions)
        if hidden.ndim != 3 or hidden.shape[1] != self.max_length:
            raise ValueError(
                f"T5 returned {tuple(hidden.shape)}; expected (batch, {self.max_length}, hidden)"
            )
        if hidden.shape[-1] != DEFAULT_T5_HIDDEN_SIZE:
            raise ValueError(
                f"T5 model {self.model_name!r} returned hidden size {hidden.shape[-1]}, "
                f"but t5_embedding expects {DEFAULT_T5_HIDDEN_SIZE}"
            )
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("T5 returned non-finite hidden states")
        # Clone outside inference mode so outputs are safe for autograd-enabled callers.
        hidden = hidden.detach().to(dtype=torch.float16).clone()
        valid = attention_mask.to(device=hidden.device, dtype=torch.bool).clone()
        return hidden, valid

    def encode_one(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one caption and remove the batch dimension."""
        hidden, valid = self.encode(caption)
        return hidden[0], valid[0]


__all__ = [
    "CaptionT5Encoder",
    "DEFAULT_T5_HIDDEN_SIZE",
    "DEFAULT_T5_MAX_LENGTH",
    "DEFAULT_T5_MODEL",
    "normalise_caption",
]
