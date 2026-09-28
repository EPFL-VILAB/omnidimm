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
"""The labelling runner and the registry every modality registers into."""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional

from .sources import _as_pair

import torch

#: TRELLIS' SLAT grid is fixed by the pretrained encoder, not by our token count.
TRELLIS_GRID = 64

#: The modalities whose pseudolabel is a dense (S, S, S) grid, so `side()` applies.
GRID_MODALITIES = frozenset({"sdf_64", "voxel_grid_3dvqvae", "nerf_outputs"})


#: modality -> the prepare that builds its tokenizer input.
PREPARE: Dict[str, Callable[[Any, "MeshLabeller", str], Dict[str, torch.Tensor]]] = {}


def labels(*modalities: str) -> Callable:
    """Register a `prepare` for one or more modalities."""
    def register(function: Callable) -> Callable:
        for modality in modalities:
            if modality in PREPARE and PREPARE[modality] is not function:
                raise RuntimeError(
                    f"{modality} already has a prepare ({PREPARE[modality].__name__}); "
                    f"{function.__name__} would silently replace it."
                )
            PREPARE[modality] = function
        return function
    return register


class MeshLabeller:
    """Turns an asset into tokens for one whole-object modality. Satisfies `conditions.Labeller`."""

    def __init__(self, pool: Any, modality_info: Mapping[str, Any], device: torch.device) -> None:
        self.pool = pool
        self.modality_info = modality_info
        self.device = device

    # ------------------------------------------------------------------ the seam

    def label(self, source: Any, modality: str) -> Dict[str, Any]:
        prepare = PREPARE.get(modality)
        if prepare is None:
            raise NotImplementedError(
                f"{modality} has no labeller. Registered: {sorted(PREPARE)}."
            )
        payload = prepare(source, self, modality)
        tokenizer = self.pool.tokenizers[modality]
        if tokenizer is None:
            raise RuntimeError(f"no tokenizer for {modality}; cannot label")
        with torch.no_grad():
            tokens, centers = _as_pair(tokenizer.tokenize(payload))
        tokens = tokens.reshape(1, -1) if tokens.dim() == 1 else tokens.flatten(1)
        self._check(modality, tokens)
        entry: Dict[str, Any] = {"tensor": tokens.to(self.device)}
        if centers is not None:
            entry["centers"] = centers.reshape(1, tokens.shape[1], -1).to(self.device)
        return entry

    def _check(self, modality: str, tokens: torch.Tensor) -> None:
        """Validate the token count against the modality configuration."""
        want = int(self.modality_info[modality].max_tokens)
        got = int(tokens.shape[1])
        if got != want:
            raise ValueError(
                f"{modality} labelled to {got} tokens but modality_info declares max_tokens="
                f"{want}. The pseudolabel is at the wrong resolution — for a grid modality the "
                f"side must be {self.side(modality)} (= 8 * cbrt(max_tokens))."
            )

    # ------------------------------------------------------------------ helpers for `prepare`

    def side(self, modality: str) -> int:
        """The grid side this modality's tokenizer wants, from `max_tokens`."""
        if modality not in GRID_MODALITIES:
            raise ValueError(
                f"{modality} is not a dense-grid modality (grids: {sorted(GRID_MODALITIES)}), so it "
                f"has no grid side. Its `prepare` builds the tokenizer's input directly."
            )
        want = int(self.modality_info[modality].max_tokens)
        side = 8 * round(want ** (1.0 / 3.0))
        if (side // 8) ** 3 != want:
            raise ValueError(
                f"{modality} is listed as a dense grid but max_tokens={want} is not a perfect cube "
                f"of (side // 8); the modality table and this set disagree."
            )
        return side


def register_all(builder: Any, modalities: Optional[Any] = None) -> MeshLabeller:
    """Register a `MeshLabeller` for every modality in `PREPARE` on a `conditions.Builder`."""
    labeller = MeshLabeller(builder.pool, builder.modality_info, builder.device)
    for modality in (modalities if modalities is not None else PREPARE):
        if modality in builder.modality_info:
            builder.register_labeller(modality, labeller)
    return labeller
