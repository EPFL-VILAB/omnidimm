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
"""Modality *entries*: the `{tensor, centers, view_num, input_mask, target_mask}` dicts."""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence

import numpy as np
import torch
from loguru import logger

from ...core.modalities import is_view_dependent

# Masks the sampler mutates in place, so they must be cloned rather than shared.
_MUTABLE_MASKS = ("input_mask", "target_mask", "decoder_attention_mask")


def view_num(indices: Sequence[int], device: torch.device) -> torch.Tensor:
    """View numbers for the `view_num` entry tensor"""
    return torch.tensor(list(indices), device=device, dtype=torch.int32).unsqueeze(0)


def shallow_clone(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy an entry, cloning the masks the sampler writes into"""
    out: Dict[str, Any] = {}
    for key, value in entry.items():
        out[key] = (
            value.clone() if key in _MUTABLE_MASKS and isinstance(value, torch.Tensor) else value
        )
    return out


def as_full_input(
    entry: Dict[str, Any],
    modality: str,
    modality_info: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Mark every token of `entry` as visible conditioning."""
    if entry.get("tensor") is None:
        return entry

    info = modality_info[modality]
    if info.type == "multi_img":
        # A real view axis, so the count is views x tokens-per-view.
        n_total = int(entry["tensor"].shape[1]) * int(info.max_tokens)
    else:
        n_total = int(entry["tensor"].shape[1])

    entry["input_mask"] = torch.zeros(1, n_total, dtype=torch.bool, device=device)
    entry["target_mask"] = torch.ones(1, n_total, dtype=torch.bool, device=device)

    if entry.get("poseless") and entry.get("poseless_views") is None:
        entry["poseless_views"] = frozenset(held_views(entry))

    return entry


def extract_view(
    sample_entry: Mapping[str, torch.Tensor],
    modality: str,
    source_view: int,
    modality_info: Mapping[str, Any],
    device: torch.device,
    as_view: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Render `source_view` out of a multi-view sample entry, labelled as chain view `as_view`"""
    label = source_view if as_view is None else as_view
    n_tok = int(modality_info[modality].max_tokens)

    # Make sure the requested view is actually present in the sample
    present = sample_entry["view_num"][0].tolist()
    if source_view in present:
        position = present.index(source_view)
    elif len(present) == 1:
        position = 0
        logger.info(
            f"extract_view({modality!r}, {source_view}): sample carries only view {present[0]} "
            f"— rebasing it to {label}"
        )
    else:
        raise ValueError(
            f"{modality} sample has views {present}; {source_view} is not one of them. Pass a view "
            f"that is present, or a single-view sample to rebase."
        )

    # This is basically multi_non_seq (a flat set of multiple views of tokens) vs multi image (multiple images)
    is_multi_img = modality_info[modality].type == "multi_img"
    tensor = (
        sample_entry["tensor"][:, position : position + 1]
        if is_multi_img
        else sample_entry["tensor"][:, position * n_tok : (position + 1) * n_tok]
    )

    return {
        "tensor": tensor,
        "centers": sample_entry["centers"][:, position * n_tok : (position + 1) * n_tok],
        "view_num": view_num([label], device),
        "input_mask": torch.zeros(1, n_tok, dtype=torch.bool, device=device),
        "target_mask": torch.ones(1, n_tok, dtype=torch.bool, device=device),
    }


def empty_view(
    modality: str,
    index: int,
    centers: torch.Tensor,
    modality_info: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """A placeholder view for `modality` at camera `index`, awaiting generation"""
    n_tok = int(modality_info[modality].max_tokens)
    if modality_info[modality].type == "multi_img":
        size = int(modality_info[modality].image_size)
        zero: torch.Tensor = torch.zeros(1, 1, 3, size, size, device=device)
    else:
        zero = torch.zeros(1, n_tok, dtype=torch.long, device=device)

    return {
        "tensor": zero,
        "centers": centers,
        "view_num": view_num([index], device),
        "input_mask": torch.ones(1, n_tok, dtype=torch.bool, device=device),
        "target_mask": torch.zeros(1, n_tok, dtype=torch.bool, device=device),
    }


def empty_global(
    modality: str,
    modality_info: Mapping[str, Any],
    device: torch.device,
    extras: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """A placeholder whole-object entry awaiting generation."""
    n_tok = int(modality_info[modality].max_tokens)
    out: Dict[str, Any] = {
        "tensor": torch.zeros(1, n_tok, dtype=torch.long, device=device),
        "input_mask": torch.ones(1, n_tok, dtype=torch.bool, device=device),
        "target_mask": torch.zeros(1, n_tok, dtype=torch.bool, device=device),
    }
    if extras:
        out.update(extras)
    return out


####################### centers #######################


def cube_centers(
    modality: str,
    entry: Dict[str, Any],
    modality_info: Mapping[str, Any],
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Fill in the aligned-cube centres every dense 3D modality shares."""
    # Pass through existing centers
    if entry.get("centers") is not None:
        return entry

    # Check that max_tokens is a perfect cube
    max_tokens = int(modality_info[modality].max_tokens)
    side = int(round(max_tokens ** (1 / 3)))
    if side**3 != max_tokens:
        return None

    # Make the centers, ready for downstream operations
    edges = torch.linspace(-1, 1, side + 1)
    mids = edges[:-1] + (edges[1] - edges[0]) / 2
    positions = torch.stack(torch.meshgrid(mids, mids, mids, indexing="ij")).reshape(3, -1).T
    entry["centers"] = positions.unsqueeze(0).to(device)

    return _resize_placeholder(entry, max_tokens, device)


def triplane_centers(
    entry: Dict[str, Any],
    modality_info: Mapping[str, Any],
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Triplane's integer grid-index centres — `(plane_idx, h_idx, w_idx)` per token"""
    # Pass through existing centers
    if entry.get("centers") is not None:
        return entry

    # Check that max_tokens is 3x a perfect square
    max_tokens = int(modality_info["triplane"].max_tokens)
    if max_tokens % 3 != 0:
        return None
    side = int(round((max_tokens // 3) ** 0.5))
    if side**2 != max_tokens // 3:
        return None

    # Make the centers, ready for downstream operations
    positions = torch.stack(
        torch.meshgrid(torch.arange(3), torch.arange(side), torch.arange(side), indexing="ij"),
        dim=-1,
    ).reshape(-1, 3)
    entry["centers"] = positions.unsqueeze(0).to(device)

    return _resize_placeholder(entry, max_tokens, device)


def _resize_placeholder(
    entry: Dict[str, Any], max_tokens: int, device: torch.device
) -> Dict[str, Any]:
    """Make sure the size of the placeholder is correct"""
    if entry["tensor"].shape[1] == max_tokens:
        return entry

    entry["tensor"] = torch.zeros(1, max_tokens, dtype=torch.long, device=device)
    entry["input_mask"] = torch.ones(1, max_tokens, dtype=torch.bool, device=device)
    entry["target_mask"] = torch.zeros(1, max_tokens, dtype=torch.bool, device=device)

    return entry


def inject_centers(
    modality: str,
    entry: Dict[str, Any],
    modality_info: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Supply the centers a `requires_centers` modality needs, or say which convention is missing."""
    filled = (
        triplane_centers(entry, modality_info, device)
        if modality == "triplane"
        else cube_centers(modality, entry, modality_info, device)
    )

    if filled is None:
        raise RuntimeError(
            f"{modality} requires centers and matches no known convention "
            f"(max_tokens={int(modality_info[modality].max_tokens)} is neither a perfect cube "
            f"nor 3x a square). Pass them explicitly on the condition entry."
        )

    return filled


def merge_view(
    state: Dict[str, Dict[str, Any]],
    modality: str,
    view: Mapping[str, torch.Tensor],
    index: int,
    modality_info: Mapping[str, Any],
    device: torch.device,
    as_input: bool = True,
) -> None:
    """Add or replace one view of `modality` in `state`, in place."""
    n_tok = int(modality_info[modality].max_tokens)
    is_multi_img = modality_info[modality].type == "multi_img"
    poseless = bool(view.get("poseless"))
    if as_input:
        new_in = torch.zeros(1, n_tok, dtype=torch.bool, device=device)
        new_target = torch.ones(1, n_tok, dtype=torch.bool, device=device)
    else:
        new_in = torch.ones(1, n_tok, dtype=torch.bool, device=device)
        new_target = torch.zeros(1, n_tok, dtype=torch.bool, device=device)

    # If the modality is not yet in the state, create a new entry for it
    if modality not in state:
        state[modality] = {
            "tensor": view["tensor"],
            "centers": view["centers"],
            "view_num": view_num([index], device),
            "input_mask": new_in,
            "target_mask": new_target,
            "poseless_views": frozenset({index}) if poseless else frozenset(),
        }
        return

    current = state[modality]
    known: FrozenSet[int] = current.get("poseless_views") or frozenset()
    current["poseless_views"] = (known | {index}) if poseless else (known - {index})

    # If the view is already present, overwrite it
    present = current["view_num"][0].tolist()
    if index in present:
        position = present.index(index)
        if is_multi_img:
            current["tensor"][:, position] = view["tensor"][:, 0]
        else:
            current["tensor"][:, position * n_tok : (position + 1) * n_tok] = view["tensor"]
        current["input_mask"][:, position * n_tok : (position + 1) * n_tok] = new_in
        current["target_mask"][:, position * n_tok : (position + 1) * n_tok] = new_target
        return

    # Otherwise append the new view to the end
    current["tensor"] = torch.cat([current["tensor"], view["tensor"]], dim=1)
    current["centers"] = torch.cat([current["centers"], view["centers"]], dim=1)
    current["view_num"] = torch.cat([current["view_num"], view_num([index], device)], dim=1)
    current["input_mask"] = torch.cat([current["input_mask"], new_in], dim=1)
    current["target_mask"] = torch.cat([current["target_mask"], new_target], dim=1)


def to_matrix(pose: Any) -> np.ndarray:
    """A pose entry as a 4x4. A 3-vector is a camera position and gets converted."""
    from ..camera import transform_matrix_from_xyz

    if isinstance(pose, (list, tuple)):
        pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim == 1:
        return transform_matrix_from_xyz(pose)
    return pose


def held_views(entry: Mapping[str, Any]) -> List[int]:
    if entry.get("view_num") is None:
        return []
    return [int(v) for v in entry["view_num"][0].tolist()]


def is_global(modality: str, modality_info: Mapping[str, Any]) -> bool:
    """Convenience inverse of `is_view_dependent`, because half the call sites want it that way."""
    return not is_view_dependent(modality, modality_info)
