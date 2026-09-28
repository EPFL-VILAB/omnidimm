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
"""Build, update, and prune the token state used by generation chains."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch

from ...core.address import Addr
from ...core.modalities import is_view_dependent

#: Keys that are per-token and must be sliced alongside the tensor.
_PER_TOKEN_KEYS = ("centers", "input_mask", "target_mask")


def held_addrs(state: Mapping[str, Mapping[str, Any]], modality_info: Mapping[str, Any]) -> Tuple[Addr, ...]:
    """Every address the state currently holds."""
    out: List[Addr] = []
    for base, entry in state.items():
        if is_view_dependent(base, modality_info) and entry.get("view_num") is not None:
            out.extend(Addr(base, int(v)) for v in entry["view_num"][0].tolist())
        else:
            out.append(Addr(base))
    return tuple(out)


def evict(
    state: Dict[str, Dict[str, Any]],
    addrs: Iterable[Addr],
    modality_info: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """A copy of `state` with `addrs` removed. Never mutates the input."""
    by_base: Dict[str, List[Addr]] = {}
    for addr in addrs:
        by_base.setdefault(addr.base, []).append(addr)

    out: Dict[str, Dict[str, Any]] = {}
    for base, entry in state.items():
        drop_here = by_base.get(base)
        if drop_here is None:
            out[base] = dict(entry)
            continue
        if not is_view_dependent(base, modality_info):
            continue  # whole-object: the entry goes
        views_to_drop = {a.view for a in drop_here}
        if None in views_to_drop:
            continue  # `Addr(base)` on a view-dependent modality means "all of it"
        present = [int(v) for v in entry["view_num"][0].tolist()]
        unknown = views_to_drop - set(present)
        if unknown:
            raise ValueError(
                f"cannot drop {base} view(s) {sorted(unknown)}: state holds {present}"
            )
        keep = [i for i, v in enumerate(present) if v not in views_to_drop]
        if not keep:
            continue
        out[base] = _slice_views(entry, keep, base, modality_info)
    return out


def _slice_views(
    entry: Mapping[str, Any],
    keep_positions: Sequence[int],
    base: str,
    modality_info: Mapping[str, Any],
) -> Dict[str, Any]:
    """Keep only `keep_positions` (positions in `view_num` order) of a multi-view entry."""
    n_tok = int(modality_info[base].max_tokens)
    is_multi_img = modality_info[base].type == "multi_img"
    device = entry["view_num"].device

    # Per-token index list: view at position p owns tokens [p*n_tok, (p+1)*n_tok).
    token_index = torch.tensor(
        [p * n_tok + j for p in keep_positions for j in range(n_tok)],
        dtype=torch.long,
        device=device,
    )
    view_index = torch.tensor(list(keep_positions), dtype=torch.long, device=device)

    out: Dict[str, Any] = dict(entry)
    tensor = entry["tensor"]
    # A multi_img tensor has a real view axis; every other one flattens views into the token axis.
    out["tensor"] = tensor.index_select(1, view_index if is_multi_img else token_index)
    out["view_num"] = entry["view_num"].index_select(1, view_index)
    for key in _PER_TOKEN_KEYS:
        value = entry.get(key)
        if isinstance(value, torch.Tensor):
            out[key] = value.index_select(1, token_index)
    # Recomputed, so a dropped view is not left marked pose-free.
    if entry.get("poseless_views") is not None:
        kept = {int(v) for v in out["view_num"][0].tolist()}
        out["poseless_views"] = frozenset(v for v in entry["poseless_views"] if v in kept)
    return out


def handover(state: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """State -> the `initial_inputs` of the next `generate_chain` call."""
    return {base: dict(entry) for base, entry in state.items()}


# --------------------------------------------------------------------------- starting state

def initialise(
    condition_entries: Mapping[str, Any],
    modality_info: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Turn `{wire_token: entry}` into the chain's starting state."""
    state: Dict[str, Dict[str, Any]] = {}
    for token, raw in condition_entries.items():
        addr = Addr.parse(token)
        base = addr.base
        entry = _entry_to_device(raw, device)
        if entry.get("poseless") and entry.get("centers") is not None:
            entry = dict(entry)
            entry["centers"] = torch.randn_like(entry["centers"])

        if is_view_dependent(base, modality_info):
            views = _views_of(entry, addr)
            if len(views) == 1:
                from ..conditioning.entries import merge_view
                merge_view(state, base, entry, views[0], modality_info, device, as_input=True)
            else:
                from ..conditioning.entries import as_full_input
                state[base] = as_full_input(dict(entry), base, modality_info, device)
            continue

        kind = modality_info[base].get("type")
        if kind in ("seq_text", "seq_token"):
            state[base] = dict(entry)
        elif kind == "input_only_seq_token":
            entry = dict(entry)
            if "mask_valid" not in entry and "input_mask" in entry:
                entry["mask_valid"] = ~entry["input_mask"]
            state[base] = entry
        else:
            from ..conditioning.entries import as_full_input
            state[base] = as_full_input(dict(entry), base, modality_info, device)
    return state


def _views_of(entry: Mapping[str, Any], addr: Addr) -> List[int]:
    if entry.get("view_num") is not None:
        return [int(v) for v in entry["view_num"][0].tolist()]
    if addr.view is not None:
        return [addr.view]
    raise ValueError(
        f"{addr.base} is view-dependent but its entry has no view_num and the key "
        f"{addr.token()!r} carries no view suffix"
    )


def _entry_to_device(entry: Any, device: torch.device) -> Dict[str, Any]:
    if not isinstance(entry, Mapping) or "tensor" not in entry:
        raise TypeError(
            "each condition entry must be a dict carrying 'tensor'. Build it with "
            "`conditions.Builder` rather than by hand."
        )
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in entry.items()
    }


def pose_free_modalities(
    condition_entries: Mapping[str, Any],
    modality_info: Mapping[str, Any],
) -> List[str]:
    """Return modalities containing views without known camera poses."""
    poseless: List[str] = []
    posed: set = set()
    for token, entry in condition_entries.items():
        base = Addr.parse(token).base
        if not is_view_dependent(base, modality_info):
            continue
        if isinstance(entry, Mapping) and entry.get("poseless"):
            if base not in poseless:
                poseless.append(base)
        else:
            posed.add(base)
    both = sorted(set(poseless) & posed)
    if both:
        raise ValueError(
            f"{both} has both pose-free and posed views in one chain. The centres mask is applied "
            f"per modality for the whole chain, so the two cannot coexist — split them into "
            f"separate calls, or give every view of {both} the same camera treatment."
        )
    return poseless
