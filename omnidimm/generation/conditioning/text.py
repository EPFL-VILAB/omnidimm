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
"""Prepare text conditions and generation targets."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import torch

from ...core.address import TEXT_LEVELS
from ...core.modalities import is_text_modality

# Modalities whose data starts with a `vN=M` control token
STRUCTURED_PREFIX_MODALITIES = frozenset({"marvel_text", "metadata_text", "palette"})

_STRUCTURED_PREFIX_RE = re.compile(r"^v\d+=\d+")


def condition(
    modality: str,
    text: Union[str, Sequence[str]],
    tokenizer: Any,
    modality_info: Mapping[str, Any],
    eos_id: int,
    device: torch.device,
    prefix: str = "",
) -> Dict[str, Any]:
    """A full text condition, matching training's `keep='all'`."""
    if not is_text_modality(modality, modality_info):
        raise ValueError(f"{modality!r} is not a text modality")

    max_tokens = int(modality_info[modality].max_tokens)

    if not isinstance(text, str):
        if prefix:
            raise ValueError("prefix is unsupported for chunked list input")

        # Training's list branch: encode chunks independently, append EOS as its own chunk, keep only whole chunks that fit
        chunks = [encoded.ids for encoded in tokenizer.encode_batch(list(text))] + [[eos_id]]
        ids: List[int] = []
        for chunk in chunks:
            if len(ids) + len(chunk) > max_tokens:
                break
            ids.extend(chunk)
        return pack_ids(modality, ids, tokenizer, modality_info, eos_id, device)

    body = f"{prefix}{text}"
    control_id: Optional[int] = None
    match = _STRUCTURED_PREFIX_RE.match(body) if modality in STRUCTURED_PREFIX_MODALITIES else None

    # If there is a structured prefix, extract it and get its token ID
    if match is not None:
        token = match.group(0)
        control_id = tokenizer.token_to_id(token)
        if control_id is None:
            raise ValueError(f"tokenizer has no structured text token {token!r}")
        body = body[len(token) :]

        if not modality.startswith("palette"):
            # Every structured modality but palette puts a space after the control token.
            body = body.lstrip()

    # Properly encode and pack the string with the prefix
    ids = tokenizer.encode(body).ids
    if control_id is not None:
        ids = [control_id] + ids
    ids.append(eos_id)

    return pack_ids(modality, ids[:max_tokens], tokenizer, modality_info, eos_id, device)


def pack_ids(
    modality: str,
    ids: Sequence[int],
    tokenizer: Any,
    modality_info: Mapping[str, Any],
    eos_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Already-tokenised ids as a training-shaped full condition."""
    ids = list(ids)[: int(modality_info[modality].max_tokens)]
    if eos_id in ids:
        ids = ids[: ids.index(eos_id) + 1]
    if not ids:
        raise ValueError(f"cannot build an empty condition for {modality}")

    total = (int(modality_info[modality].max_tokens) + 1) * 2
    pad_id = tokenizer.token_to_id("[PAD]")
    tensor = torch.full((1, total), pad_id, dtype=torch.int32, device=device)

    tensor[0, : len(ids)] = torch.tensor(ids, dtype=torch.int32, device=device)
    input_mask = torch.ones(1, total, dtype=torch.bool, device=device)
    input_mask[:, : len(ids)] = False

    return {
        "tensor": tensor,
        "input_mask": input_mask,
        "target_mask": torch.ones_like(input_mask),
        "decoder_attention_mask": torch.zeros_like(input_mask),
        "_generation_role": "condition",
    }


def generated_to_condition(
    modality: str,
    generated: Mapping[str, torch.Tensor],
    tokenizer: Any,
    modality_info: Mapping[str, Any],
    eos_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Convert a generated text buffer into a safe condition for later steps"""
    from ...tokenizers.text.utils import get_sentinel_to_id_mapping, merge_span_masking

    tensor = generated["tensor"][0]

    input_ids = tensor[generated["input_mask"][0] == 0].tolist()
    target_ids = tensor[generated["target_mask"][0] == 0].tolist()

    sentinels = set(get_sentinel_to_id_mapping(tokenizer).values())
    merged = merge_span_masking(input_ids, target_ids, sentinel_ids=sentinels)
    merged = [token for token in merged if token not in sentinels]

    return pack_ids(modality, merged, tokenizer, modality_info, eos_id, device)


def seeded_target(
    modality: str,
    prefix: str,
    tokenizer: Any,
    modality_info: Mapping[str, Any],
    device: torch.device,
    target_max_len: Optional[int] = None,
) -> Dict[str, Any]:
    """A text target seeded with an arbitrary prefix that survives `merge_span_masking`."""
    from ...tokenizers.text.utils import get_sentinel_to_id_mapping

    modality_max = int(modality_info[modality].max_tokens)
    if target_max_len is None:
        target_max_len = modality_max
    if target_max_len > modality_max:
        raise ValueError(
            f"{modality} target_max_len={target_max_len} exceeds the trained maximum {modality_max}"
        )
    if target_max_len < 3:
        raise ValueError("target_max_len must be at least 3 — start sentinel, a slot, end sentinel")

    sentinels = get_sentinel_to_id_mapping(tokenizer)
    start, end = sentinels[1], sentinels[2]
    pad_id = tokenizer.token_to_id("[PAD]")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False).ids if prefix else []
    if prefix and not prefix_ids:
        raise ValueError(f"could not encode text seed prefix {prefix!r} for {modality}")

    input_ids = prefix_ids + [start]
    target_ids = [start] + [pad_id] * (target_max_len - 2) + [end]
    tensor = torch.tensor(input_ids + target_ids, dtype=torch.int32, device=device).unsqueeze(0)
    input_mask = torch.cat(
        [
            torch.zeros(1, len(input_ids), dtype=torch.bool, device=device),
            torch.ones(1, len(target_ids), dtype=torch.bool, device=device),
        ],
        dim=1,
    )
    return {
        "tensor": tensor,
        "input_mask": input_mask,
        "target_mask": ~input_mask,
        "decoder_attention_mask": torch.zeros_like(input_mask),
        "_generation_role": "seeded_target",
    }


def target(
    modality: str,
    tokenizer: Any,
    modality_info: Mapping[str, Any],
    device: torch.device,
    level: Optional[int] = None,
    target_max_len: Optional[int] = None,
) -> Dict[str, Any]:
    """A text target asking for a specific level of detail"""
    if not is_text_modality(modality, modality_info):
        raise ValueError(f"{modality!r} is not a text modality")

    allowed = TEXT_LEVELS.get(modality)
    if allowed is None or allowed == (0,):
        if level not in (None, 0):
            raise ValueError(f"{modality} defines no detail levels, got level={level}")
        prefix = ""
    else:
        if level is None:
            from ...core.address import TEXT_LEVEL_DEFAULTS

            level = TEXT_LEVEL_DEFAULTS[modality]
        if level not in allowed:
            raise ValueError(f"{modality} level must be one of {allowed}, got {level}")
        prefix = f"v0={int(level)}"

    return seeded_target(modality, prefix, tokenizer, modality_info, device, target_max_len)


def is_pending_target(
    modality: str,
    entry: Mapping[str, Any],
    modality_info: Mapping[str, Any],
) -> bool:
    """True for a seeded text target that must wait for its own step rather than condition now"""
    if not is_text_modality(modality, modality_info):
        return False

    role = entry.get("_generation_role")
    if role == "condition":
        return False

    if role == "seeded_target":
        return True

    input_mask = entry.get("input_mask")
    if input_mask is None:
        return False

    return bool(input_mask.any()) and bool((~input_mask).any())


##################### Palette #####################


def palette_text(colors: Sequence[Any]) -> str:
    """RGB triples -> the palette encoding `v0=<n>v1=<r>v2=<g>v3=<b>...`"""
    triples = [rgb_triple(c) for c in colors]
    if not triples:
        raise ValueError("need at least one colour")
    return f"v0={len(triples)}" + "".join(f"v1={r}v2={g}v3={b}" for r, g, b in triples)


def rgb_triple(colour: Any) -> tuple:
    """One colour as `(r, g, b)` ints in 0..255, from `'#RRGGBB'` / `'#RGB'` / a 3-sequence."""
    if isinstance(colour, str):
        text = colour.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) != 6:
            raise ValueError(f"expected '#RRGGBB' or '#RGB', got {colour!r}")
        return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))
    values = list(colour)
    if len(values) != 3:
        raise ValueError(f"expected 3 channels, got {colour!r}")
    if any(isinstance(v, float) for v in values):
        values = [v * 255 for v in values]
    return tuple(max(0, min(255, int(round(v)))) for v in values)


def palette_fits(max_tokens: int) -> int:
    """How many colours fit in a palette result: 1 count token + 3 per colour + EOS."""
    return (max_tokens - 2) // 3
