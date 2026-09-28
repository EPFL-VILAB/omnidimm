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
"""Multi-condition guidance: one CFG weight per condition *group* instead of one blended scale."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Tuple

import torch
from loguru import logger

from ...model.sampler import (
    empty_img_modality,
    empty_seq_emb_modality,
    empty_seq_modality,
)

from ..spec import Guidance

#: Target types `multi_guided_*_step_batched` can decode. Everything else is standard-CFG only.
GUIDABLE_TARGET_TYPES = ("img", "non_seq", "multi_non_seq", "multi_img")


def check(guidance: Guidance, target_domains: List[str], modality_info: Mapping[str, Any]) -> None:
    """Everything that can be known before any tensor is touched."""
    if len(target_domains) != 1:
        raise ValueError(
            f"multi-guided generation takes one target modality per step, got {target_domains}. "
            f"`generate_multi_guided` grows its own conditioning on a target change, which would "
            f"compete with the chain loop; split the step instead."
        )
    target = target_domains[0]
    kind = modality_info[target].get("type")
    if kind not in GUIDABLE_TARGET_TYPES:
        raise NotImplementedError(
            f"{target} has type {kind!r}, which `multi_guided_*_step_batched` cannot decode "
            f"(only {list(GUIDABLE_TARGET_TYPES)}, and there is no autoregressive multi-guided "
            f"scheme). Text targets keep standard CFG: pass `params={{'cfg_scales': <float>}}` "
            f"instead of `guidance=`."
        )
    for group in guidance.groups:
        for addr in group.addrs:
            addr.check_known(modality_info)
            if addr.base == target:
                raise ValueError(
                    f"{addr.base} is this step's target, so it cannot also be a guidance group. "
                    f"To guide on a target's own existing views use `cfg_include_io_targets=True` "
                    f"with a scalar cfg_scale."
                )


def build(
    sampler_input: Mapping[str, Any],
    guidance: Guidance,
    target_domains: List[str],
    modality_info: Mapping[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[float]]:
    """`(uncond_dict, cond_dicts, weights)` for `sampler.generate_multi_guided`."""
    check(guidance, target_domains, modality_info)

    grouped: List[str] = []
    for group in guidance.groups:
        for addr in group.addrs:
            if addr.base not in sampler_input:
                raise ValueError(
                    f"guidance group {group.label()!r} names {addr.base}, which is not "
                    f"conditioning this step. Present: {sorted(sampler_input)}."
                )
            grouped.append(addr.base)

    uncond = _empty(sampler_input, grouped, modality_info)
    cond_dicts = [
        _empty(sampler_input, [m for m in grouped if m not in _bases(group)], modality_info)
        for group in guidance.groups
    ]
    weights = [float(group.weight) for group in guidance.groups]

    target = target_domains[0]
    _hide_pending_targets(uncond, target, modality_info)
    for cond in cond_dicts:
        _hide_pending_targets(cond, target, modality_info)

    unguided = [m for m in sampler_input if m not in grouped and m != target]
    logger.info(
        f"multi-guided {target}: {len(cond_dicts)} group(s) weights={weights} "
        f"unguided={unguided} — {len(cond_dicts) + 1} forward passes per decoding step "
        f"(standard CFG is 2)"
    )
    return uncond, cond_dicts, weights


def _bases(group: Any) -> List[str]:
    return [addr.base for addr in group.addrs]


def _empty(
    sampler_input: Mapping[str, Any],
    modalities: List[str],
    modality_info: Mapping[str, Any],
) -> Dict[str, Any]:
    """A deep copy of `sampler_input` with `modalities` replaced by their empty form."""
    out = copy.deepcopy(dict(sampler_input))
    for modality in modalities:
        kind = modality_info[modality].get("type")
        if kind in ("seq_text", "seq_token"):
            out = empty_seq_modality(out, modality)
        elif kind == "input_only_seq_token":
            out = empty_seq_emb_modality(out, modality)
        else:
            out = empty_img_modality(out, modality)
    return out


def _hide_pending_targets(
    mod_dict: Dict[str, Any],
    target: str,
    modality_info: Mapping[str, Any],
) -> None:
    """Zero every not-yet-generated token and hide it from the model. Ported from single-guided."""
    for modality, entry in mod_dict.items():
        if not isinstance(entry, dict) or entry.get("target_mask") is None:
            continue
        pending = ~entry["target_mask"]
        if not bool(pending.any()):
            # Also why `multi_img`, whose tensor has a view axis the mask does not, is safe here.
            continue
        entry["tensor"][pending] = 0
        if modality != target:
            entry["target_mask"] = torch.ones_like(entry["target_mask"], dtype=torch.bool)


def generate(
    *,
    sampler: Any,
    sampler_input: Mapping[str, Any],
    guidance: Guidance,
    target_domains: List[str],
    modality_info: Mapping[str, Any],
    schedule: List[Dict[str, Any]],
    text_tokenizer: Any,
    seed: int,
    top_p: float,
    top_k: float,
    verbose: bool,
) -> Dict[str, Any]:
    """One multi-guided step. Returns the same mod_dict shape as `sampler.generate`."""
    uncond, cond_dicts, weights = build(
        sampler_input, guidance, target_domains, modality_info,
    )
    for index, entry in enumerate(schedule):
        scale = entry.get("cfg_scale")
        length = len(scale) if hasattr(scale, "__len__") else 1
        if length != len(cond_dicts):
            raise ValueError(
                f"schedule step {index} carries {length} cfg weight(s) but there are "
                f"{len(cond_dicts)} condition groups. `generate_multi_guided` zips the two and "
                f"`zip` truncates silently, so this would drop "
                f"{abs(len(cond_dicts) - length)} group(s)."
            )
    return sampler.generate_multi_guided(
        uncond,
        cond_dicts,
        schedule,
        top_k=top_k,
        top_p=top_p,
        text_tokenizer=text_tokenizer,
        verbose=verbose,
        seed=seed,
    )
