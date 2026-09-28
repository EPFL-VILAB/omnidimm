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
"""The decoding step: entries in, one `sampler.generate` call, tokens out."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

import torch
from loguru import logger

from ...model.sampler import (
    build_chained_generation_schedules,
    init_empty_target_modality,
    init_full_input_modality,
    init_io_modality,
)

from ..conditioning import entries as E
from ..conditioning import rays, text as text_mod
from ...core.address import Addr
from ...core.modalities import is_text_modality, is_view_dependent

#: Defaults for anything a step does not set. Same values as `chain.DEFAULT_GEN_PARAMS`.
DEFAULT_GEN_PARAMS: Dict[str, Any] = {
    "decoding_steps": 16,
    "temps": 0.0,
    "cfg_scales": 2.0,
    "autoregression_schemes": "maskgit",
    "token_decoding_schedules": "linear",
    "temp_schedules": "constant",
    "cfg_schedules": "constant",
}


@dataclass
class StepResult:
    """One step's output, and enough shape information to merge it back into state."""

    targets: List[Addr]
    target_domains: List[str]
    views_per_domain: Dict[str, List[Optional[int]]]
    new_views_per_domain: Dict[str, List[int]]
    raw: Dict[str, Any]
    decoded: Dict[str, Any] = field(default_factory=dict)


def broadcast(param: Any, n: int) -> List[Any]:
    if isinstance(param, list):
        if len(param) == 1 and n > 1:
            return param * n
        if len(param) != n:
            raise ValueError(f"param list length {len(param)} != {n} target domains")
        return list(param)
    return [param] * n


def resolve_params(
    target_domains: List[str],
    step_params: Optional[Mapping[str, Any]],
    defaults: Mapping[str, Any],
    modality_info: Mapping[str, Any],
) -> Dict[str, List[Any]]:
    """Per-domain sampler settings."""
    merged = {**defaults, **(step_params or {})}
    if step_params is None or "autoregression_schemes" not in step_params:
        merged["autoregression_schemes"] = [
            "autoregressive" if is_text_modality(m, modality_info) else merged["autoregression_schemes"]
            for m in target_domains
        ]
    return {key: broadcast(value, len(target_domains)) for key, value in merged.items()}


def initialise_masks(
    cfg: Any,
    cond_domains: List[str],
    target_domains: List[str],
    tokens_per_target: List[int],
    sampler_input: Dict[str, Any],
    eos_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Set token masks for inputs, targets, and modalities used as both."""
    per_target = dict(zip(target_domains, tokens_per_target))
    io = list(set(cond_domains) & set(target_domains))
    condition_only = list(set(cond_domains) - set(target_domains))
    target_only = list(set(target_domains) - set(cond_domains))

    for modality in io:
        sampler_input = init_io_modality(
            sampler_input, cfg.modality_info, modality, per_target[modality], device, eos_id=eos_id,
        )
    for modality in condition_only:
        if sampler_input[modality].get("_generation_role") == "condition":
            continue
        sampler_input = init_full_input_modality(
            sampler_input, cfg.modality_info, modality, device, eos_id=eos_id,
        )
    for modality in target_only:
        sampler_input = init_empty_target_modality(
            sampler_input, cfg.modality_info, modality, 1, per_target[modality], device,
        )
    return sampler_input


def generate_step(
    *,
    cfg: Any,
    sampler: Any,
    pool: Any,
    text_tokenizer: Any,
    device: torch.device,
    state: Dict[str, Dict[str, Any]],
    targets: List[Addr],
    poses: Mapping[int, Any],
    step_params: Optional[Mapping[str, Any]],
    defaults: Mapping[str, Any],
    seed: int,
    top_p: float,
    top_k: float,
    verbose: bool,
    cfg_include_io_targets: bool,
    guidance: Optional[Any] = None,
) -> StepResult:
    """Run one step. `state` is read, not written — the caller merges the result back."""
    info = cfg.modality_info

    views_per_domain: Dict[str, List[Optional[int]]] = {}
    target_domains: List[str] = []
    for addr in targets:
        if addr.base not in views_per_domain:
            views_per_domain[addr.base] = []
            target_domains.append(addr.base)
        views_per_domain[addr.base].append(addr.view)

    # 2.
    sampler_input: Dict[str, Any] = {}
    for modality, entry in state.items():
        if modality in target_domains:
            continue
        if text_mod.is_pending_target(modality, entry, info):
            continue
        sampler_input[modality] = E.shallow_clone(entry)

    # 3. IO vs target-only.
    io_targets: List[str] = []
    target_only: List[str] = []
    for modality in target_domains:
        if is_view_dependent(modality, info) and modality in state:
            io_targets.append(modality)
        elif (
            is_text_modality(modality, info)
            and modality in state
            and state[modality].get("input_mask") is not None
            and bool((~state[modality]["input_mask"]).any())
        ):
            # A seeded text target: the prefix is conditioning and the suffix is slots to fill.
            io_targets.append(modality)
        else:
            target_only.append(modality)

    # 4. assemble each target's entry.
    new_views_per_domain: Dict[str, List[int]] = {}
    for modality in target_domains:
        if is_view_dependent(modality, info):
            wanted = views_per_domain[modality]
            if any(v is None for v in wanted):
                raise ValueError(f"{modality} is view-dependent — every target needs a view index")
            held = state.get(modality)
            held_views = E.held_views(held) if held else []
            fresh = [v for v in wanted if v not in held_views]
            new_views_per_domain[modality] = fresh

            tensors: List[torch.Tensor] = []
            centers: List[torch.Tensor] = []
            order: List[int] = []
            if held is not None:
                tensors.append(held["tensor"])
                centers.append(held["centers"])
                order.extend(held_views)
            for view in fresh:
                if view not in poses:
                    raise ValueError(f"poses[{view}] missing — needed for {modality} view {view}")
                matrix = E.to_matrix(poses[view])
                placeholder = E.empty_view(
                    modality, view, _centers_for(pool, modality, matrix, info, device), info, device,
                )
                tensors.append(placeholder["tensor"])
                centers.append(placeholder["centers"])
                order.append(view)

            total = sum(t.shape[1] for t in tensors) if tensors else 0
            sampler_input[modality] = {
                "tensor": torch.cat(tensors, dim=1) if tensors else None,
                "centers": torch.cat(centers, dim=1) if centers else None,
                "view_num": E.view_num(order, device),
                "input_mask": torch.zeros(1, total, dtype=torch.bool, device=device),
                "target_mask": torch.ones(1, total, dtype=torch.bool, device=device),
            }
            # The model's view budget for this modality is set per step.
            info[modality].min_views = len(order)
            info[modality].max_views = len(order)
            continue

        if modality in io_targets and is_text_modality(modality, info):
            sampler_input[modality] = E.shallow_clone(state[modality])
            new_views_per_domain[modality] = []
            continue

        extras = {"centers": state[modality]["centers"]} if (
            modality in state and "centers" in state[modality]
        ) else {}
        entry = E.empty_global(modality, info, device, extras)
        if info[modality].get("requires_centers", False) and "centers" not in entry:
            entry = E.inject_centers(modality, entry, info, device)
        sampler_input[modality] = entry
        new_views_per_domain[modality] = []

    # 5.
    cond_domains = [m for m in sampler_input if m not in target_only]
    if cfg_include_io_targets:
        # Optionally apply guidance to modalities used as both inputs and targets.
        cfg_cond_domains = list(cond_domains)
    else:
        cfg_cond_domains = [m for m in cond_domains if m not in target_domains]

    # 6. token counts per domain.
    tokens_per_target: List[int] = []
    for modality in target_domains:
        if modality in io_targets:
            if is_view_dependent(modality, info):
                per_view = int(info[modality].max_tokens)
                count = per_view * len(new_views_per_domain[modality])
                tokens_per_target.append(count)
                cfg.io_modality_info[modality].target_toks = count
            else:
                count = int(state[modality]["input_mask"].sum().item())
                tokens_per_target.append(count)
                if hasattr(cfg, "io_modality_info") and modality in cfg.io_modality_info:
                    cfg.io_modality_info[modality].target_toks = count
        elif is_view_dependent(modality, info):
            tokens_per_target.append(int(info[modality].max_tokens) * len(views_per_domain[modality]))
        else:
            tokens_per_target.append(int(info[modality].max_tokens))

    sampler_input = {
        k: (v if not isinstance(v, dict) else {
            kk: (vv.to(device) if isinstance(vv, torch.Tensor) else vv) for kk, vv in v.items()
        })
        for k, v in sampler_input.items()
    }
    initialise_masks(cfg, cond_domains, target_domains, tokens_per_target,
                     sampler_input, text_tokenizer.eos_id, device)

    params = resolve_params(target_domains, step_params, defaults, info)
    if guidance is not None:
        # The weight vector, not a scalar — see `Step.gen_params`.
        params["cfg_scales"] = [guidance.weights()]
    elif not cfg_cond_domains and any(float(s) != 1.0 for s in params["cfg_scales"]):
        # Warn when guidance has no conditioning domains to act on.
        warnings.warn(
            f"step targeting {target_domains} sets cfg_scales={params['cfg_scales']} but has no "
            f"CFG conditioning domains, so guidance is a no-op (1.0 is the explicit 'off'). "
            f"cond={cond_domains}, all of which are also targets. Pass "
            f"cfg_include_io_targets=True to guide on the target's own existing views, or add a "
            f"non-target conditioning modality.",
            RuntimeWarning,
            stacklevel=3,
        )

    schedule = build_chained_generation_schedules(
        cond_domains=cfg_cond_domains,
        target_domains=target_domains,
        tokens_per_target=tokens_per_target,
        autoregression_schemes=params["autoregression_schemes"],
        decoding_steps=params["decoding_steps"],
        token_decoding_schedules=params["token_decoding_schedules"],
        temps=params["temps"],
        temp_schedules=params["temp_schedules"],
        cfg_scales=params["cfg_scales"],
        cfg_schedules=params["cfg_schedules"],
        cfg_grow_conditioning=cfg.cfg_grow_conditioning,
    )
    if verbose:
        logger.info(
            f"  cond={cond_domains} cfg_cond={cfg_cond_domains} "
            f"target={target_domains} tokens={tokens_per_target}"
        )

    if guidance is not None:
        from . import guidance as guidance_mod

        raw = guidance_mod.generate(
            sampler=sampler,
            sampler_input=sampler_input,
            guidance=guidance,
            target_domains=target_domains,
            modality_info=info,
            schedule=schedule,
            text_tokenizer=text_tokenizer,
            seed=seed,
            top_p=top_p,
            top_k=top_k,
            verbose=verbose,
        )
    else:
        raw = sampler.generate(
            sampler_input,
            schedule,
            text_tokenizer=text_tokenizer,
            verbose=verbose,
            seed=seed,
            top_p=top_p,
            top_k=top_k,
        )
    return StepResult(
        targets=list(targets),
        target_domains=target_domains,
        views_per_domain=views_per_domain,
        new_views_per_domain=new_views_per_domain,
        raw=raw,
    )


def merge_into_state(
    state: Dict[str, Dict[str, Any]],
    result: StepResult,
    cfg: Any,
    pool: Any,
    text_tokenizer: Any,
    device: torch.device,
) -> None:
    """Fold a step's output back into state, in place, as conditioning for later steps."""
    info = cfg.modality_info
    for modality in result.target_domains:
        produced = result.raw[modality]
        if is_view_dependent(modality, info):
            order = [int(v) for v in produced["view_num"][0].tolist()]
            n_tok = int(info[modality].max_tokens)
            for view in result.new_views_per_domain[modality]:
                position = order.index(view)
                E.merge_view(
                    state,
                    modality,
                    {
                        "tensor": produced["tensor"][:, position * n_tok:(position + 1) * n_tok],
                        "centers": produced["centers"][:, position * n_tok:(position + 1) * n_tok],
                        "view_num": E.view_num([view], device),
                    },
                    view,
                    info,
                    device,
                    as_input=True,
                )
        elif is_text_modality(modality, info):
            state[modality] = text_mod.generated_to_condition(
                modality, produced, pool.tokenizers[modality], info,
                text_tokenizer.eos_id, device,
            )
        else:
            state[modality] = {
                **{k: v for k, v in produced.items() if k in ("tensor", "centers", "view_num")},
                "input_mask": torch.zeros_like(produced["target_mask"]),
                "target_mask": torch.ones_like(produced["target_mask"]),
            }


def _centers_for(pool: Any, modality: str, matrix: Any, info: Mapping[str, Any], device) -> torch.Tensor:
    if modality == "DINOv2-B14-global":
        return rays.dino_global_centers(matrix, int(info[modality].max_tokens), device)
    return rays.make_rays(
        modality, matrix, info, pool.dataset_for_rays(modality), device, flat=True,
    )
