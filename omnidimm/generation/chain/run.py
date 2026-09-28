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
"""Run a generation chain across the selected models."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from loguru import logger

from ...core import params as sampler_params
from ...core.address import Addr
from ...core.modalities import is_text_modality, is_view_dependent
from ..camera import Cameras, CameraSpec
from ..camera import resolve as resolve_cameras
from ..conditioning import text as text_mod
from ..conditioning.build import Condition
from ..decode import DECODERS, Decoded, decode
from ..plan import Plan
from ..plan import plan as build_plan
from ..spec import ChainSpec
from ..suite import ModelSuite
from . import state as state_mod
from .step import DEFAULT_GEN_PARAMS, StepResult, generate_step, merge_into_state


@dataclass
class Result:
    """What a run produced, plus enough provenance to interpret it."""

    state: Dict[str, Dict[str, Any]]
    steps: List[StepResult]
    plan: Plan
    condition: Condition = field(default_factory=Condition)
    # Input + output cameras
    cameras: Cameras = field(default_factory=lambda: Cameras(poses={}))

    def step_for(self, addr: Addr) -> Optional[StepResult]:
        """Return the last step for an address, or ``None`` if it was not generated."""
        for step in reversed(self.steps):
            if addr.base not in step.target_domains:
                continue
            if addr.view is None or addr.view in step.views_per_domain.get(addr.base, []):
                return step
        return None

    def decoded(self, addr: Addr) -> Any:
        step = self.step_for(addr)
        if step is None:
            return None
        return step.decoded.get(addr.base)


def run(
    spec: ChainSpec,
    suite: ModelSuite,
    condition: Union[Condition, Mapping[str, Any]],
    cameras: Optional[Union[CameraSpec, Mapping[int, Any]]] = None,
    *,
    seed: Optional[int] = None,
    detokenize: Union[bool, Sequence[bool]] = False,
    top_p: Optional[float] = None,
    top_k: Optional[float] = None,
    default_params: Optional[Mapping[str, Any]] = None,
    verbose: bool = True,
    strict: bool = False,
    use_diffusion_decoder: Optional[bool] = None,
    cfg_include_io_targets: Optional[bool] = None,
    on_step: Optional[Callable[[int, StepResult], None]] = None,
    log: Callable[[str], None] = print,
) -> Result:
    """Execute `spec` on `suite`, starting from `condition`."""
    # Make a `Condition` if the input wasn't one already
    if not isinstance(condition, Condition):
        condition = Condition(entries=dict(condition))

    # Get the input + output cameras
    resolved = _resolve(cameras, condition.cameras)

    cfg = suite.cfg
    info = cfg.modality_info
    spec.validate(info)

    # Convert the ChainSpec into a Plan that groups steps by model and reports the evictions
    # This is suite dependent, while the ChainSpec is not
    the_plan = build_plan(
        spec,
        suite.capabilities(),
        default_model=suite.default,
        held=_held(condition.entries, info),
        strict=strict,
    )
    if verbose:
        log(condition.describe())
        log(the_plan.describe(spec))

    # Which steps to detokenize
    detok_per = [bool(detokenize)] * len(spec) if isinstance(detokenize, bool) else list(detokenize)
    if len(detok_per) != len(spec):
        raise ValueError(f"detokenize has {len(detok_per)} entries for {len(spec)} steps")

    if seed is None:
        seed = cfg.seed
    if top_p is None:
        top_p = cfg.top_p
    if top_k is None:
        top_k = cfg.top_k
    if cfg_include_io_targets is None:
        cfg_include_io_targets = bool(cfg.get("cfg_include_io_targets", False))
    defaults = {**DEFAULT_GEN_PARAMS, **(default_params or {})}

    # The measured per-target sampler settings, from `conf/sampler.yaml`.
    node = cfg.get("sampler_params")
    table, fallback = sampler_params.from_config(node) if node is not None else (None, None)

    # Make an actual generation state
    state = state_mod.initialise(condition.entries, info, suite.device)

    # Properly determine pose-free modalities
    pose_free = state_mod.pose_free_modalities(condition.entries, info)

    # Results for each step
    results: List[Optional[StepResult]] = [None] * len(spec)

    with ExitStack() as stack:
        # Route the pose-free modalities through `centers_mask_token`, as training did.
        for model_name in _models_to_mask(the_plan):
            for modality in pose_free:
                stack.enter_context(_centers_masked(suite[model_name].model, modality))

        for group_index, group in enumerate(the_plan.runs):
            if group.evict_before:
                if verbose:
                    log(f"  drop {[str(a) for a in group.evict_before]}")
                state = state_mod.evict(state, group.evict_before, info)

            model = suite[group.model]

            for index in group.steps:
                step = spec.steps[index]
                if verbose:
                    log(f"  [{group.model}] step {index}: {step}")
                _seed_text_levels(state, step, model.cfg, suite, log if verbose else None)
                result = generate_step(
                    cfg=model.cfg,
                    sampler=model.sampler,
                    pool=suite.pool,
                    text_tokenizer=suite.text_tokenizer,
                    device=suite.device,
                    state=state,
                    targets=list(step.targets),
                    poses=resolved.poses,
                    step_params=step.gen_params(table, fallback),
                    defaults=defaults,
                    seed=int(seed),
                    top_p=float(top_p),
                    top_k=float(top_k),
                    verbose=verbose,
                    cfg_include_io_targets=bool(cfg_include_io_targets),
                    guidance=step.guidance,
                )
                merge_into_state(
                    state, result, model.cfg, suite.pool, suite.text_tokenizer, suite.device
                )
                if detok_per[index]:
                    _decode(result, suite, model, state, use_diffusion_decoder)
                results[index] = result
                if on_step is not None:
                    try:
                        on_step(index, result)
                    except Exception as exc:  # noqa: BLE001 — a callback must not kill a chain
                        logger.warning(f"on_step callback failed: {exc}")
                _release()

            if group.evict_after:
                if verbose:
                    log(f"  drop {[str(a) for a in group.evict_after]} (feed_back=False)")
                state = state_mod.evict(state, group.evict_after, info)

    missing = [i for i, r in enumerate(results) if r is None]
    if missing:
        raise RuntimeError(f"steps {missing} produced no output — the plan lost them")
    return Result(
        state=state,
        steps=[r for r in results if r is not None],
        plan=the_plan,
        condition=condition,
        cameras=resolved,
    )


# --------------------------------------------------------------------------- helpers


def _resolve(
    cameras: Optional[Union[CameraSpec, Mapping[int, Any]]],
    from_condition: Cameras,
) -> Cameras:
    """The chain's full camera table: the condition's INPUT cameras plus any declared in `cameras`."""
    if cameras is None:
        return from_condition

    declared = (
        Cameras(poses=dict(cameras)) if isinstance(cameras, Mapping) else resolve_cameras(cameras)
    )
    return from_condition.union(declared, strict=False)


def _seed_text_levels(state: Dict[str, Any], step: Any, cfg: Any, suite: Any, log) -> None:
    """Put a `v0=<level>` control prefix in state for any text target that asked for a level."""
    info = cfg.modality_info
    for addr in step.targets:
        if addr.level is None or not is_text_modality(addr.base, info):
            continue
        state[addr.base] = text_mod.target(
            addr.base,
            suite.text_tokenizer,
            info,
            suite.device,
            level=int(addr.level),
        )
        if log is not None:
            log(f"    seeded {addr.base} with the level control v0={int(addr.level)}")


def _held(entries: Mapping[str, Any], modality_info: Mapping[str, Any]) -> Tuple[Addr, ...]:
    """The addresses the condition occupies."""
    out: List[Addr] = []
    for key, value in entries.items():
        addr = Addr.parse(key)
        view_num = value.get("view_num") if isinstance(value, Mapping) else None
        if (
            view_num is not None
            and addr.base in modality_info
            and is_view_dependent(addr.base, modality_info)
        ):
            out.extend(Addr(addr.base, int(v)) for v in view_num[0].tolist())
        else:
            out.append(addr)
    return tuple(out)


def _models_to_mask(plan: Any) -> List[str]:
    """Every model the plan runs, deduplicated."""
    return sorted({run.model for run in plan.runs})


@contextmanager
def _centers_masked(model: torch.nn.Module, modality: str):
    """Force the encoder's `centers_mask_token` path on for the duration of the chain."""
    encoder = getattr(model, "module", model).encoder_embeddings[modality]
    if not hasattr(encoder, "_sample_centers_mask"):
        raise ValueError(f"{modality} encoder is not a MultiviewImageEncoderEmbedding")
    if getattr(encoder, "mask_centers_prob", 0.0) <= 0.0 and not getattr(
        encoder, "always_mask_centers", False
    ):
        raise ValueError(f"{modality}: encoder has no centers_mask_token — it cannot run pose-free")
    original = encoder._sample_centers_mask

    def all_masked(centers: torch.Tensor) -> torch.Tensor:
        return torch.ones(
            centers.shape[0], centers.shape[1], dtype=torch.bool, device=centers.device
        )

    encoder._sample_centers_mask = all_masked
    try:
        yield
    finally:
        encoder._sample_centers_mask = original


def _decode(
    result: StepResult,
    suite: ModelSuite,
    model: Any,
    state: Mapping[str, Any],
    use_diffusion_decoder: Optional[bool],
) -> None:
    """Decode this step's targets into `result.decoded`, one `Decoded` per modality."""
    import traceback

    info = model.cfg.modality_info
    for modality in result.target_domains:
        if modality not in DECODERS:
            # Retrieval modalities decode by FAISS lookup, which is a separate capability.
            continue
        try:
            n_views = 1
            if is_view_dependent(modality, info) and modality in state:
                n_views = int(state[modality]["view_num"].shape[1])
            ctx = suite.pool.decode_context(
                modality,
                n_views=n_views,
                use_diffusion_decoder=use_diffusion_decoder,
            )
            result.decoded[modality] = decode(modality, result.raw[modality], ctx)
        except Exception as exc:  # noqa: BLE001
            causes: List[str] = []
            cause = getattr(exc, "__cause__", None)
            while cause is not None and len(causes) < 8:
                causes.append(f"caused by {type(cause).__name__}: {cause}")
                cause = getattr(cause, "__cause__", None)
            message = f"{type(exc).__name__}: {exc}"
            if causes:
                message += " | " + " | ".join(causes)
            logger.error(f"failed to decode {modality}: {message}")
            result.decoded[modality] = Decoded(modality=modality, degraded=message)
            result.decoded[modality].raw = traceback.format_exc()


def _release() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = ["Result", "run"]
