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
"""Choose models for chain steps and plan changes to the conditioning state."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

from ..core.address import Addr
from .spec import AUTO, ChainSpec, Step


@dataclass(frozen=True)
class Capability:
    """What one checkpoint can and should be asked for."""

    name: str
    out_domains: FrozenSet[str]
    finetuned_for: Optional[FrozenSet[str]] = None
    feed_back: bool = True

    def specificity(self) -> int:
        """Lower is more specific. An unrestricted model is never chosen by specificity."""
        return len(self.finetuned_for) if self.finetuned_for is not None else 1 << 30


@dataclass(frozen=True)
class Run:
    """One `generate_chain` call: consecutive steps that share a model."""

    model: str
    steps: Tuple[int, ...]  # indices into `ChainSpec.steps`
    evict_before: Tuple[Addr, ...] = ()
    evict_after: Tuple[Addr, ...] = ()  # non-empty only for a `feed_back=False` model


@dataclass(frozen=True)
class Plan:
    """A set of `Run`s that together realise a `ChainSpec`"""

    runs: Tuple[Run, ...]
    notes: Tuple[str, ...] = ()  # things worth printing, already warned where due

    @property
    def step_models(self) -> Tuple[str, ...]:
        """One model name per step, parallel to `spec.steps`"""
        return tuple(run.model for run in self.runs for _ in run.steps)

    def describe(self, spec: ChainSpec) -> str:
        """Summarize the planned models, steps, and dropped conditions."""
        lines = [f"plan: {len(spec.steps)} step(s) in {len(self.runs)} call(s)"]
        for run in self.runs:
            if run.evict_before:
                lines.append(f"  drop  {', '.join(str(a) for a in run.evict_before)}")
            body = " ; ".join(str(spec.steps[i]) for i in run.steps)
            lines.append(f"  [{run.model}] {body}")
            if run.evict_after:
                lines.append(
                    f"  drop  {', '.join(str(a) for a in run.evict_after)} " f"(feed_back=False)"
                )
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)


def route_step(
    step: Step,
    caps: Mapping[str, Capability],
    default_model: str,
) -> Tuple[str, Optional[str]]:
    """`(model_name, note)` for one step. `note` is non-None when the choice is worth saying."""
    # Make sure a pinned model is actually available
    if step.model is not None and step.model != AUTO:
        if step.model not in caps:
            raise KeyError(
                f"step {step} pins model {step.model!r}, which is not in the suite. "
                f"Loaded: {sorted(caps)}"
            )
        return step.model, None

    # Get the most specific model that covers all the bases in this step
    bases = {a.base for a in step.targets}
    covering = sorted(
        (cap.specificity(), name)
        for name, cap in caps.items()
        if cap.finetuned_for is not None and bases <= cap.finetuned_for
    )

    # If there is a covering model, return the most specific one
    if covering:
        return covering[0][1], None

    # If no covering model is found, return the default model
    return default_model, None


def _check_capability(step: Step, cap: Capability, index: int) -> Optional[str]:
    """A hard check raises an error, and a soft check returns the warning text."""
    bases = sorted({a.base for a in step.targets})

    # Check that the model has an output head for every base in the step
    missing = [b for b in bases if b not in cap.out_domains]
    if missing:
        raise ValueError(
            f"step {index} ({step}): model {cap.name!r} has no output head for {missing}. "
            f"Its out_domains has {len(cap.out_domains)} entries; this is a wrong-checkpoint "
            f"error, not a quality one."
        )

    # Check that the model was finetuned at all
    if cap.finetuned_for is None:
        return None

    # Check that the model was finetuned for every base in the step
    off = [b for b in bases if b not in cap.finetuned_for]
    if not off:
        return None

    # Warn that the model is being asked to generate something it was not finetuned for
    return (
        f"step {index} ({step}) is routed to {cap.name!r}, which was only finetuned to "
        f"produce {sorted(cap.finetuned_for)} — {off} is off-distribution for it. Expect "
        f"degraded output; pin a different model for this step, or split it."
    )


def plan(
    spec: ChainSpec,
    caps: Mapping[str, Capability],
    default_model: str,
    held: Iterable[Addr] = (),
    *,
    strict: bool = False,
) -> Plan:
    """Turn a `ChainSpec` into the sequence of `generate_chain` calls that realises it."""
    if not caps:
        raise ValueError("no models in the suite")
    if default_model not in caps:
        raise KeyError(f"default_model {default_model!r} not in the suite: {sorted(caps)}")

    # Unpack the spec into a model name per step
    routed: List[str] = []
    notes: List[str] = []
    for i, step in enumerate(spec.steps):
        name, note = route_step(step, caps, default_model)
        routed.append(name)
        if note:
            notes.append(note)
        warning = _check_capability(step, caps[name], i)
        if warning:
            if strict:
                raise ValueError(warning)
            warnings.warn(warning, RuntimeWarning, stacklevel=2)
            notes.append(warning)

    # Simulate the per step state the runner will hold, and cut a new call wherever the runner is forced to.
    state: Set[Addr] = set(held)
    runs: List[Run] = []
    open_run: Optional[_OpenRun] = None

    def close_open_run() -> None:
        """Pack up and finalize a Run. A `feed_back=False` model's outputs leave state here."""
        nonlocal open_run
        if open_run is None:
            return

        # If the model does not feed back, mark its outputs for eviction after the call.
        if not caps[open_run.model].feed_back:
            open_run.evict_after = tuple(a for i in open_run.steps for a in spec.steps[i].targets)
            state.difference_update(open_run.evict_after)

        # Add the finalized run to the list of runs and reset the open_run.
        runs.append(open_run.freeze())
        open_run = None

    for i, step in enumerate(spec.steps):
        model = routed[i]

        # If the model changes, or if we have to drop something, close the current run
        if open_run is not None and (open_run.model != model or step.drop is not None):
            close_open_run()

        # Apply the Drop if there is one
        evict = step.drop.resolve(state) if step.drop is not None else ()
        if i == 0 and evict:
            # Don't let people drop on the first step, as that makes no sense:
            # You would be dropping an input, so just don't pass it in the first place.
            raise ValueError(
                f"step 0 ({step}) drops {[str(a) for a in evict]}, which is conditioning the "
                f"caller supplied. Leave it out of `initial_inputs` instead — a drop only "
                f"makes sense once something in the chain has produced it."
            )
        if step.drop is not None and not evict:
            notes.append(
                f"step {i} ({step}) has a drop that removed nothing — state holds "
                f"{sorted(str(a) for a in state)}"
            )
        state.difference_update(evict)

        # Make sure conflicting inputs and targets aren't present
        _check_self_conditioning(step, i, state)

        # Init a run if there isn't one
        if open_run is None:
            open_run = _OpenRun(model=model, steps=[i], evict_before=tuple(evict))
        else:
            open_run.steps.append(i)

        state.update(step.targets)

    close_open_run()

    for j, run in enumerate(runs[:-1]):
        if run.evict_after:
            notes.append(
                f"run {j} uses {run.model!r} (feed_back=False) but is not the last call — its "
                f"outputs are dropped afterwards, so the {len(runs) - 1 - j} later call(s) "
                f"cannot see them. If a later step needs them, pin it to a feed_back model."
            )

    return Plan(runs=tuple(runs), notes=tuple(notes))


@dataclass
class _OpenRun:
    """The call being accumulated. Mutable so steps can be appended and `Run` stays frozen."""

    model: str
    steps: List[int]
    evict_before: Tuple[Addr, ...] = ()
    evict_after: Tuple[Addr, ...] = ()

    def freeze(self) -> Run:
        return Run(
            model=self.model,
            steps=tuple(self.steps),
            evict_before=self.evict_before,
            evict_after=self.evict_after,
        )


def _check_self_conditioning(step: Step, index: int, state: Set[Addr]) -> None:
    """Refuse a step that targets an address already held as conditioning."""
    held = {(a.base, a.view) for a in state}
    clash = sorted(str(a) for a in step.targets if (a.base, a.view) in held)
    if not clash:
        return
    raise ValueError(
        f"step {index} ({step}) targets {clash}, which is already in state as conditioning. "
        f"The model would be handed its own earlier answer as input and would generate "
        f"nothing (view-dependent) or decode into padding (text). Add "
        f"drop=Drop.of({', '.join(clash)}) to this step to regenerate it, or target a "
        f"different view/level."
    )
