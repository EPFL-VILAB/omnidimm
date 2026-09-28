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
"""What to generate: `Step`, `Drop`, `ChainSpec`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..core.address import Addr
from ..core.params import params_for

#: `Step.model` may name a suite model, or this.
AUTO = "auto"


@dataclass(frozen=True)
class Drop:
    """Conditions to remove before a generation step."""

    # Drop EXACTLY these addresses. Mutually exclusive with `keep`.
    addrs: Tuple[Addr, ...] = ()
    # Drop every held view of these modalities, by name. Unions with `addrs`; exclusive with `keep`.
    bases: Tuple[str, ...] = ()
    # Drop everything EXCEPT these addresses. `None` means "use `addrs`".
    keep: Optional[Tuple[Addr, ...]] = None

    @classmethod
    def of(cls, *addrs: Addr) -> "Drop":
        """Drop exactly these addresses, and no others."""
        return cls(addrs=tuple(addrs))

    @classmethod
    def all(cls, *addrs: Addr) -> "Drop":
        """Drop every held view of each modality, without naming the views."""
        for addr in addrs:
            if addr.view is not None:
                raise ValueError(
                    f"Drop.all({addr}) names a view; it drops every view by definition. "
                    f"Use Drop.all(Addr({addr.base!r})) for all of them, or "
                    f"Drop.of({addr}) for just that one."
                )
        return cls(bases=tuple(dict.fromkeys(a.base for a in addrs)))

    @classmethod
    def all_except(cls, *addrs: Addr) -> "Drop":
        """Drop everything EXCEPT these addresses. `None` means 'use `addrs`'."""
        for addr in addrs:
            if addr.view is None:
                raise ValueError(
                    f"Drop.all_except({addr}) names no view. For a view-dependent modality this "
                    f"would drop every view of {addr.base} instead of keeping it; name the view(s) "
                    f"to keep, e.g. Drop.all_except(Addr({addr.base!r}, 0))."
                )
        return cls(keep=tuple(addrs))

    def __post_init__(self) -> None:
        if (self.addrs or self.bases) and self.keep is not None:
            raise ValueError("Drop takes either `addrs`/`bases` or `keep`, not both")
        if not self.addrs and not self.bases and self.keep is None:
            raise ValueError("empty Drop — omit the field instead")

    def resolve(self, held: Iterable[Addr]) -> Tuple[Addr, ...]:
        """Which of the currently-held addresses this drop removes."""
        held = list(held)
        key = lambda addr: (addr.base, addr.view)  # noqa: E731 — one expression, used twice

        # Apply the keep
        if self.keep is not None:
            keep = {key(a) for a in self.keep}
            return tuple(a for a in held if key(a) not in keep)

        # OR apply the drop to the exact views
        wanted = {key(a) for a in self.addrs}

        # OR apply the drop to all views of the named bases
        return tuple(a for a in held if key(a) in wanted or a.base in self.bases)


@dataclass(frozen=True)
class Group:
    """One weighted condition group for multi-guided generation."""

    addrs: Tuple[Addr, ...]
    weight: float

    def label(self) -> str:
        return "+".join(a.base for a in self.addrs)


@dataclass(frozen=True)
class Guidance:
    """Per-group CFG weights: `l_uncond + Σ wᵢ (l_cond_i - l_uncond)`."""

    groups: Tuple[Group, ...]

    @classmethod
    def of(cls, *pairs: Any) -> "Guidance":
        """`Guidance.of((Addr('voxel_grid_3dvqvae'), 4.0), ((A, B), 1.5))`."""
        groups: List[Group] = []
        for pair in pairs:
            addrs, weight = pair
            if isinstance(addrs, Addr):
                addrs = (addrs,)
            groups.append(Group(addrs=tuple(addrs), weight=float(weight)))
        return cls(groups=tuple(groups))

    def weights(self) -> List[float]:
        return [group.weight for group in self.groups]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Make sure the guidance is valid."""
        if not self.groups:
            raise ValueError("empty Guidance — omit the field to use standard CFG")

        seen: Dict[str, float] = {}
        for group in self.groups:
            if not group.addrs:
                raise ValueError("a guidance group with no addresses weights nothing")
            for addr in group.addrs:
                addr.validate()
                if addr.base in seen:
                    raise ValueError(
                        f"{addr.base} is in two guidance groups (weights {seen[addr.base]} and "
                        f"{group.weight}); one modality cannot carry two weights"
                    )
                seen[addr.base] = group.weight
                if addr.view is not None:
                    raise ValueError(
                        f"guidance group {group.label()!r} names {addr}, but guidance applies to a "
                        f"whole modality: `empty_img_modality` empties every view together, so this "
                        f"would weight all views of {addr.base}, not view {addr.view}. Drop the view "
                        f"index — Addr({addr.base!r}) — or keep the views in separate steps."
                    )

    def __str__(self) -> str:
        return " ".join(f"{g.label()}@{g.weight:g}" for g in self.groups)


@dataclass(frozen=True)
class Step:
    """One decoding step: everything generated in a single `sampler.generate` call."""

    targets: Tuple[Addr, ...]
    # Sampler overrides layered on top of `params.STEP_PARAMS` for this step's targets.
    params: Optional[Mapping[str, Any]] = None
    # Which suite model runs this step. `None` / `AUTO` routes by capability (see `plan`).
    model: Optional[str] = None
    # Applied to state BEFORE this step runs.
    drop: Optional[Drop] = None
    # Per-group CFG weights. Routes this step through `sampler.generate_multi_guided`.
    guidance: Optional[Guidance] = None

    @classmethod
    def of(
        cls,
        *targets: Addr,
        params: Optional[Mapping[str, Any]] = None,
        model: Optional[str] = None,
        drop: Optional[Drop] = None,
        guidance: Optional[Guidance] = None,
    ) -> "Step":
        return cls(targets=tuple(targets), params=params, model=model, drop=drop, guidance=guidance)

    def target_bases(self) -> Tuple[str, ...]:
        """The distinct modalities this step targets, in first-appearance order."""
        order: List[str] = []
        for addr in self.targets:
            if addr.base not in order:
                order.append(addr.base)
        return tuple(order)

    def gen_params(
        self,
        table: Optional[Mapping[str, Mapping[str, Any]]] = None,
        fallback: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """This step's `gen_params` entry for `generate_chain`, as one list per target base."""
        # Make sure to clean up views, things here are per modality, not per view.
        bases = self.target_bases()
        per_base = [params_for(base, self.params, table, fallback) for base in bases]

        keys = sorted({k for p in per_base for k in p})
        ragged = {k: [b for b, p in zip(bases, per_base) if k not in p] for k in keys}
        ragged = {k: v for k, v in ragged.items() if v}
        if ragged:
            raise ValueError(f"step {self}: params key(s) set for some bases only: {ragged}")

        out = {k: [p[k] for p in per_base] for k in keys}

        if self.guidance is not None:
            if self.params and "cfg_scales" in self.params:
                raise ValueError(
                    f"step {self} sets both guidance= and params['cfg_scales']. One blended scale "
                    f"over all conditioning is exactly what guidance replaces; drop one."
                )
            out["cfg_scales"] = [self.guidance.weights()]
        return out

    def __str__(self) -> str:
        return "+".join(str(a) for a in self.targets)


@dataclass(frozen=True)
class ChainSpec:
    """An ordered list of steps. The unit a preset returns and `run()` consumes."""

    steps: Tuple[Step, ...] = field(default_factory=tuple)

    @classmethod
    def of(cls, *steps: Step) -> "ChainSpec":
        return cls(steps=tuple(steps))

    def __len__(self) -> int:
        return len(self.steps)

    def targets(self) -> Tuple[Addr, ...]:
        """Return target addresses in step order, including repeated targets."""
        return tuple(a for s in self.steps for a in s.targets)

    def validate(self, modality_info: Optional[Mapping[str, Any]] = None) -> None:
        """Make sure the chain is valid."""
        # Empty chains are no good
        if not self.steps:
            raise ValueError("empty ChainSpec")

        for i, step in enumerate(self.steps):
            # Each step needs at least one target
            if not step.targets:
                raise ValueError(f"step {i} has no targets")

            seen: set = set()
            levels: Dict[str, Optional[int]] = {}
            for addr in step.targets:
                addr.validate()

                # Make sure the modality name is correct
                if modality_info is not None:
                    addr.check_known(modality_info)

                # In one step an address can obly be generated once
                if addr in seen:
                    raise ValueError(f"step {i} targets {addr} twice")
                seen.add(addr)

                # You can only generate one text level per step
                if addr.base in levels and levels[addr.base] != addr.level:
                    raise ValueError(
                        f"step {i} targets {addr.base} at two levels "
                        f"({levels[addr.base]} and {addr.level}). One step is one sampler call "
                        f"per modality, so split them into separate steps."
                    )
                levels[addr.base] = addr.level

            if step.guidance is not None:
                step.guidance.validate()

                # If guidance is used, cfg_scales is not allowed
                if step.params and "cfg_scales" in step.params:
                    raise ValueError(
                        f"step {i} sets both guidance= and params['cfg_scales']. One blended scale "
                        f"over all conditioning is exactly what guidance replaces; drop one."
                    )

                # Multi-guided generation takes one target modality per step
                if len(step.target_bases()) != 1:
                    raise ValueError(
                        f"step {i} sets guidance= and targets {list(step.target_bases())}. "
                        f"Multi-guided generation takes one target modality per step — the sampler "
                        f"grows its own conditioning on a target change, which competes with the "
                        f"chain loop. Split the step."
                    )

                if modality_info is not None:
                    for group in step.guidance.groups:
                        for addr in group.addrs:
                            addr.check_known(modality_info)

            step.gen_params()


def spread(base: Addr, views: Sequence[int]) -> Tuple[Addr, ...]:
    """Make a tuple of addresses for the same modality across many views."""
    return tuple(base.at_view(v) for v in views)
