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
"""`Addr` — the one way to name something the model can read or write."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Dict, Iterable, Mapping, Optional, Tuple

# View regex to split out the view e.g. `image_cosmos_448_view_3` -> ('image_cosmos_448', 3).
_VIEW_RE = re.compile(r"^(?P<base>.+)_view_(?P<view>\d+)$")


# Naming for multi-resolution modalities.
RESOLUTION_LEVELS: Dict[str, Dict[int, str]] = {
    "image_cosmos": {224: "image_cosmos", 448: "image_cosmos_448"},
}

# Inverted `RESOLUTION_LEVELS`: modality name -> (family, level).
_RESOLUTION_INVERSE: Dict[str, Tuple[str, int]] = {
    name: (family, level)
    for family, rungs in RESOLUTION_LEVELS.items()
    for level, name in rungs.items()
}

# Text detail levels: base -> the levels it accepts.
TEXT_LEVELS: Dict[str, Tuple[int, ...]] = {
    "marvel_text": tuple(range(0, 6)),
    "metadata_text": tuple(range(0, 8)),
    "palette": tuple(range(1, 8)),
    "bbox": (0,),
}

# What each `metadata_text` level actually represents
METADATA_FIELDS: Tuple[str, ...] = (
    "human_name",
    "human_tags",
    "human_description",
    "name_and_components",
    "shape_and_geometry",
    "texture_and_materials",
    "colors",
    "contextual_environment",
)

# Default levels to use when none are specified
TEXT_LEVEL_DEFAULTS: Dict[str, int] = {
    "bbox": 0,
    "marvel_text": 0,
    "metadata_text": 3,
    "palette": 4,
}


@dataclass(frozen=True, order=True)
class Addr:
    """One (modality, camera, detail level) address. Used to explicitly specify data within a modality
    for generation and elsewhere.
    """

    base: str
    view: Optional[int] = None
    level: Optional[int] = None

    @classmethod
    def of(cls, family: str, view: Optional[int] = None, level: Optional[int] = None) -> "Addr":
        """Constructor to use for Addr. some examples of valid calls: - `Addr.of('image_cosmos', 0,
        level=448)` - `Addr.of('marvel_text', level=3)`
        """
        if level is None:
            return cls(base=family, view=view)

        if family in RESOLUTION_LEVELS:
            rungs = RESOLUTION_LEVELS[family]
            if level not in rungs:
                raise ValueError(f"{family} has no level {level}; available: {sorted(rungs)}")
            return cls(base=rungs[level], view=view)

        if family in TEXT_LEVELS:
            addr = cls(base=family, view=view, level=int(level))
            addr.validate()
            return addr

        raise ValueError(
            f"{family!r} has no level ladder — pass level=None. "
            f"Ladders: {sorted(RESOLUTION_LEVELS)} (resolution), {sorted(TEXT_LEVELS)} (text)"
        )

    @classmethod
    def parse(cls, token: str, level: Optional[int] = None) -> "Addr":
        """Parse a string token version of an address, e.g. `'image_cosmos_448_view_3'`, `'trellis'`.
        """
        match = _VIEW_RE.match(token)
        if match is None:
            return cls(base=token, level=level)
        return cls(base=match["base"], view=int(match["view"]), level=level)

    def token(self) -> str:
        """The key `ChainGenerator.generate_chain` uses, in `initial_inputs` and in each chain step.
        """
        return self.base if self.view is None else f"{self.base}_view_{self.view}"

    def __str__(self) -> str:
        return f"{self.token()}@L{self.level}" if self.level is not None else self.token()

    def family(self) -> str:
        """The family this address belongs to. Only different from `base` for multires modalities."""
        return _RESOLUTION_INVERSE.get(self.base, (self.base, None))[0]

    def level_of(self) -> Optional[int]:
        """The effective level of the address. None if there are no levels for the modality."""
        if self.base in _RESOLUTION_INVERSE:
            return _RESOLUTION_INVERSE[self.base][1]

        if self.level is not None:
            return self.level

        return TEXT_LEVEL_DEFAULTS.get(self.base)

    def at_level(self, level: int) -> "Addr":
        """Change the level of this address."""
        return Addr.of(self.family(), view=self.view, level=level)

    def at_view(self, view: Optional[int]) -> "Addr":
        """Change the view of this address."""
        return replace(self, view=view)

    def levels(self) -> Tuple[int, ...]:
        """Possible levels for this address."""
        family = self.family()
        if family in RESOLUTION_LEVELS:
            return tuple(sorted(RESOLUTION_LEVELS[family]))

        return TEXT_LEVELS.get(family, ())

    def level_label(self) -> str:
        """What the requested level means, in words."""
        family, level = self.family(), self.level_of()
        if level is None:
            return ""

        if family in RESOLUTION_LEVELS:
            return f"{level}px"

        if family == "metadata_text":
            field = METADATA_FIELDS[level] if level < len(METADATA_FIELDS) else "?"
            return f"level {level} = {field} (categorical: a different field, not more detail)"

        if family == "marvel_text":
            ends = {0: " (shortest: a caption)", 5: " (longest: a full description)"}
            top = max(TEXT_LEVELS["marvel_text"])
            return f"detail level {level} of 0-{top}{ends.get(level, '')}"

        if family == "palette":
            return f"{level} colours"

        if family == "bbox":
            # Bbox has no levels
            return ""

        return f"level {level}"

    def validate(self) -> None:
        """Check that is a valid address."""
        if self.level is None:
            return

        if self.base in _RESOLUTION_INVERSE:
            raise ValueError(
                f"{self.base} carries its level in the name; `level=` must be None here. "
                f"Use Addr.of('{self.family()}', level={self.level}) instead."
            )

        allowed = TEXT_LEVELS.get(self.base)
        if allowed is None:
            raise ValueError(f"{self.base} has no level ladder, got level={self.level}")

        if self.level not in allowed:
            raise ValueError(
                f"{self.base} level must be one of {allowed}, got {self.level}"
                + (
                    f" (levels select a FIELD here: {METADATA_FIELDS})"
                    if self.base == "metadata_text"
                    else ""
                )
            )

    def check_known(self, modality_info: Mapping[str, object]) -> None:
        """Raise if `base` is not a modality this checkpoint was built with."""
        if self.base not in modality_info:
            raise ValueError(
                f"unknown modality {self.base!r}. Closest known: "
                f"{sorted(m for m in modality_info if m.startswith(self.base[:6]))}"
            )


def tokens(addrs: Iterable[Addr]) -> list[str]:
    """Convert a list of `Addr` to the list of string tokens"""
    return [a.token() for a in addrs]
