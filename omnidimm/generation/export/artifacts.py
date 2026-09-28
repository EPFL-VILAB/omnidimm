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
"""What an export produced: one `Artifact` per file, and the `Export` that collects them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ...core.address import Addr


@dataclass
class Artifact:
    """An exported file and its availability status."""

    kind: str
    addr: Addr
    path: Optional[str] = None
    degraded: bool = False
    reason: str = ""
    #: This kind does not apply to this modality at all — `png` for a caption, `glb` for a palette.
    inapplicable: bool = False

    def __str__(self) -> str:
        if self.inapplicable:
            return f"{self.kind:14s} {str(self.addr):28s} n/a       {self.reason}"
        if self.path is None:
            return f"{self.kind:14s} {str(self.addr):28s} MISSING   {self.reason}"
        mark = "DEGRADED" if self.degraded else "ok      "
        return f"{self.kind:14s} {str(self.addr):28s} {mark}  {self.path}" + (
            f"   ({self.reason})" if self.reason else ""
        )


@dataclass
class Export:
    out_dir: str
    artifacts: List[Artifact] = field(default_factory=list)

    @property
    def problems(self) -> List[Artifact]:
        return [a for a in self.artifacts
                if not a.inapplicable and (a.degraded or a.path is None)]

    def paths(self, kind: str) -> List[str]:
        return [a.path for a in self.artifacts if a.kind == kind and a.path]

    def describe(self) -> str:
        lines = [f"export -> {self.out_dir}  ({len(self.artifacts)} artifact(s))"]
        lines += [f"  {a}" for a in self.artifacts]
        if self.problems:
            lines.append(
                f"  !! {len(self.problems)} artifact(s) missing or degraded — these are not full-"
                f"quality outputs. Reasons above."
            )
        return "\n".join(lines)
