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
"""Find Blender binaries, rendering scripts, and scene files."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ..utils.paths import maybe_repo_root

#: The gate `render_blender` requires.
GATE = "OMNIDIMM_USE_BLENDER_CLEANUP"

#: Pinned version.
REQUIRED_VERSIONS = {
    "generation / .blend scenes": ">=5.0 (authored in 5.0; 4.x cannot open them)",
    "data labelling / rendering": "4.0.2 exactly (not 4.2+); install with "
                                 "scripts/install_blender_labelling.py",
    "HF Space": "unavailable — `bpy` has no cp312 wheels; ship a portable tarball instead",
}

#: Searched when `OMNIDIMM_BLENDER_INSTALL_DIR` is unset; the installer's own default comes first.
INSTALL_ROOTS = ("/tmp", "/opt")


@dataclass(frozen=True)
class Status:
    """Whether Blender will actually run, and if not, precisely what is missing."""

    binary: Optional[str] = None
    scenes_dir: Optional[str] = None
    scripts_dir: Optional[str] = None
    gate_set: bool = False

    @property
    def ready(self) -> bool:
        return all((self.binary, self.scenes_dir, self.scripts_dir, self.gate_set))

    def missing(self) -> List[str]:
        out = []
        if not self.gate_set:
            out.append(f"{GATE} is unset (set it, or ask export() for a Blender-backed kind)")
        if self.binary is None:
            out.append("OMNIDIMM_BLENDER_BIN is unset, there is no `blender` on PATH, and no "
                       "blender-*-linux-x64/blender under $OMNIDIMM_BLENDER_INSTALL_DIR, /tmp or /opt")
        if self.scenes_dir is None:
            out.append("no .blend scenes (looked in viz/blender/, OMNIDIMM_BLENDER_SCENES_DIR, the HF suite)")
        if self.scripts_dir is None:
            out.append("no render scripts (looked for post_processing/3D/)")
        return out

    def explain(self) -> str:
        if self.ready:
            return (
                f"blender ready: {self.binary}\n"
                f"  scenes:  {self.scenes_dir}\n"
                f"  scripts: {self.scripts_dir}"
            )
        return "blender NOT available — geometry-node exports would fall back:\n" + "\n".join(
            f"  - {reason}" for reason in self.missing()
        )


def find_binary() -> Optional[str]:
    """`OMNIDIMM_BLENDER_BIN` -> `blender` on PATH -> an unpacked tarball in a conventional place."""
    explicit = os.environ.get("OMNIDIMM_BLENDER_BIN")
    if explicit and Path(explicit).exists():
        return explicit
    on_path = shutil.which("blender")
    if on_path:
        return on_path

    configured = os.environ.get("OMNIDIMM_BLENDER_INSTALL_DIR")
    roots = [configured] if configured else INSTALL_ROOTS
    candidates = []
    for root in roots:
        if not root or not Path(root).is_dir():
            continue
        for entry in Path(root).glob("blender-*-linux-x64/blender"):
            version = entry.parent.name.split("-")[1]
            try:
                parsed = tuple(int(part) for part in version.split("."))
            except ValueError:
                continue
            candidates.append((parsed, str(entry)))
    for _, path in sorted(candidates, reverse=True):
        if _runs(path):
            return path
    return None


def _runs(binary: str) -> bool:
    try:
        import subprocess

        return subprocess.run(
            [binary, "--version"], capture_output=True, timeout=60, check=False
        ).returncode == 0
    except Exception:  # noqa: BLE001
        return False


def find_render_binary() -> Optional[str]:
    """Find the Blender binary used for data labelling."""
    explicit = os.environ.get("OMNIDIMM_BLENDER_RENDER_BIN")
    if explicit and Path(explicit).exists():
        return explicit

    configured = os.environ.get("OMNIDIMM_BLENDER_INSTALL_DIR")
    roots = [configured] if configured else INSTALL_ROOTS
    candidates = []
    for root in roots:
        if not root or not Path(root).is_dir():
            continue
        for entry in Path(root).glob("blender-4.0.*-linux-x64/blender"):
            candidates.append(str(entry))
    # Highest 4.0.x, so a node with both 4.0.2 and a hypothetical 4.0.3 takes the newer patch.
    for path in sorted(candidates, reverse=True):
        if _runs(path):
            return path
    return None


def find_scenes_dir() -> Optional[str]:
    """Locate the Blender scene files."""
    explicit = os.environ.get("OMNIDIMM_BLENDER_SCENES_DIR")
    if explicit and Path(explicit).is_dir():
        return explicit
    root = maybe_repo_root()
    in_repo = root / "viz" / "blender" if root else None
    if in_repo is not None and in_repo.is_dir():
        return str(in_repo)
    tokenizers = os.environ.get("OMNIDIMM_TOKENIZERS_DIR")
    if tokenizers:
        snapshot = Path(tokenizers) / "blender_scenes"
        if snapshot.is_dir():
            return str(snapshot)
    return None


def find_scripts_dir() -> Optional[str]:
    """Locate Blender rendering scripts, preferring the configured directory."""
    explicit = os.environ.get("OMNIDIMM_BLENDER_SCRIPTS_DIR")
    if explicit and Path(explicit).is_dir():
        return explicit
    shipped = Path(__file__).resolve().parent / "scripts"
    if shipped.is_dir() and any(shipped.glob("render_*.py")):
        return str(shipped)
    root = maybe_repo_root()
    if root is None:
        return None
    candidate = root / "post_processing" / "3D"
    return str(candidate) if candidate.is_dir() else None


def status(configure: bool = False) -> Status:
    """Inspect the environment. `configure=True` fills in what is derivable first."""
    if configure:
        os.environ.setdefault(GATE, "1")
        if not os.environ.get("OMNIDIMM_BLENDER_SCENES_DIR"):
            found = find_scenes_dir()
            if found:
                os.environ["OMNIDIMM_BLENDER_SCENES_DIR"] = found
    return Status(
        binary=find_binary(),
        scenes_dir=find_scenes_dir(),
        scripts_dir=find_scripts_dir(),
        gate_set=os.environ.get(GATE, "").strip().lower() in {"1", "true", "yes", "on"},
    )
