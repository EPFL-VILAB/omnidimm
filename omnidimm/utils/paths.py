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
"""Locate the repository root and choose unused output paths."""

from __future__ import annotations

import os
from pathlib import Path

#: What identifies the checkout root.
MARKERS = (".git", "pyproject.toml")


def repo_root(start: str | os.PathLike | None = None) -> Path:
    """The checkout root, found by walking up for `MARKERS`."""
    override = os.environ.get("OMNIDIMM_REPO_ROOT")
    if override:
        return Path(override).resolve()
    here = Path(start or __file__).resolve()
    for candidate in (here, *here.parents):
        if any((candidate / marker).exists() for marker in MARKERS):
            return candidate
    raise FileNotFoundError(
        f"no {' or '.join(MARKERS)} above {here} — this looks like an installed package with no "
        f"checkout. Set OMNIDIMM_REPO_ROOT if the repo assets (Blender scenes, render scripts) are "
        f"somewhere reachable."
    )


def maybe_repo_root(start: str | os.PathLike | None = None) -> Path | None:
    """Return the repository root, or None if it cannot be found."""
    try:
        return repo_root(start)
    except FileNotFoundError:
        return None


def unique_path(folder: str | os.PathLike, stem: str, suffix: str) -> str:
    """`<folder>/<stem><suffix>`, with `_1`, `_2`… appended until nothing is overwritten."""
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{suffix}"
    index = 0
    while candidate.exists():
        index += 1
        candidate = directory / f"{stem}_{index}{suffix}"
    return str(candidate)
