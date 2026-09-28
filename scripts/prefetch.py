#!/usr/bin/env python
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
"""Prefetch model assets and optional dependencies into the cache."""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

#: group -> (what it is, roughly how big, whether `--all` is needed for it)
GROUPS: Dict[str, Tuple[str, str, bool]] = {
    "checkpoints": ("a2a + SR + text tokenizer, from EPFL-VILAB/OmniDiMM-model", "15.2 GB", False),
    "tokenizers": ("every modality codec, from the tokenizer suite", "31.9 GB", False),
    "shard": ("one test shard, for the notebooks' sample object", "~2 GB", False),
    "mesh": ("the demo object's raw .glb from Objaverse", "~10 MB", False),
    "blender": ("Blender 4.0.2 (labelling passes) + 5.1.1 (.blend scenes)", "~700 MB", True),
    "captions": ("Cap3D captions, and MARVEL-40M annotations", "3.7 GB", True),
    # Pose assets are only needed by the optional pose workflow.
    "pose": ("pipeline A's un-roll, un-normalise and pose predictors", "~2.1 GB", True),
}

DEFAULT = tuple(name for name, (_, _, extra) in GROUPS.items() if not extra)

#: Modalities included in the notebook smoke shard.
SHARD_MODALITIES = (
    "image_cosmos", "depth_cosmos", "normals_v2@224", "mask",
    "mesh_cube3d", "marvel_text", "DINOv2-B14-224",
)


def human(seconds: float) -> str:
    return f"{seconds:.0f}s" if seconds < 90 else f"{seconds / 60:.1f}m"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--what", default=",".join(DEFAULT),
                        help=f"comma-separated: {', '.join(GROUPS)}")
    parser.add_argument("--all", action="store_true", help="every group, including the costly ones")
    parser.add_argument("--cache", default=None, help="default: $OMNIDIMM_CACHE")
    parser.add_argument("--uid", default="851fe44ec0944ab3932d5b33af247dd2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from omnidimm import assets

    cache = Path(args.cache) if args.cache else assets.cache_dir()
    wanted = list(GROUPS) if args.all else [w.strip() for w in args.what.split(",") if w.strip()]
    unknown = [w for w in wanted if w not in GROUPS]
    if unknown:
        return int(bool(sys.stderr.write(f"unknown group(s) {unknown}; known: {', '.join(GROUPS)}\n")))

    print(f"cache: {cache}")
    for name in wanted:
        description, size, _ = GROUPS[name]
        print(f"  {name:12s} {size:>8s}  {description}")
    if args.dry_run:
        print("\n--dry-run: nothing downloaded")
        return 0

    # Warn once when suite assets lack an HF token.
    from omnidimm.tokenizers import loader

    if loader.token() is None:
        print("\n! no HF token found (OMNIDIMM_HF_TOKEN / HF_TOKEN). If the tokenizer suite requires\n"
              "! authentication, that group will 401 — see README_TOKENIZATION.md")

    def do_checkpoints() -> str:
        return ", ".join(sorted(assets.checkpoints(cache)))

    def do_tokenizers() -> str:
        return str(assets.tokenizers(cache))

    def do_shard() -> str:
        return str(assets.shards(SHARD_MODALITIES, cache=cache))

    def do_mesh() -> str:
        return str(assets.mesh(args.uid, cache))

    def do_blender() -> str:
        import subprocess

        installer = REPO / "scripts" / "install_blender_labelling.py"
        got = []
        for version in ("4.0.2", "5.1.1"):
            done = subprocess.run([sys.executable, str(installer), "--version", version],
                                  capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f"Blender {version}: {done.stdout[-300:]}")
            got.append(version)
        return f"installed {', '.join(got)}"

    def do_captions() -> str:
        return f"{assets.captions(cache)}, {assets.marvel_captions(cache)}"

    def do_pose() -> str:
        return ", ".join(sorted(assets.pose_checkpoints(cache)))

    actions: Dict[str, Callable[[], str]] = {
        "checkpoints": do_checkpoints, "tokenizers": do_tokenizers, "shard": do_shard,
        "mesh": do_mesh, "blender": do_blender, "captions": do_captions, "pose": do_pose,
    }

    failed: List[str] = []
    for name in wanted:
        print(f"\n===== {name}", flush=True)
        started = time.time()
        try:
            print(f"  OK  {actions[name]()}  ({human(time.time() - started)})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(traceback.format_exc(limit=3), flush=True)
            print(f"  FAILED after {human(time.time() - started)}: {type(exc).__name__}: {exc}")
            failed.append(name)

    print("\n" + "=" * 60)
    print(f"{len(wanted) - len(failed)}/{len(wanted)} groups ready in {cache}")
    if failed:
        print(f"failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
