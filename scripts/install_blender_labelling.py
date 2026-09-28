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
"""Install the pinned Blender used by the labelling renderer and verify its output passes."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Tuple

#: Default Blender version for the labelling renderer.
VERSION = "4.0.2"
REPO = Path(__file__).resolve().parents[1]
RENDER_SCRIPT = REPO / "omnidimm" / "data" / "labelling" / "blender" / "render_object.py"


def stem(version: str) -> str:
    return f"blender-{version}-linux-x64"


def mirrors(version: str) -> Tuple[str, ...]:
    """Public mirrors, in order. blender.org itself 403s through the node's proxy."""
    return (
        f"https://mirrors.ocf.berkeley.edu/blender/release/Blender{version[:3]}/{stem(version)}.tar.xz",
        f"https://mirror.clarkson.edu/blender/release/Blender{version[:3]}/{stem(version)}.tar.xz",
    )


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def install(install_dir: Path, version: str = VERSION) -> Path:
    STEM = stem(version)
    MIRRORS = mirrors(version)
    binary = install_dir / STEM / "blender"
    if binary.exists() and run([binary, "--version"], capture_output=True).returncode == 0:
        print(f"==> already installed: {binary}")
        return binary

    install_dir.mkdir(parents=True, exist_ok=True)
    tarball = install_dir / f"{STEM}.tar.xz"
    if not tarball.is_file():
        for url in MIRRORS:
            print(f"==> mirror {url}")
            if run(["curl", "-fsSL", "--max-time", "900", "-o", str(tarball), url]).returncode == 0:
                break
            tarball.unlink(missing_ok=True)
    if not tarball.is_file():
        raise SystemExit(f"could not obtain {STEM}.tar.xz from {len(MIRRORS)} mirror(s)")

    if run(["tar", "xJf", str(tarball), "-C", str(install_dir)]).returncode:
        raise SystemExit(f"extract failed for {tarball}")
    binary.chmod(0o755)
    version = run([binary, "--version"], capture_output=True, text=True)
    if version.returncode:
        raise SystemExit(f"{binary} cannot start: {version.stderr[-400:]}")
    print("==> " + version.stdout.splitlines()[0])

    return binary


def verify(binary: Path, mesh: str, out_dir: Path, views: int = 2) -> bool:
    """Render views with all AOV passes and verify their contents."""
    import shutil

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = run(
        [binary, "--background", "--python", RENDER_SCRIPT, "--",
         "--input", mesh, "--output", str(out_dir),
         "--resolution_x", "224", "--resolution_y", "224",
         "--cam_sample_mode", "uniform", "--vertical_angles", "1",
         "--horizontal_angles", str(views)],
        capture_output=True, text=True, timeout=1800,
    )
    print(done.stdout[-1500:])
    if done.returncode:
        print(f"! blender exited {done.returncode}\n{done.stderr[-800:]}")

    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2
    import numpy as np

    ok = True
    rgb = sorted(out_dir.rglob("rgb/**/*.png"))
    print(f"rgb      {len(rgb)} file(s)")
    if len(rgb) != views:
        print(f"! expected {views} rgb renders, got {len(rgb)}")
        ok = False

    for name in ("depth", "normals", "alpha"):
        found = sorted((out_dir / name).rglob("*.exr"))
        if len(found) != views:
            print(f"! {name}: expected {views} EXRs, got {len(found)}")
            ok = False
        for path in found:
            arr = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
            if arr is None:
                print(f"! {name}: {path.name} unreadable")
                ok = False
                continue
            arr = np.asarray(arr, dtype="float64")
            # Exclude the depth background value when checking object pixels.
            body = arr[np.isfinite(arr) & (np.abs(arr) < 65504)]
            if body.size == 0 or float(np.abs(body).max()) == 0.0:
                print(f"! {name}: {path.name} is empty/all-background — pass not written")
                ok = False
                continue
            print(f"  {name:8s} {path.relative_to(out_dir)} shape={arr.shape} "
                  f"min={body.min():.4f} max={body.max():.4f} nonzero={float((body != 0).mean()):.3f}")

    transforms = out_dir / "transforms_all.json"
    if transforms.is_file():
        import json
        data = json.loads(transforms.read_text(encoding="utf-8"))
        print(f"  cameras  {len(data['frames'])} frame(s), camera_angle_x="
              f"{data['camera_angle_x']:.5f} rad")
        if len(data["frames"]) != views:
            print(f"! transforms_all.json has {len(data['frames'])} frames, expected {views}")
            ok = False
    else:
        print("! transforms_all.json missing")
        ok = False
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-dir", default=os.environ.get("OMNIDIMM_BLENDER_INSTALL_DIR", "/tmp"))
    parser.add_argument("--verify-mesh", default=None)
    parser.add_argument("--out", default="/tmp/aov_real")
    parser.add_argument("--version", default=VERSION,
                        help="4.0.x for the labelling passes, 5.x for the .blend scenes")
    args = parser.parse_args()

    binary = install(Path(args.install_dir), args.version)
    print(f"\nexport OMNIDIMM_BLENDER_RENDER_BIN={binary}")
    if not args.verify_mesh:
        return 0
    ok = verify(binary, args.verify_mesh, Path(args.out))
    print(f"\nVERDICT {'PASS — depth/normals/alpha all real' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
