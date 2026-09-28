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
"""Blender rendering: one subprocess runner, driven by the per-modality profile."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import discover

#: How long one Blender invocation may take.
TIMEOUT_S = 90.0

#: The budget when stills are asked for.
STILL_TIMEOUT_S = 900.0


def run_script(
    modality: str,
    scene: str,
    script: str,
    write_input: Callable[[Path], None],
    temp_folder: str,
    label: Optional[str] = None,
    timeout_s: Optional[float] = None,
    stills: bool = False,
    cameras_json: Optional[str] = None,
    extra_views: Optional[str] = None,
    extra_flags: tuple = (),
) -> tuple:
    """Run a modality renderer and return (glb_path, reason)."""
    label = label or modality
    status = discover.status(configure=True)
    if not status.ready:
        return None, "; ".join(status.missing())

    scene_path = Path(status.scenes_dir) / scene
    script_path = Path(status.scripts_dir) / script
    for path, what in ((scene_path, "scene"), (script_path, "render script")):
        if not path.is_file():
            return None, f"{what} not found: {path}"

    work = Path(temp_folder) / "render_blender" / modality
    input_dir, output_dir, threejs = work / "input", work / "output", work / "threejs"
    (input_dir / "recon").mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    threejs.mkdir(parents=True, exist_ok=True)
    try:
        write_input(input_dir / "recon")
    except Exception as exc:  # noqa: BLE001
        return None, f"could not write the Blender input: {type(exc).__name__}: {exc}"

    command = [
        status.binary, str(scene_path), "--background",
        "--python", str(script_path),
        "--", str(input_dir), str(output_dir), str(threejs), modality,
    ]
    # Keep the flags in the order expected by the render script.
    if stills and cameras_json and extra_views:
        command += ["--cameras-json", str(cameras_json), "--extra-views", str(extra_views)]
    command += [str(flag) for flag in extra_flags]

    env = os.environ.copy()
    # The scripts render a preview PNG unless told not to.
    env["OMNIDIMM_SKIP_BLENDER_RENDER"] = "0" if stills else env.get("OMNIDIMM_SKIP_BLENDER_RENDER", "1")

    if timeout_s is None:
        # A Cycles still costs tens of seconds per view; a GLB export costs about one.
        timeout_s = STILL_TIMEOUT_S if stills else TIMEOUT_S

    started = time.time()
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, timeout=timeout_s, env=env,
        )
    except subprocess.TimeoutExpired:
        return None, f"blender timed out after {timeout_s:.0f}s"
    except Exception as exc:  # noqa: BLE001
        return None, f"could not invoke blender: {type(exc).__name__}: {exc}"
    elapsed = time.time() - started

    if completed.returncode != 0:
        tail = completed.stderr.decode(errors="replace")[-400:]
        return None, f"blender exited {completed.returncode} after {elapsed:.1f}s: {tail}"

    from loguru import logger

    produced = _find_glb(threejs / modality, modality, label)
    if produced is None:
        return None, f"blender succeeded but wrote no .glb under {threejs / modality}"
    logger.info(f"render[{modality}]: {produced.name} in {elapsed:.1f}s ({produced.stat().st_size:,} B)")
    return str(produced), ""


def still_paths(temp_folder: str, modality: str) -> list:
    """The PNGs a `stills=True` run wrote, canonical first then aligned views in view order."""
    folder = Path(temp_folder) / "render_blender" / modality / "output"
    if not folder.is_dir():
        return []
    found = sorted(folder.rglob("*.png"))
    aligned = [p for p in found if "_aligned_view_" in p.name]
    canonical = [p for p in found if "_aligned_view_" not in p.name]
    return canonical + aligned


def _find_glb(folder: Path, modality: str, label: str) -> Optional[Path]:
    """The `.glb` the script wrote."""
    expected = [folder / f"{label}_centered.glb"] if modality == "triplane" else [folder / f"{label}.glb"]
    for candidate in expected:
        if candidate.is_file():
            return candidate
    others = sorted(folder.glob("*.glb"))
    return others[-1] if others else None


# --------------------------------------------------------------------------- input writers

def write_mesh(mesh: Any, clean: bool = True) -> Callable[[Path], None]:
    """Writer for a mesh-based modality: one `.obj` for the Blender importer."""
    def _write(recon_dir: Path) -> None:
        import trimesh

        chosen = _first_nonempty(mesh)
        if not isinstance(chosen, (trimesh.Trimesh, trimesh.Scene)):
            raise TypeError(f"expected a Trimesh or Scene, got {type(chosen).__name__}")
        if clean and isinstance(chosen, trimesh.Trimesh):
            chosen = _clean_components(chosen)
        chosen.export(str(recon_dir / "mesh.obj"))

    return _write


def write_points(points: Any) -> Callable[[Path], None]:
    """Writer for `voxel_grid_3dvqvae`: the `points_*.pts.json` `render_voxels.py` reads."""
    def _write(recon_dir: Path) -> None:
        import json

        import numpy as np

        # Keep only the XYZ columns.
        array = np.asarray(points, dtype=np.float64).reshape(-1, np.shape(points)[-1])[:, :3]
        (recon_dir / "points_recon.pts.json").write_text(
            json.dumps(array.tolist()), encoding="utf-8",
        )

    return _write


def write_point_ply(points: Any, stem: str = "points_recon") -> Callable[[Path], None]:
    """Writer for the `.ply` clouds `render_nerf_outputs.py` and `render_partfield.py` read."""
    def _write(recon_dir: Path) -> None:
        import numpy as np

        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] < 3:
            raise ValueError(f"expected an (N, 3|6|7) point array, got {array.shape}")

        xyz = array[:, :3]
        colours = (array[:, 3:6] if array.shape[1] >= 6
                   else np.full_like(xyz, 255.0)).clip(0, 255).astype(np.uint8)
        scale = array[:, 6] if array.shape[1] >= 7 else None

        rows = ["ply", "format ascii 1.0", f"element vertex {len(xyz)}",
                "property float x", "property float y", "property float z",
                "property uchar red", "property uchar green", "property uchar blue"]
        if scale is not None:
            rows.append("property float scale")
        rows.append("end_header")

        body = np.column_stack([xyz, colours] + ([scale] if scale is not None else []))
        fmt = "%.6f %.6f %.6f %d %d %d" + (" %.6f" if scale is not None else "")
        with (recon_dir / f"{stem}.ply").open("w", encoding="utf-8") as handle:
            handle.write("\n".join(rows) + "\n")
            np.savetxt(handle, body, fmt=fmt)

    return _write


def write_image(image: Any) -> Callable[[Path], None]:
    """Writer for triplane: the PCA composite PNG the render script splits into three textures."""
    def _write(recon_dir: Path) -> None:
        import numpy as np
        from PIL import Image

        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        if array.ndim == 3 and array.shape[2] == 4:
            array = array[..., :3]
        Image.fromarray(array).save(recon_dir / "triplane.png")

    return _write


def _first_nonempty(mesh: Any) -> Any:
    if not isinstance(mesh, (list, tuple)):
        return mesh
    for candidate in mesh:
        vertices = getattr(candidate, "vertices", None)
        if vertices is not None and len(vertices) > 0:
            return candidate
    return mesh[0]


def remove_small_components(
    mesh: Any,
    min_size_fraction: float = 0.01,
    keep_largest: bool = False,
) -> Any:
    """Drop tiny disconnected components. Ported from `slmm.generation.parts`."""
    import numpy as np

    components = mesh.split(only_watertight=False)
    if len(components) == 0:
        return mesh.copy()
    sizes = np.array([float(np.linalg.norm(c.bounding_box.extents)) for c in components])
    if keep_largest:
        keep = np.zeros(len(components), dtype=bool)
        keep[int(np.argmax(sizes))] = True
    else:
        keep = sizes >= float(min_size_fraction) * float(sizes.max())
    kept = [component for component, wanted in zip(components, keep) if wanted]
    if not kept:
        return mesh.copy()
    import trimesh

    return kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)


def _clean_components(mesh: Any) -> Any:
    before = (len(mesh.vertices), len(mesh.faces))
    try:
        cleaned = remove_small_components(
            mesh,
            min_size_fraction=float(os.environ.get("OMNIDIMM_MESH_CLEAN_MIN_FRACTION", "0.1")),
            keep_largest=os.environ.get("OMNIDIMM_MESH_CLEAN_KEEP_LARGEST", "").lower() in {"1", "true", "yes", "on"},
        )
    except Exception as exc:  # noqa: BLE001 — cleaning is an improvement, not a precondition
        from loguru import logger
        logger.warning(f"component cleanup skipped: {type(exc).__name__}: {exc}")
        return mesh
    from loguru import logger
    logger.info(
        f"component-cleaned: V {before[0]}->{len(cleaned.vertices)}, F {before[1]}->{len(cleaned.faces)}"
    )
    return cleaned
