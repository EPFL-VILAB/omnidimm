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
"""Web compression for exported assets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

#: Pinned settings, from `asset_compression_config.json` (schema_version 1).
CONFIG: Dict[str, Dict[str, Any]] = {
    "spz": {
        "converter_repo": "https://github.com/nianticlabs/spz.git",
        "converter_ref": "v3.0.0",
        "converter_commit": "5bf2945de1a003cee07133b1e495fe9c6ffdc7e7",
        # v2, NOT the current default. GaussianSplats3D 0.4.7 cannot read v4.
        "format_version": 2,
        "sh1_bits": 5,
        "sh_rest_bits": 4,
        # The decoder's PLY is already viewer-oriented; converting again rotates the splat.
        "coordinate_conversion": "none",
        "suffix": ".spz",
    },
    "mesh_glb": {
        "backend": "open3d",
        "error": 0.0001,
        "min_faces": 2000,
        "fit_iterations": 7,
        "surface_error_samples": 20000,
        "surface_error_seed": 0,
        # gltfpack is off: it re-quantises normals in a way that shows on the peach material.
        "gltfpack": False,
        "suffix": ".decimated",
    },
    "webp": {
        "max_edge_px": 256,
        "lossy_quality": 90,
        "method": 6,
        "lossless_colour_ceiling": 1024,
        "suffix": ".webp",
    },
}


def to_spz(source: str, output: Optional[str] = None) -> Tuple[Optional[str], str]:
    """One `.ply` -> one `.spz`. `(path | None, reason)`."""
    settings = CONFIG["spz"]
    destination = output or str(Path(source).with_suffix(settings["suffix"]))
    try:
        import spz
    except ImportError:
        return None, (
            f"the `spz` bindings are unavailable. Install them from the pinned "
            f"{settings['converter_ref']} checkout ({settings['converter_commit'][:12]}); an "
            f"arbitrary build emits format v4, which GaussianSplats3D 0.4.7 cannot load."
        )
    try:
        cloud = spz.load_splat_from_ply(str(source), spz.UnpackOptions())
        options = spz.PackOptions()
        options.version = int(settings["format_version"])
        options.sh1_bits = int(settings["sh1_bits"])
        options.sh_rest_bits = int(settings["sh_rest_bits"])
        if spz.save_spz(cloud, options, destination) is False:
            return None, "the SPZ encoder reported failure"
    except Exception as exc:  # noqa: BLE001
        return None, f"SPZ conversion failed: {type(exc).__name__}: {exc}"
    return destination, ""


def to_webp(image: Any, destination: str) -> Tuple[Optional[str], str]:
    """One PIL image -> one `.webp`, resized to the pinned maximum edge."""
    settings = CONFIG["webp"]
    try:
        scaled = _fit(image, int(settings["max_edge_px"]))
        scaled.save(
            destination,
            format="WEBP",
            quality=int(settings["lossy_quality"]),
            method=int(settings["method"]),
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"WebP encoding failed: {type(exc).__name__}: {exc}"
    return destination, ""


def decimate_glb(source: str, output: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Error-bounded decimation of a `.glb`. `(path | None, reason)`."""
    settings = CONFIG["mesh_glb"]
    destination = output or str(
        Path(source).with_suffix("").with_suffix(settings["suffix"] + Path(source).suffix)
    )
    try:
        import numpy as np
        import trimesh
    except ImportError:
        return None, "trimesh + numpy are required to read or write a .glb"
    try:
        import open3d  # noqa: F401
    except ImportError:
        return None, (
            "open3d is unavailable. The error budget was fitted against its QEM implementation and "
            "it is the backend that preserves per-vertex colours, so another one would not "
            "reproduce the site's geometry."
        )

    try:
        scene = trimesh.load(str(source), process=False, force="scene")
    except Exception as exc:  # noqa: BLE001
        return None, f"could not read {Path(source).name}: {type(exc).__name__}: {exc}"

    geometries = {
        name: geometry for name, geometry in scene.geometry.items()
        if isinstance(geometry, trimesh.Trimesh)
    }
    if not geometries:
        return None, f"{Path(source).name} holds no triangle meshes to decimate"

    before = sum(len(g.faces) for g in geometries.values())
    after, worst = 0, 0.0
    for name, geometry in geometries.items():
        geometry.merge_vertices(merge_tex=True, merge_norm=True)
        simplified, faces, error = _fit_mesh(
            geometry, float(settings["error"]), int(settings["min_faces"]),
            int(settings["fit_iterations"]), int(settings["surface_error_samples"]),
            int(settings["surface_error_seed"]),
        )
        scene.geometry[name] = simplified
        after += faces
        worst = max(worst, error)

    if after >= before:
        # `_fit_mesh` returns the original when even a gentle reduction blows the budget.
        return None, (
            f"no reduction fits the {float(settings['error']):.4%} error budget "
            f"({before:,} faces in, {after:,} out)"
        )
    try:
        scene.export(destination)
    except Exception as exc:  # noqa: BLE001
        return None, f"decimated but could not write: {type(exc).__name__}: {exc}"

    grew = os.path.getsize(destination) - os.path.getsize(source)
    if grew >= 0:
        os.remove(destination)
        return None, (
            f"decimated {before:,} -> {after:,} faces but the file GREW by {grew:,} bytes — "
            f"unreferenced vertices or a dropped material, not a decimation problem"
        )
    return destination, ""


def _surface_error(original: Any, simplified: Any, samples: int, seed: int) -> float:
    """Two-sided sampled surface distance, normalised by the original bbox diagonal."""
    import numpy as np

    diagonal = float(np.linalg.norm(original.extents)) or 1.0
    a = _sample(original, samples, seed)
    b = _sample(simplified, samples, seed + 1)
    _, distance_a, _ = simplified.nearest.on_surface(a)
    _, distance_b, _ = original.nearest.on_surface(b)
    return float(max(np.percentile(distance_a, 99), np.percentile(distance_b, 99)) / diagonal)


def _sample(mesh: Any, count: int, seed: int) -> Any:
    """`mesh.sample(count)`, seeded, across trimesh versions."""
    try:
        return mesh.sample(count, seed=seed)
    except TypeError:
        import numpy as np

        np.random.seed(seed)
        return mesh.sample(count)


def _fit_mesh(mesh: Any, budget: float, min_faces: int, iterations: int,
              samples: int, seed: int) -> Tuple[Any, int, float]:
    """Binary-search the largest reduction whose error stays within `budget`."""
    full = len(mesh.faces)
    if full <= min_faces:
        return mesh, full, 0.0

    low, high = min_faces, full
    best = (mesh, full, 0.0)
    for _ in range(iterations):
        target = (low + high) // 2
        if target >= full or target < min_faces:
            break
        candidate = _decimate_open3d(mesh, target)
        if len(candidate.faces) == 0:
            low = target + 1
            continue
        error = _surface_error(mesh, candidate, samples, seed)
        if error <= budget:
            best = (candidate, len(candidate.faces), error)
            high = target                      # try harder
        else:
            low = target + 1                   # too lossy, keep more faces
        if high - low < max(1, full // 100):
            break
    return best


def _decimate_open3d(mesh: Any, target_faces: int) -> Any:
    """One QEM pass at a face target, colours and material carried across."""
    import numpy as np
    import open3d as o3d
    import trimesh

    source = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces),
    )
    if mesh.visual.kind == "vertex" and mesh.visual.vertex_colors is not None:
        source.vertex_colors = o3d.utility.Vector3dVector(
            np.asarray(mesh.visual.vertex_colors)[:, :3] / 255.0
        )
    reduced = source.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
    out = trimesh.Trimesh(vertices=np.asarray(reduced.vertices),
                         faces=np.asarray(reduced.triangles), process=False)
    if reduced.has_vertex_colors():
        out.visual.vertex_colors = (np.asarray(reduced.vertex_colors) * 255).astype(np.uint8)
    # Open3D leaves collapsed vertices behind; unreferenced verts bloat the exported GLB.
    out.remove_unreferenced_vertices()
    _preserve_visual(mesh, out)
    return out


def _preserve_visual(original: Any, out: Any) -> None:
    """Carry the source appearance onto the decimated mesh."""
    import trimesh

    visual = original.visual
    if getattr(visual, "kind", None) == "vertex":
        return
    material = getattr(visual, "material", None)
    if material is None:
        return
    out.visual = trimesh.visual.TextureVisuals(material=material)
    _ = out.vertex_normals


def _fit(image: Any, max_edge: int) -> Any:
    """Downscale so the longest edge is `max_edge`. Never upscales."""
    from PIL import Image

    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return image
    scale = max_edge / longest
    return image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
