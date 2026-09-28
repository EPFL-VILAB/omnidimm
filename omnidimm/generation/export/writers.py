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
"""Putting bytes on disk: one function per thing that becomes a file."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ...blender import discover as blender
from ...core.address import Addr
from ...blender import run as render
from . import compress
from ..decode.base import Decoded
from .artifacts import Artifact
from .profiles import PROFILES, SOURCES, RenderProfile


def _decimate(rendered: Artifact) -> Artifact:
    """The open3d-decimated twin of a rendered GLB, or a labelled failure."""
    if rendered.path is None:
        return Artifact(
            "decimated_glb", rendered.addr, None, True,
            f"no glb to decimate ({rendered.reason})",
        )
    written, reason = compress.decimate_glb(rendered.path)
    return Artifact("decimated_glb", rendered.addr, written, bool(reason), reason)


def write_cameras_json(cameras: Any, out_dir: str, camera_angle_x: Optional[float] = None) -> Any:
    """The generated cameras as a nerfstudio `cameras.json`, or None if there are none."""
    from math import radians

    from ..camera import as_matrix

    poses = dict(getattr(cameras, "poses", None) or {})
    if not poses:
        return None
    angle = float(camera_angle_x) if camera_angle_x is not None else radians(60.0)
    frames = []
    for view in sorted(poses):
        matrix = as_matrix(poses[view])
        frames.append({
            "file_path": f"view_{view:02d}",
            "transform_matrix": [[float(v) for v in row] for row in matrix],
            "camera_angle_x": angle,
        })
    path = os.path.join(out_dir, "cameras.json")
    Path(path).write_text(
        json.dumps({"convention": "nerfstudio", "frames": frames}, indent=2), encoding="utf-8",
    )
    return path


def _render_glb(decoded: Decoded, out_dir: str, stem: str, status: blender.Status,
                companion: Any = None, cameras_json: Any = None,
                stills: bool = False) -> list:
    """The geometry-node `.glb` for one 3D modality, plus its stills. `[Artifact, ...]`."""
    modality = decoded.modality
    addr = Addr(modality)
    profile = PROFILES[modality]
    wanted = ["glb"] + (["still"] if stills else [])
    if not status.ready:
        reason = "blender unavailable; " + "; ".join(status.missing())
        return [Artifact(kind, addr, None, True, reason) for kind in wanted]

    payload, writer, why = _blender_input(decoded, profile, companion)
    if payload is None:
        return [Artifact(kind, addr, None, True, why) for kind in wanted]

    views = None
    if stills and cameras_json and profile.supports_views:
        frames = json.loads(Path(cameras_json).read_text(encoding="utf-8")).get("frames") or []
        views = ",".join(str(i) for i in range(len(frames))) or None

    produced, reason = render.run_script(
        modality=modality,
        scene=profile.scene,
        script=profile.script,
        write_input=writer,
        temp_folder=out_dir,
        label=modality,
        stills=stills,
        cameras_json=cameras_json if views else None,
        extra_views=views,
        extra_flags=profile.still_flags if stills else (),
    )
    out: list = []
    if produced is None:
        out.append(Artifact("glb", addr, None, True, reason))
    else:
        destination = os.path.join(out_dir, f"{stem}_{modality}.glb")
        out.append(Artifact("glb", addr, _copy(produced, destination)))

    if stills:
        pngs = render.still_paths(out_dir, modality)
        if not pngs:
            out.append(Artifact(
                "still", addr, None, True,
                reason or f"blender wrote no PNG under render_blender/{modality}/output",
            ))
        for png in pngs:
            name = f"{stem}_{modality}_{Path(png).stem}.png"
            out.append(Artifact("still", addr, _copy(str(png), os.path.join(out_dir, name))))
    return out


def _blender_input(decoded: Decoded, profile: RenderProfile, companion: Any = None):
    """`(payload, writer, reason)` for this profile's `source`. `payload is None` means the reason.
    """

    if profile.source == "mesh":
        meshes = decoded.meshes or None
        return meshes, render.write_mesh(decoded.meshes), _no(decoded, "mesh")
    if profile.source == "points":
        points = decoded.points[0] if decoded.points else None
        return points, render.write_points(points), _no(decoded, "points")
    if profile.source == "point_ply":
        points = decoded.points[0] if decoded.points else None
        return points, render.write_point_ply(points), _no(decoded, "points")
    if profile.source == "image":
        image = decoded.images[0] if decoded.images else None
        return image, render.write_image(image), _no(decoded, "image")
    if profile.source == "feature_points":
        return _feature_points(decoded, companion)
    raise ValueError(
        f"unknown render source {profile.source!r} for {decoded.modality}; known: {list(SOURCES)}"
    )


def _no(decoded: Decoded, what: str) -> str:
    return f"the decoder produced no {what} for {decoded.modality} to render"


def _feature_points(decoded: Decoded, companion: Any):
    """partfield: `(planes, writer, reason)`, where the points are sampled on `companion`."""
    from .. import parts as parts_mod

    planes = decoded.raw
    if isinstance(planes, dict):
        planes = next((planes[key] for key in ("data", "images") if key in planes), None)
    if planes is None:
        return None, None, (
            f"the partfield decode produced no feature planes "
            f"({sorted(decoded.raw) if isinstance(decoded.raw, dict) else type(decoded.raw).__name__})"
        )
    if companion is None:
        return None, None, (
            "partfield's point cloud is sampled ON a mesh, and this chain generated none — add a "
            f"geometry step ({' / '.join(parts_mod.MESH_SOURCES)}) to render it. The three-plane "
            f"PCA composite is still exported as a png."
        )

    def _write(recon_dir) -> None:
        parts_mod.feature_point_cloud(planes, companion, str(recon_dir / "partfield_recon.ply"))

    return planes, _write, ""


def _write_inputs(result: Any, out_dir: str,
                  preview: Optional[Callable[[str, Any], Any]] = None) -> List[Artifact]:
    """The conditioning itself, as files, under `inputs/`."""
    condition = result.condition
    directory = Path(out_dir) / "inputs"
    out: List[Artifact] = []

    # Previews first: whether an entry needs a "no viewable source" record depends on whether
    # anything else can show it. Shard conditioning has no source file, only a thumbnail.
    shown: Dict[str, List[Artifact]] = {}
    if preview is not None:
        for key in sorted(condition.entries):
            written = _write_preview(key, condition.entries[key], directory, preview)
            if written:
                shown.setdefault(key, []).extend(written)

    for key in sorted(condition.entries):
        addr = Addr.parse(key)
        source = condition.sources.get(key)
        if source is None:
            if key not in shown:
                # Distinguish a missing previewer from a source with no preview path.
                why = (
                    "no previewer was supplied — pass `preview=` to export() (tasks.produce does "
                    "this for you) to see it"
                    if preview is None
                    else "no viewable source and nothing that could preview it"
                )
                out.append(Artifact(
                    "inputs", addr, None, True,
                    f"conditioned on {key} from tokens "
                    f"({condition.provenance.get(key, '?')}) — {why}",
                ))
            continue
        directory.mkdir(parents=True, exist_ok=True)
        try:
            out.append(Artifact("inputs", addr, _write_source(source, directory, key)))
        except Exception as exc:  # noqa: BLE001
            out.append(Artifact("inputs", addr, None, True,
                                f"could not write the {key} input: {type(exc).__name__}: {exc}"))
    for written in shown.values():
        out.extend(written)
    return out


def _write_preview(key: str, entry: Any, directory: Path,
                   preview: Callable[[str, Any], Any]) -> List[Artifact]:
    """The viewable form of one conditioning entry: a thumbnail, or the string it decodes to."""
    addr = Addr.parse(key)
    try:
        made = preview(key, entry)
    except Exception as exc:  # noqa: BLE001
        return [Artifact("preview", addr, None, True,
                         f"could not preview {key}: {type(exc).__name__}: {exc}")]
    if made is None:
        return []
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(made, str):
        path = directory / f"{key}_given.txt"
        path.write_text(made + "\n", encoding="utf-8")
        return [Artifact("preview", addr, str(path))]
    path = directory / f"{key}_preview.png"
    made.save(str(path))
    return [Artifact("preview", addr, str(path))]


def _write_source(source: Any, directory: Path, key: str) -> str:
    """One conditioning source -> one file. Images as PNG, strings as text, paths copied."""
    if isinstance(source, str) and os.path.isfile(source):
        return _copy(source, str(directory / f"{key}{Path(source).suffix}"))
    if isinstance(source, str):
        path = directory / f"{key}.txt"
        path.write_text(source + "\n", encoding="utf-8")
        return str(path)
    save = getattr(source, "save", None)
    if callable(save):                       # PIL.Image
        path = directory / f"{key}.png"
        source.save(str(path))
        return str(path)
    export = getattr(source, "export", None)
    if callable(export):                     # trimesh.Trimesh / Scene
        path = directory / f"{key}.glb"
        export(str(path))
        return str(path)
    shape = getattr(source, "shape", None)
    if shape is not None:                    # ndarray: a picture, or a grid/point cloud
        import numpy as np
        from PIL import Image as PILImage

        array = np.asarray(source)
        picture = array.ndim == 2 or (array.ndim == 3 and array.shape[-1] in (1, 3, 4))
        if picture:
            pixels = array if array.dtype == np.uint8 else _to_uint8(array)
            path = directory / f"{key}.png"
            PILImage.fromarray(pixels.squeeze()).save(str(path))
            return str(path)
        path = directory / f"{key}.npy"
        np.save(str(path), array)
        return str(path)
    path = directory / f"{key}.txt"
    path.write_text(f"{type(source).__name__}: {source!r}\n", encoding="utf-8")
    return str(path)


def _to_uint8(array: Any) -> Any:
    import numpy as np

    finite = array[np.isfinite(array)]
    top = float(finite.max()) if finite.size else 1.0
    scale = 255.0 if top <= 1.0 else 255.0 / max(top, 1e-6)
    return np.clip(np.nan_to_num(array) * scale, 0, 255).astype(np.uint8)


def _write_provenance(result: Any, out_dir: str) -> Artifact:
    lines = ["# conditioning", result.condition.describe()]
    plan = getattr(result, "plan", None)
    if plan is not None:
        lines += ["", "# plan"] + [f"[{r.model}] steps {list(r.steps)}" for r in plan.runs]
        if plan.notes:
            lines += ["", "# notes"] + [f"- {n}" for n in plan.notes]
    lines += ["", "# decoded"]
    for step in result.steps:
        lines += [f"  {d.summary()}" for d in step.decoded.values()]
    path = Path(out_dir) / "provenance.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Artifact("provenance", Addr("_meta"), str(path))


def _copy(source: str, destination: str) -> str:
    import shutil

    shutil.copyfile(source, destination)
    return destination
