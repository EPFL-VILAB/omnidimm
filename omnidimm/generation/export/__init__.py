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
"""Export generated outputs and conditioning inputs to files."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from ...blender import discover as blender
from ...core.address import Addr
from ..decode.base import Decoded
# NOT `from .
from . import compress
from .artifacts import Artifact, Export
from .profiles import (
    BLENDER_KINDS,
    DEFAULT_KINDS,
    KIND_SOURCES,
    PROFILES,
    REQUIREMENTS,
    SOURCES,
    RenderProfile,
    check,
    require,
)
from .writers import (
    _blender_input,
    _copy,
    _decimate,
    _feature_points,
    _no,
    _render_glb,
    write_cameras_json as _write_cameras_json,
    _to_uint8,
    _write_inputs,
    _write_preview,
    _write_provenance,
    _write_source,
)

__all__ = [
    "Artifact", "Export", "RenderProfile", "PROFILES", "SOURCES", "REQUIREMENTS",
    "BLENDER_KINDS", "DEFAULT_KINDS", "KIND_SOURCES", "check", "require", "export",
]


# --------------------------------------------------------------------------- export

def export(
    result: Any,
    out_dir: str,
    kinds: Sequence[str] = DEFAULT_KINDS,
    *,
    key: str = "sample",
    strict: bool = False,
    include_conditioning: bool = False,
    preview: Optional[Callable[[str, Any], Any]] = None,
    log: Callable[[str], None] = print,
) -> Export:
    """Write `result`'s artifacts into `out_dir`."""
    unavailable, status = check(kinds)
    if unavailable and strict:
        raise RuntimeError(f"strict export: {unavailable} unavailable.\n{status.explain()}")
    if unavailable:
        log(f"! {unavailable} will be DEGRADED:\n{status.explain()}")

    os.makedirs(out_dir, exist_ok=True)
    out = Export(out_dir=out_dir)
    if "provenance" in kinds:
        out.artifacts.append(_write_provenance(result, out_dir))
    if "inputs" in kinds:
        out.artifacts.extend(_write_inputs(result, out_dir, preview=preview))

    # partfield renders on a sibling modality's mesh, which may be generated in any step.
    companion = _companion_mesh(result, kinds)

    # One camera set for the whole export, so every modality's views line up.
    cameras_json = None
    if "still" in kinds:
        cameras_json = _write_cameras_json(getattr(result, "cameras", None), out_dir)
        if cameras_json is None:
            log("! still: no generated cameras on the result — canonical renders only, no aligned views")

    for index, step in enumerate(result.steps):
        for modality in step.target_domains:
            decoded = step.decoded.get(modality)
            if decoded is None:
                out.artifacts.append(Artifact(
                    kind="png", addr=Addr(modality), degraded=True,
                    reason="step was not decoded — pass detokenize=True to run()",
                ))
                continue
            # A step decodes every view it held, not just the ones it generated, so the images
            # have to be matched to view numbers and the held ones skipped.
            views = _view_order(step, modality)
            fresh = set(step.new_views_per_domain.get(modality) or [])
            out.artifacts.extend(_export_one(
                decoded, kinds, out_dir, f"{key}_s{index}", status, log,
                views=views,
                only=None if include_conditioning or not views else fresh,
                companion=companion,
                cameras_json=cameras_json,
            ))

    log(out.describe())
    return out


def _companion_mesh(result: Any, kinds: Sequence[str]) -> Any:
    """The mesh `partfield`'s point cloud is sampled on, or None. Only looked up when needed."""
    if "glb" not in kinds:
        return None
    if not any("partfield" in step.target_domains for step in result.steps):
        return None
    from .. import parts as parts_mod

    return parts_mod.mesh_from(result)


def _view_order(step: Any, modality: str) -> List[int]:
    """The view number of each decoded image, in order. Empty for a whole-object modality."""
    entry = step.raw.get(modality) if isinstance(step.raw, dict) else None
    if not isinstance(entry, dict) or entry.get("view_num") is None:
        return []
    return [int(v) for v in entry["view_num"][0].tolist()]


def _export_one(
    decoded: Decoded,
    kinds: Sequence[str],
    out_dir: str,
    stem: str,
    status: blender.Status,
    log: Callable[[str], None],
    views: Optional[Sequence[int]] = None,
    only: Optional[Set[int]] = None,
    cameras_json: Any = None,
    companion: Any = None,
) -> List[Artifact]:
    modality = decoded.modality
    addr = Addr(modality)
    out: List[Artifact] = []

    for position, image in enumerate(decoded.images):
        view = int(views[position]) if views and position < len(views) else position
        if only is not None and view not in only:
            continue
        # Only a view-dependent modality gets a view on its ADDRESS.
        at = addr.at_view(view) if views else addr
        if "png" in kinds:
            path = os.path.join(out_dir, f"{stem}_{modality}_view{view}.png")
            image.save(path)
            out.append(Artifact("png", at, path))
        if "webp" in kinds:
            path = os.path.join(out_dir, f"{stem}_{modality}_view{view}.webp")
            written, reason = compress.to_webp(image, path)
            out.append(Artifact("webp", at, written, bool(reason), reason))

    if decoded.texts and "text" in kinds:
        path = os.path.join(out_dir, f"{stem}_{modality}.txt")
        Path(path).write_text("\n".join(decoded.texts) + "\n", encoding="utf-8")
        out.append(Artifact("text", addr, path))

    # Save matched object identifiers alongside the retrieval preview.
    if "hits" in kinds and isinstance(decoded.raw, dict) and "hits" in decoded.raw:
        path = os.path.join(out_dir, f"{stem}_{modality}_hits.json")
        Path(path).write_text(json.dumps(decoded.raw, indent=2), encoding="utf-8")
        out.append(Artifact("hits", addr, path))

    # Files the decoder already wrote (obj meshes, TRELLIS plys, videos, bbox wireframes): copy the
    # ones that were asked for into the export directory rather than leaving them in temp.
    for kind, paths in decoded.files.items():
        if kind not in kinds:
            continue
        for number, source in enumerate(paths):
            destination = os.path.join(out_dir, f"{stem}_{modality}_{number}{Path(source).suffix}")
            out.append(Artifact(kind, addr, _copy(source, destination)))

    if {"glb", "still"} & set(kinds) and PROFILES.get(modality, RenderProfile()).scene:
        rendered_all = _render_glb(
            decoded, out_dir, stem, status, companion,
            cameras_json=cameras_json, stills="still" in kinds,
        )
        out.extend(a for a in rendered_all if a.kind in kinds)
        # `_decimate` derives from the GLB specifically, so pick it out rather than assuming
        # position — with stills on, the list is glb + N stills.
        rendered = next((a for a in rendered_all if a.kind == "glb"), None)
        # The decimated variant is derived from the rendered GLB, so it can only exist here.
        if "decimated_glb" in kinds and rendered is not None:
            out.append(_decimate(rendered))

    if "spz" in kinds:
        for number, ply in enumerate(decoded.files.get("ply", [])):
            written, reason = compress.to_spz(
                ply, os.path.join(out_dir, f"{stem}_{modality}_{number}.spz"),
            )
            out.append(Artifact("spz", addr, written, bool(reason), reason))

    if decoded.degraded:
        out.append(Artifact("png", addr, None, True, f"decoder: {decoded.degraded}"))
    out.extend(_inapplicable(decoded, kinds, {a.kind for a in out}))
    return out


#: `kind -> (does this modality have the thing it is derived from, what that thing is)`.


def _inapplicable(decoded: Decoded, kinds: Sequence[str], produced: Set[str]) -> List[Artifact]:
    """One `n/a` line per requested kind this modality cannot have."""
    out: List[Artifact] = []
    for kind in kinds:
        if kind in produced or kind not in KIND_SOURCES:
            continue
        has, what = KIND_SOURCES[kind]
        if has(decoded):
            continue        # it has the source; something else already reported why there is no file
        out.append(Artifact(
            kind, Addr(decoded.modality), None, reason=f"no {what} for {decoded.modality}",
            inapplicable=True,
        ))
    return out
