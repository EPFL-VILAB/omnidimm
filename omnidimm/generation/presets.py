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
"""The paper and website tasks, as `ChainSpec`s."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from ..core.address import Addr
from .spec import ChainSpec, Drop, Step, spread

#: The 2D figure's own settings, deliberately not `params.STEP_PARAMS`'s defaults.
FIGURE_2D_PARAMS: Mapping[str, Any] = {"decoding_steps": 16, "temps": 0.0, "cfg_scales": 2.0}

#: Texturing schedule by step kind.
TEXTURING_PARAMS: Mapping[str, Any] = {
    "depth": {"decoding_steps": 64, "temps": 0.0, "cfg_scales": 2.0},
    "rgb": {"decoding_steps": 8, "temps": 0.0, "cfg_scales": 2.0, "temp_schedules": "linear"},
    "trellis": {"decoding_steps": 64, "temps": 0.2, "cfg_scales": 3.0,
                "temp_schedules": "linear"},
    "sr": {"decoding_steps": 16, "temps": 0.0, "cfg_scales": 2.0, "temp_schedules": "linear"},
}


def novel_views(
    modality: Addr,
    n_novel: int = 8,
    first_view: int = 1,
    params: Optional[Mapping[str, Any]] = None,
    together: bool = False,
) -> ChainSpec:
    """`n_novel` new views of one modality."""
    views = spread(modality, range(first_view, first_view + n_novel))
    if together:
        return ChainSpec.of(Step.of(*views, params=params))
    return ChainSpec.of(*(Step.of(view, params=params) for view in views))


def gen_from_2d(
    row: Addr,
    n_novel: int = 8,
    three_d: Sequence[Addr] = (Addr("mesh_cube3d"), Addr("trellis")),
) -> ChainSpec:
    """One modality's novel views, then 3D from the accumulated state."""
    views = spread(row, range(0, n_novel + 1))
    steps = [Step.of(views[0], params=FIGURE_2D_PARAMS)]
    if len(views) > 1:
        steps.append(Step.of(views[1], params=FIGURE_2D_PARAMS, drop=Drop.all_except(views[0])))
        steps += [Step.of(view, params=FIGURE_2D_PARAMS) for view in views[2:]]
    steps += [Step.of(addr) for addr in three_d]
    return ChainSpec.of(*steps)


def gen_from_3d(
    n_views: int = 8,
    also: Sequence[Addr] = (Addr("mesh_cube3d"),),
    rows: Sequence[Addr] = (),
    super_resolution: bool = False,
) -> ChainSpec:
    """RGB views plus further 3D representations, from a 3D input."""
    steps = [Step.of(*spread(row, range(n_views)),
                     params={"decoding_steps": 8 * n_views, "temps": 0.0, "cfg_scales": 2.0})
             for row in rows]
    steps += [Step.of(view, params=TEXTURING_PARAMS["rgb"] if rows else None)
              for view in spread(Addr("image_cosmos"), range(n_views))]
    steps += [Step.of(addr) for addr in also]
    if super_resolution:
        steps += [Step.of(view, model="sr", params=TEXTURING_PARAMS["sr"])
                  for view in spread(Addr.of("image_cosmos", level=448), range(n_views))]
    return ChainSpec.of(*steps)


def chained_2d(
    n_views: int = 9,
    rows: Sequence[Addr] = (Addr("depth_cosmos"), Addr("normals_v2@224"),
                            Addr("canny_edges"), Addr("mask")),
    three_d: Sequence[Addr] = (Addr("mesh_cube3d"), Addr("trellis")),
    both_resolutions: bool = True,
) -> ChainSpec:
    """One posed view in, the whole ring out at every 2D modality, then 3D."""
    steps = []
    for view in range(1, n_views):
        steps.append(Step.of(Addr("image_cosmos", view), params=TEXTURING_PARAMS["rgb"]))
        if both_resolutions:
            steps.append(Step.of(
                Addr.of("image_cosmos", view, level=448),
                params={"decoding_steps": 16, "temps": 0.0, "cfg_scales": 2.0,
                        "temp_schedules": "linear"},
            ))
    steps += [Step.of(*spread(row, range(n_views)),
                      params={"decoding_steps": 8 * n_views, "temps": 0.0, "cfg_scales": 2.0})
              for row in rows]
    steps += [
        Step.of(Addr("mesh_cube3d"),
                params={"decoding_steps": 16, "temps": 0.01, "cfg_scales": 2.0}),
        Step.of(Addr("trellis"), params=TEXTURING_PARAMS["trellis"]),
    ] if tuple(a.base for a in three_d) == ("mesh_cube3d", "trellis") else [
        Step.of(addr) for addr in three_d
    ]
    return ChainSpec.of(*steps)


def texturing(n_views: int = 8, super_resolution: bool = True,
              fill_geometry: bool = False) -> ChainSpec:
    """3D geometry (+ a palette) -> depth, RGB, a textured splat, then the 448 views."""
    steps = [Step.of(*spread(Addr("depth_cosmos"), range(n_views)),
                     params=TEXTURING_PARAMS["depth"])]
    steps += [Step.of(view, params=TEXTURING_PARAMS["rgb"])
              for view in spread(Addr("image_cosmos"), range(n_views))]
    if fill_geometry:
        steps.append(Step.of(Addr("mesh_cube3d"),
                             params={"decoding_steps": 16, "temps": 0.01, "cfg_scales": 2.0}))
    steps.append(Step.of(Addr("trellis"), params=TEXTURING_PARAMS["trellis"]))
    if super_resolution:
        steps += [Step.of(view, model="sr", params=TEXTURING_PARAMS["sr"])
                  for view in spread(Addr.of("image_cosmos", level=448), range(n_views))]
    return ChainSpec.of(*steps)


def with_super_resolution(
    spec: ChainSpec,
    views: Sequence[int],
    regenerate: bool = True,
) -> ChainSpec:
    """Append SR steps for `views`, terminally."""
    targets = spread(Addr.of("image_cosmos", level=448), views)
    if regenerate:
        first = Step.of(targets[0], model="sr", drop=Drop.of(*targets))
        rest = [Step.of(t, model="sr") for t in targets[1:]]
        return ChainSpec.of(*spec.steps, first, *rest)
    return ChainSpec.of(*spec.steps, *(Step.of(t, model="sr") for t in targets))


def any_to_any(outputs: Sequence[Addr], views: Sequence[int] = (0,)) -> ChainSpec:
    """The from->to grid: one step per requested output."""
    steps = []
    for addr in outputs:
        if addr.view is not None:
            steps.append(Step.of(addr))
        elif _is_probably_view_dependent(addr):
            steps.extend(Step.of(view) for view in spread(addr, views))
        else:
            steps.append(Step.of(addr))
    return ChainSpec.of(*steps)


def retrieve(modality: str = "ulip", view: int = 0) -> ChainSpec:
    """Generate a retrieval feature, so `decode` can look up what it is near."""
    if modality not in ("ulip", "DINOv2-B14-global"):
        raise ValueError(
            f"{modality} is not a retrieval modality; use 'ulip' or 'DINOv2-B14-global'"
        )
    target = Addr(modality) if modality == "ulip" else Addr(modality, view)
    return ChainSpec.of(Step.of(target))


def caption(level: int = 0, modality: str = "marvel_text") -> ChainSpec:
    """Ask for a caption at one detail level."""
    if modality == "t5_embedding":
        raise ValueError(
            "t5_embedding is input-only and cannot be generated; use "
            "conditions.from_text(Addr('t5_embedding'), caption) as conditioning"
        )
    return ChainSpec.of(Step.of(Addr.of(modality, level=level)))


#: Names that depend on the view in every configured model.
_VIEW_DEPENDENT_NAMES = frozenset({
    "image_cosmos", "image_cosmos_448", "depth_cosmos", "normals_v2@224", "canny_edges", "mask",
    "CLIP-B16-224", "DINOv2-B14-224", "DINOv2-B14-global", "raw_rgb_448",
})


def _is_probably_view_dependent(addr: Addr) -> bool:
    return addr.base in _VIEW_DEPENDENT_NAMES
