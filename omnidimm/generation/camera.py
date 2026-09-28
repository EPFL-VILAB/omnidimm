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
"""Define camera poses and camera rigs for generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np
from loguru import logger

# A pose entry: either a 3-vector camera position or a 4x4 transform.
Pose = Union[np.ndarray, list]


@dataclass(frozen=True)
class Cameras:
    """Camera poses and pose-free view indices for a generation chain."""

    poses: Dict[int, Pose]
    # The views with no known camera.
    poseless_views: FrozenSet[int] = frozenset()

    @property
    def poseless(self) -> bool:
        """Whether ANY view is pose-free"""
        return bool(self.poseless_views)

    def is_poseless(self, view: Optional[int]) -> bool:
        """Whether THIS view has no camera. `None` (a whole-object address) is never pose-free."""
        return view is not None and view in self.poseless_views

    def views(self) -> tuple:
        return tuple(sorted(self.poses))

    def only(self, views: Iterable[Optional[int]]) -> "Cameras":
        """Just the entries for `views`, dropping the rest."""
        wanted = {v for v in views if v is not None}
        return Cameras(
            poses={v: p for v, p in self.poses.items() if v in wanted},
            poseless_views=frozenset(v for v in self.poseless_views if v in wanted),
        )

    def union(self, other: "Cameras", *, strict: bool = True) -> "Cameras":
        """Merge camera sets, rejecting conflicts unless strict is False."""
        poses = dict(self.poses)
        for view, pose in other.poses.items():
            if view in poses and not same_camera(poses[view], pose):
                if strict:
                    raise ValueError(
                        f"two cameras for view {view}: {poses[view]!r} and {pose!r}. Two inputs at "
                        f"one view index must agree — renumber one, or compose the sources with "
                        f"Composed.of(...)."
                    )
                logger.warning(
                    f"view {view} is an input taken from camera {poses[view]!r}, but the target ring "
                    f"puts view {view} at {pose!r}. The ring wins, so anything generated at view "
                    f"{view} will not line up with the input there. If it should, keep the input's "
                    f"own camera at view {view} and give the ring the other views — "
                    f"Composed.of(GTPose({{{view}: input_camera}}), Rig(..., first_view={view + 1}))."
                )
            poses[view] = pose
        return Cameras(
            poses=poses,
            poseless_views=self.poseless_views | other.poseless_views,
        )


@dataclass(frozen=True)
class GTPose:
    """Real cameras the caller already has, as `{view_index: pose}`."""

    poses: Mapping[int, Pose]

    def resolve(self) -> Cameras:
        return Cameras(poses=dict(self.poses))


@dataclass(frozen=True)
class Rig:
    """A synthetic ring of `n_views` cameras."""

    n_views: int
    elevation: float = 1.0
    start_deg: float = 0.0
    first_view: int = 0

    def resolve(self) -> Cameras:
        ring = make_circular_views(self.n_views, self.elevation, self.start_deg)
        return Cameras(poses={self.first_view + i: p for i, p in enumerate(ring)})


@dataclass(frozen=True)
class Anchored:
    """A ring whose first camera points along `centre`, a real camera's position."""

    centre: np.ndarray
    n_views: int
    first_view: int = 0

    def resolve(self) -> Cameras:
        elevation, start_deg = ring_params_for(self.centre)
        return Rig(
            n_views=self.n_views,
            elevation=elevation,
            start_deg=start_deg,
            first_view=self.first_view,
        ).resolve()


@dataclass(frozen=True)
class PoseFree:
    """No camera known e.g. a phone photo, or any `raw_rgb_448` input."""

    n_views: int = 1
    first_view: int = 0

    def resolve(self) -> Cameras:
        views = {self.first_view + i for i in range(self.n_views)}
        return Cameras(
            poses={v: np.eye(4, dtype=np.float32) for v in sorted(views)},
            poseless_views=frozenset(views),
        )


@dataclass(frozen=True)
class Predicted:
    """A pose estimated from the input image — exactly one camera."""

    predict: Callable[[object], Pose]
    image: object
    view: int = 0

    def resolve(self) -> Cameras:
        return Cameras(poses={self.view: self.predict(self.image)})


def ring_params_for(centre: Iterable[float]) -> tuple:
    """`(elevation, start_deg)` that would put `make_circular_views`' first camera at `centre`."""
    cam = np.asarray(list(centre), dtype=np.float64)
    norm = float(np.linalg.norm(cam))
    planar = float(np.linalg.norm(cam[:2]))

    # If the camera is on the z axis or at 0, fall back to the default params.
    if norm < 1e-6 or planar < 1e-6:
        return 1.0, 0.0

    cam = cam / norm
    start_deg = float(np.degrees(np.arctan2(cam[1], cam[0])))
    elevation = float(np.sqrt(3.0) * cam[2] / np.linalg.norm(cam[:2]))
    return elevation, start_deg


def camera_from_plucker(rays: np.ndarray, *, tol: float = 5e-2) -> Optional[np.ndarray]:
    """The camera a Plücker ray grid was built from, or `None` if it names no single camera."""
    array = np.asarray(rays, dtype=np.float64)
    if array.ndim < 2 or array.shape[-1] < 6:
        return None
    array = array.reshape(-1, array.shape[-1])
    if array.shape[0] == 0 or not np.isfinite(array).all():
        return None

    directions = array[:, :3]
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    if float(norms.min()) < 1e-9:
        return None
    directions = directions / norms
    moments = array[:, 3:6]

    a = len(directions) * np.eye(3) - directions.T @ directions
    # Every ray parallel: one direction names a line, not a point on it.
    if float(np.linalg.cond(a)) > 1e8:
        return None
    centre = np.linalg.solve(a, np.cross(directions, moments).sum(axis=0))

    scale = max(float(np.abs(moments).max()), 1.0)
    residual = float(np.abs(np.cross(centre, directions) - moments).max())
    if residual > tol * scale:
        return None
    # A camera at the origin has zero moments and no direction to recover.
    return None if float(np.linalg.norm(centre)) < 1e-6 else centre


@dataclass(frozen=True)
class Composed:
    """Several camera sources in one chain, on disjoint view numbers."""

    parts: Tuple["CameraSpec", ...]

    @classmethod
    def of(cls, *parts: "CameraSpec") -> "Composed":
        return cls(parts=tuple(parts))

    def resolve(self) -> Cameras:
        poses: Dict[int, Pose] = {}
        poseless_views: set = set()
        for part in self.parts:
            cameras = part.resolve()
            overlap = sorted(set(cameras.poses) & set(poses))
            if overlap:
                raise ValueError(
                    f"{type(part).__name__} claims view(s) {overlap}, already taken by an earlier "
                    f"source. Offset it with first_view= past {max(poses)}."
                )
            poses.update(cameras.poses)
            poseless_views |= cameras.poseless_views
        return Cameras(poses=poses, poseless_views=frozenset(poseless_views))


def as_matrix(pose: Pose) -> np.ndarray:
    """A pose as a 4x4, from either a 3-vector camera position or an existing transform."""
    array = np.asarray(pose, dtype=np.float64)
    return array if array.shape == (4, 4) else transform_matrix_from_xyz(array)


# Separate from `conditioning/entries.to_matrix`, which keeps the caller's dtype instead of float64.


def same_camera(one: Pose, other: Pose) -> bool:
    """Whether two poses are the same camera, whichever representation each arrived in."""
    return bool(np.allclose(as_matrix(one), as_matrix(other), rtol=0.0, atol=2e-2))


# Anything that can return a `Cameras` object via `resolve()`
CameraSpec = Union[GTPose, Rig, Anchored, PoseFree, Predicted, Composed]


def resolve(spec: Optional[CameraSpec]) -> Cameras:
    """Resolve a camera specification, using an empty camera set for None."""
    if spec is None:
        return Cameras(poses={})
    return spec.resolve()


def transform_matrix_from_xyz(xyz: Iterable[float]) -> np.ndarray:
    """Make a camera transform looking from `xyz` (radius renormalised to 2) directed to the origin."""
    from ..data.geometry import get_extrinsic

    xyz_arr = np.asarray(list(xyz), dtype=np.float32)
    norm = float(np.linalg.norm(xyz_arr))
    if norm < 1e-8:
        raise ValueError("Camera xyz must be non-zero.")

    # Normalize cam position and get the extrinsic matrix
    xyz_arr = 2.0 * (xyz_arr / norm)
    extrinsic = get_extrinsic(xyz_arr)

    # Apply rotation to match nerfstudio's coordinate system
    extrinsic[:3, 3] = xyz_arr
    extrinsic[:3, :3] = extrinsic[:3, :3].T @ np.diag([1, -1, -1])
    return extrinsic


def make_circular_views(
    n_views: int,
    elevation: float = 1.0,
    start_deg: float = 0.0,
) -> List[np.ndarray]:
    """Get `n_views` camera positions evenly spaced around the object on a ring."""
    width_modifier = float(np.sqrt(3))
    angles = np.linspace(0, 360, n_views, endpoint=False) + start_deg
    points = np.stack(
        [
            np.cos(np.deg2rad(angles)),
            np.sin(np.deg2rad(angles)),
            np.full_like(angles, elevation),
        ],
        axis=1,
    )
    points[:, :2] = width_modifier * (
        points[:, :2] / np.linalg.norm(points[:, :2], axis=1, keepdims=True)
    )
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return [p for p in points]
