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
"""Thumbnails of decoded data, for looking at conditioning that is not a picture."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

#: Thumbnail edge in pixels.
SIZE = 256

#: Background and the near/far ends of the depth ramp.
BACKGROUND = (24, 24, 28)
NEAR = (245, 245, 250)
FAR = (70, 80, 110)

#: Points drawn at most, and the density below which a point is empty space.
MAX_POINTS = 60_000
MIN_DENSITY = 0.01


def thumbnail(decoded: Any, size: int = SIZE, camera: Any = None) -> Optional[Any]:
    """One recognisable picture of whatever `decoded` holds, or None if it holds nothing visual."""
    images = list(getattr(decoded, "images", ()) or ())
    if images:
        return images[0]
    meshes = list(getattr(decoded, "meshes", ()) or ())
    if meshes:
        return from_mesh(meshes[0], size, camera=camera)
    points = list(getattr(decoded, "points", ()) or ())
    if points is not None and len(points):
        return from_points(points[0], size, camera=camera)
    boxes = list(getattr(decoded, "boxes", ()) or ())
    if boxes:
        return from_box(boxes[0], size, camera=camera)
    return None


def from_mesh(mesh: Any, size: int = SIZE, camera: Any = None) -> Optional[Any]:
    """A shaded orthographic view of a mesh, painter-sorted back to front."""
    import numpy as np
    from PIL import Image, ImageDraw

    vertices = np.asarray(getattr(mesh, "vertices", ()), dtype=float)
    faces = np.asarray(getattr(mesh, "faces", ()), dtype=int)
    if vertices.size == 0:
        return None
    if faces.size == 0:
        return from_points(vertices, size, camera=camera)

    screen, depth = _project(vertices, size, camera=camera)
    # Draw triangles from back to front.
    order = np.argsort(depth[faces].mean(axis=1))
    image = Image.new("RGB", (size, size), BACKGROUND)
    draw = ImageDraw.Draw(image)
    shade = _ramp(depth[faces].mean(axis=1))
    for index in order:
        triangle = [tuple(screen[vertex]) for vertex in faces[index]]
        draw.polygon(triangle, fill=shade[index])
    return image


def from_points(points: Any, size: int = SIZE, camera: Any = None) -> Optional[Any]:
    """Depth-shaded dots. Handles `(N, 3)`, `(N, 6)` (RGB) and `(N, 7)` (RGB + density)."""
    import numpy as np
    from PIL import Image, ImageDraw

    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] < 3:
        return None
    if array.shape[1] >= 7:
        dense = array[array[:, 6] > MIN_DENSITY]
        # An all-empty grid is a real outcome, so it must not fall back to a solid block.
        array = dense
        if array.shape[0] == 0:
            return None
    if array.shape[0] > MAX_POINTS:
        array = array[:: int(np.ceil(array.shape[0] / MAX_POINTS))]
    screen, depth = _project(array[:, :3], size, camera=camera)
    image = Image.new("RGB", (size, size), BACKGROUND)
    draw = ImageDraw.Draw(image)
    shade = _ramp(depth)
    radius = 1 if array.shape[0] > 20000 else 2
    for (x, y), colour in zip(screen, shade):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=colour)
    return image


def from_box(box: Sequence[float], size: int = SIZE, camera: Any = None) -> Optional[Any]:
    """The 8 corners of an axis-aligned box, wireframed."""
    import numpy as np
    from PIL import Image, ImageDraw

    values = np.asarray(box, dtype=float).reshape(-1)
    if values.size < 6:
        return None
    lo, hi = values[:3], values[3:6]
    corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                        for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)
    screen, _ = _project(corners, size, pad=0.25, camera=camera)
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6),
             (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    image = Image.new("RGB", (size, size), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for a, b in edges:
        draw.line([tuple(screen[a]), tuple(screen[b])], fill=NEAR, width=2)
    return image


def _project(vertices: Any, size: int, pad: float = 0.08, camera: Any = None) -> Tuple[Any, Any]:
    """`(screen_xy, depth01)` under a fixed three-quarter view, or under `camera`'s orientation."""
    import numpy as np

    points = np.asarray(vertices, dtype=float).reshape(-1, 3)
    centre = (points.max(axis=0) + points.min(axis=0)) / 2.0
    extent = float(np.abs(points - centre).max()) or 1.0
    unit = (points - centre) / extent

    if camera is not None:
        # World -> camera axes.
        view = unit @ np.asarray(camera, dtype=float)[:3, :3]
    else:
        # Enough of an angle to show depth, close enough to head-on to still recognise the object.
        ay, ax = np.radians(30.0), np.radians(20.0)
        rot_y = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        rot_x = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
        view = unit @ rot_y.T @ rot_x.T

    span = (1.0 - pad) * size / 2.0
    screen = np.empty((view.shape[0], 2), dtype=int)
    screen[:, 0] = np.clip(size / 2.0 + view[:, 0] * span, 0, size - 1).astype(int)
    screen[:, 1] = np.clip(size / 2.0 - view[:, 1] * span, 0, size - 1).astype(int)

    z = view[:, 2]
    depth = (z - z.min()) / (z.max() - z.min()) if z.max() > z.min() else np.zeros_like(z)
    return screen, depth


def _ramp(depth: Any) -> list:
    """Depth 0..1 -> FAR..NEAR, as RGB tuples."""
    import numpy as np

    values = np.clip(np.asarray(depth, dtype=float).reshape(-1), 0.0, 1.0)
    near, far = np.array(NEAR, dtype=float), np.array(FAR, dtype=float)
    mixed = far[None, :] + (near - far)[None, :] * values[:, None]
    return [tuple(int(c) for c in row) for row in mixed]
