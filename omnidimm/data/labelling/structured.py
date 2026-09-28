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
"""Mesh-derived structured text labels: rendered palettes and Blender bboxes."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np
from loguru import logger

from ...blender import discover
from . import renders

# These are the image-palette training conventions in ``conf/tokenization/palette.yaml``.
PALETTE_RENDER_VIEWS = 20
PALETTE_RENDER_RESOLUTION = renders.source_render_size()
PALETTE_IMAGE_SIZE = 128
PALETTE_BACKGROUND = 0
PALETTE_DEFAULT_LEVEL = 4
PALETTE_RENDER_SEED = 0


def palette_from_mesh(
    source: Any,
    work_dir: str | os.PathLike,
    n_colors: int = PALETTE_DEFAULT_LEVEL,
    binary: str | None = None,
) -> Tuple[List[Tuple[int, int, int]], Path]:
    """Render the mesh and cluster its visible pixels into a palette.

    Transparent pixels are discarded, remaining pixels are composited over black, and all views are
    clustered together.
    """
    if n_colors < 1:
        raise ValueError(f"palette level must be positive, got {n_colors}")

    work = _work_dir(source, work_dir, "palette")
    render_dir = work / "renders"
    cache = work / f"palette_{n_colors}.json"
    signature = _source_signature(source)
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if (
            saved.get("source_signature") == signature
            and int(saved.get("n_views", -1)) == PALETTE_RENDER_VIEWS
            and int(saved.get("n_colors", -1)) == n_colors
            and len(saved.get("colors", [])) == n_colors
        ):
            return (
                [tuple(int(channel) for channel in color) for color in saved["colors"]],
                render_dir,
            )

    render_set = renders.render_views(
        source,
        render_dir,
        n_views=PALETTE_RENDER_VIEWS,
        resolution=PALETTE_RENDER_RESOLUTION,
        rgb_only=True,
        binary=binary,
        cam_sample_mode="random",
        seed=PALETTE_RENDER_SEED,
    )
    if len(render_set.views) != PALETTE_RENDER_VIEWS:
        raise RuntimeError(
            f"palette labelling needs exactly {PALETTE_RENDER_VIEWS} Blender views, got "
            f"{len(render_set.views)} in {render_dir}"
        )

    colors = _rendered_colors(render_set)
    palette = _cluster(colors, n_colors)
    palette = [tuple(int(round(channel)) for channel in color) for color in palette]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps(
            {
                "source_signature": signature,
                "n_views": PALETTE_RENDER_VIEWS,
                "n_colors": n_colors,
                "colors": palette,
            }
        ),
        encoding="utf-8",
    )
    logger.info(
        f"[palette] {source!s}: clustered {len(colors):,} rendered pixels from "
        f"{PALETTE_RENDER_VIEWS} views into {n_colors} colors"
    )
    return palette, render_dir


def palette_levels_from_mesh(
    source: Any,
    work_dir: str | os.PathLike,
    levels: Sequence[int] = tuple(range(1, 8)),
    binary: str | None = None,
) -> Tuple[dict[int, List[Tuple[int, int, int]]], Path]:
    """Render once and build the requested palette levels from shared views."""
    requested = tuple(sorted({int(level) for level in levels}))
    if not requested or requested[0] < 1:
        raise ValueError(f"palette levels must be positive, got {requested}")

    work = _work_dir(source, work_dir, "palette")
    render_dir = work / "renders"
    cache = work / "palette_levels.json"
    signature = _source_signature(source)
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        colors = saved.get("colors", {})
        if (
            saved.get("source_signature") == signature
            and int(saved.get("n_views", -1)) == PALETTE_RENDER_VIEWS
            and all(str(level) in colors for level in requested)
        ):
            return (
                {
                    level: [
                        tuple(int(channel) for channel in color)
                        for color in colors[str(level)]
                    ]
                    for level in requested
                },
                render_dir,
            )

    render_set = renders.render_views(
        source,
        render_dir,
        n_views=PALETTE_RENDER_VIEWS,
        resolution=PALETTE_RENDER_RESOLUTION,
        rgb_only=True,
        binary=binary,
        cam_sample_mode="random",
        seed=PALETTE_RENDER_SEED,
    )
    if len(render_set.views) != PALETTE_RENDER_VIEWS:
        raise RuntimeError(
            f"palette labelling needs exactly {PALETTE_RENDER_VIEWS} Blender views, got "
            f"{len(render_set.views)} in {render_dir}"
        )

    pixels = _rendered_colors(render_set)
    palettes: dict[int, List[Tuple[int, int, int]]] = {}
    unique = len(set(pixels))
    for level in requested:
        # Preserve the public empty-palette convention when a level exceeds visible colors.
        if level > unique:
            palettes[level] = []
            continue
        palette = _cluster(pixels, level)
        palettes[level] = [tuple(int(round(channel)) for channel in color) for color in palette]

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps(
            {
                "source_signature": signature,
                "n_views": PALETTE_RENDER_VIEWS,
                "colors": {str(level): colors for level, colors in palettes.items()},
            }
        ),
        encoding="utf-8",
    )
    logger.info(
        f"[palette] {source!s}: clustered {len(pixels):,} rendered pixels from "
        f"{PALETTE_RENDER_VIEWS} views into levels {list(requested)}"
    )
    return palettes, render_dir


def bbox_from_mesh(
    source: Any,
    work_dir: str | os.PathLike,
    binary: str | None = None,
) -> Tuple[List[float], Path]:
    """Extract six normalized bbox coordinates using Blender preprocessing."""
    work = _work_dir(source, work_dir, "bbox")
    bbox_file = work / "bbox.txt"
    signature = _source_signature(source)
    cache = work / "bbox.json"
    if cache.is_file() and bbox_file.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("source_signature") == signature and len(saved.get("corners", [])) == 6:
            return [float(value) for value in saved["corners"]], bbox_file

    mesh_path = renders._as_path(source, work)
    script = Path(__file__).resolve().parent / "blender" / "extract_bbox.py"
    if not script.is_file():
        raise FileNotFoundError(f"bbox extraction script missing at {script}")
    blender = binary or discover.find_binary()
    if not blender:
        raise RuntimeError(
            "no Blender binary is available for normalized bbox extraction. Set "
            "OMNIDIMM_BLENDER_BIN or run scripts/install_blender_labelling.py."
        )

    command = [
        blender,
        "--background",
        "--python",
        str(script),
        "--",
        "--input",
        str(mesh_path),
        "--output",
        str(bbox_file),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
        check=False,
    )
    if completed.returncode != 0 or not bbox_file.is_file():
        tail = (completed.stdout or "")[-1500:] + (completed.stderr or "")[-1500:]
        raise RuntimeError(
            f"Blender normalized bbox extraction failed (exit {completed.returncode}) for "
            f"{source!s}. Output tail:\n{tail}"
        )

    corners = [float(value) for value in bbox_file.read_text(encoding="utf-8").split()]
    if len(corners) != 6 or any(not np.isfinite(value) for value in corners):
        raise ValueError(f"Blender wrote an invalid normalized bbox to {bbox_file}: {corners}")
    if any(value < -1.000001 or value > 1.000001 for value in corners):
        raise ValueError(f"Blender normalized bbox is outside [-1, 1]: {corners}")

    cache.write_text(
        json.dumps({"source_signature": signature, "corners": corners}), encoding="utf-8"
    )
    logger.info(f"[bbox] {source!s}: Blender normalized coordinates {corners}")
    return corners, bbox_file


def _rendered_colors(render_set: Any) -> List[Tuple[float, float, float]]:
    """Read RGBA render files with the palette dataset's alpha/black-background convention."""
    from PIL import Image
    from torchvision import transforms

    resize = transforms.Resize(PALETTE_IMAGE_SIZE)
    colors: List[Tuple[float, float, float]] = []
    for view in render_set.views:
        if view.rgb is None:
            raise RuntimeError(f"palette render view {view.view} has no RGB file")
        image = resize(Image.open(view.rgb).convert("RGBA"))
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 4:
            raise ValueError(f"expected an RGBA render at {view.rgb}, got {array.shape}")
        visible = array[array[..., 3] != 0]
        if len(visible) == 0:
            continue
        alpha = visible[:, 3].astype(np.float32) / 255.0
        rgb = visible[:, :3].astype(np.float32) * alpha[:, None]
        if PALETTE_BACKGROUND:
            rgb += (1.0 - alpha[:, None]) * PALETTE_BACKGROUND
        colors.extend(tuple(float(channel) for channel in row) for row in rgb)

    if not colors:
        logger.warning("all palette render pixels were transparent; using the black background")
        return [(float(PALETTE_BACKGROUND),) * 3]
    return colors


def _cluster(
    colors: Sequence[Tuple[float, float, float]], n_colors: int
) -> List[Tuple[float, float, float]]:
    """The same mean/KMeans++ choices as ``ObjaversePaletteDataset``."""
    from ...tokenizers.palette.kmeans import KMeans

    unique = set(colors)
    if n_colors == 1:
        mean = np.asarray(colors, dtype=np.float64).mean(axis=0)
        return [tuple(float(channel) for channel in mean)]
    if n_colors > len(unique):
        raise ValueError(
            f"the rendered mesh has only {len(unique)} unique colors, so palette level "
            f"{n_colors} cannot be constructed"
        )
    if n_colors == len(unique):
        return [tuple(float(channel) for channel in color) for color in sorted(unique)]

    # Seed KMeans locally for reproducible palettes without changing global state.
    state = random.getstate()
    try:
        random.seed(PALETTE_RENDER_SEED)
        return [
            tuple(float(channel) for channel in color)
            for color in KMeans(colors, n_colors).get_colors()
        ]
    finally:
        random.setstate(state)


def _source_signature(source: Any) -> str:
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        try:
            stat = path.stat()
            value = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
        except OSError:
            value = str(path)
    else:
        value = f"{type(source).__module__}.{type(source).__qualname__}:{id(source)}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _work_dir(source: Any, root: str | os.PathLike, kind: str) -> Path:
    source_name = (
        Path(str(source)).stem
        if isinstance(source, (str, os.PathLike))
        else type(source).__name__
    )
    digest = _source_signature(source)[:16]
    path = Path(root) / "mesh_text_labels" / f"{kind}_{source_name}_{digest}"
    path.mkdir(parents=True, exist_ok=True)
    return path
