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
"""The sequence family: captions, structured tags, palettes and bounding boxes."""

from __future__ import annotations

import re
from typing import Any, List, Mapping, Tuple

import numpy as np

from .base import Context, Decoded, _register, unique_path

#: `v0=3v1=255v2=128v3=0` — channel index and value.
_TOKEN_RE = re.compile(r"v(\d+)=(\d+)")


def decode_sequence(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """Merged text, plus the per-modality parse."""
    from ...tokenizers.text.utils import get_sentinel_to_id_mapping, merge_span_masking

    tokenizer = ctx.text_tokenizer or ctx.tokenizer
    sentinels = set(get_sentinel_to_id_mapping(tokenizer).values())
    out = Decoded(modality=modality)
    raw: List[dict] = []

    batch = entry["tensor"].shape[0]
    for index in range(batch):
        tokens = entry["tensor"][index]
        input_ids = tokens[entry["input_mask"][index] == 0].tolist()
        target_ids = tokens[entry["target_mask"][index] == 0].tolist()
        merged_ids = merge_span_masking(input_ids, target_ids, sentinel_ids=sentinels)
        merged = tokenizer.decode(merged_ids, skip_special_tokens=False)
        out.texts.append(merged)
        raw.append({
            "input": tokenizer.decode(input_ids, skip_special_tokens=False),
            "target": tokenizer.decode(target_ids, skip_special_tokens=False),
            "merged": merged,
        })
    out.raw = raw

    if modality == "palette":
        out.colours = [parse_palette(text) for text in out.texts]
        out.images = [palette_swatch(colours) for colours in out.colours]
    elif modality == "bbox":
        out.boxes = [parse_bbox(text) for text in out.texts]
        for index, box in enumerate(out.boxes):
            if box:
                out.add_file("glb", bbox_wireframe_glb(box, ctx.temp_folder, index))
    return out


# --------------------------------------------------------------------------- palette

def parse_palette(text: str) -> List[Tuple[int, int, int]]:
    """A decoded palette string -> RGB triples."""
    tokens = [(int(channel), int(value)) for channel, value in _TOKEN_RE.findall(text)]
    if not tokens:
        return []
    length_channel, _count = tokens[0]
    payload = tokens[1:]

    if length_channel == 0:
        colours: List[Tuple[int, int, int]] = []
        current: dict = {}
        for channel, value in payload:
            if channel not in (1, 2, 3):
                continue
            current[channel] = max(0, min(255, value))
            if len(current) == 3:
                colours.append((current[1], current[2], current[3]))
                current = {}
        return colours
    if length_channel == 1:
        values = [max(0, min(255, value)) for channel, value in payload if channel == 0]
        return [tuple(values[i:i + 3]) for i in range(0, len(values) - 2, 3)]
    return []


def palette_swatch(colours: List[Tuple[int, int, int]], size: int = 64):
    """A row of colour chips."""
    from PIL import Image

    if not colours:
        return Image.new("RGB", (size, size), (32, 32, 32))
    image = Image.new("RGB", (size * len(colours), size))
    for index, colour in enumerate(colours):
        image.paste(Image.new("RGB", (size, size), tuple(int(c) for c in colour)), (index * size, 0))
    return image


def palette_hexes(colours: List[Tuple[int, int, int]]) -> List[str]:
    """Convert palette colors to uppercase hexadecimal strings."""
    return ["#%02X%02X%02X" % tuple(int(c) for c in colour) for colour in colours]


# --------------------------------------------------------------------------- bbox

#: The model emits six bin indices, not coordinates.
BBOX_BINS = 1000


def parse_bbox(text: str, bins: int = BBOX_BINS) -> List[float]:
    """Six bin indices -> `[xmin, ymin, zmin, xmax, ymax, zmax]` in [-1, 1]."""
    tokens = [(int(index), int(value)) for index, value in _TOKEN_RE.findall(text)]
    if len(tokens) < 6:
        return []
    by_index = {index: value for index, value in tokens}
    indices = (
        [by_index[i] for i in range(6)]
        if all(i in by_index for i in range(6))
        else [value for _, value in tokens[:6]]
    )
    return [
        -1.0 + (2.0 * max(0, min(bins - 1, index))) / (bins - 1)
        for index in indices
    ]


def bbox_corners(box: List[float]) -> np.ndarray:
    """The eight corners of `[xmin, ymin, zmin, xmax, ymax, zmax]`, min/max normalised."""
    low = np.minimum(box[:3], box[3:])
    high = np.maximum(box[:3], box[3:])
    return np.array([
        [low[0], low[1], low[2]], [high[0], low[1], low[2]],
        [high[0], high[1], low[2]], [low[0], high[1], low[2]],
        [low[0], low[1], high[2]], [high[0], low[1], high[2]],
        [high[0], high[1], high[2]], [low[0], high[1], high[2]],
    ])


#: The twelve edges of a box, as corner-index pairs.
_BBOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def bbox_wireframe_glb(box: List[float], temp_folder: str, index: int, radius: float = 0.008) -> str:
    """A viewer-ready wireframe GLB: one cylinder per edge."""
    import trimesh

    corners = bbox_corners(box)
    parts = []
    for start_index, end_index in _BBOX_EDGES:
        cylinder = _edge_cylinder(corners[start_index], corners[end_index], radius)
        if cylinder is not None:
            parts.append(cylinder)
    scene = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
    path = unique_path(f"{temp_folder}/bbox", f"bbox_{index}", ".glb")
    scene.export(path)
    return path


def _edge_cylinder(start: np.ndarray, end: np.ndarray, radius: float):
    import trimesh

    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 1e-9:
        return None
    cylinder = trimesh.creation.cylinder(radius=radius, height=length, sections=8)
    # `cylinder` is built along +Z at the origin, so rotate it onto the edge and move it there.
    transform = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction / length)
    cylinder.apply_transform(transform)
    cylinder.apply_translation((start + end) / 2.0)
    return cylinder


_register(["text", "marvel_text", "metadata_text", "palette", "bbox"], decode_sequence)
