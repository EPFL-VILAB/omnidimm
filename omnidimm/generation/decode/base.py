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
"""The decode contract: `Decoded`, `Context`, the registry, and `decode_tokens`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping

from ...utils.env import env_flag as _env_flag
from ...utils.tensors import to_device as _to_device_impl, unwrap as _unwrap

#: modality -> decoder. Filled by the submodules at import; see `_register`.
DECODERS: Dict[str, Callable[..., "Decoded"]] = {}


@dataclass
class Decoded:
    """Decoded images, meshes, text, files, and other outputs for one modality."""

    modality: str
    #: PIL images: one per view for 2D modalities, one composite for triplane/partfield.
    images: List[Any] = field(default_factory=list)
    #: `trimesh.Trimesh` objects.
    meshes: List[Any] = field(default_factory=list)
    #: `(N, 3)` occupancy points, `(N, 6)` with RGB, or `(N, 7)` with RGB and a per-point scale.
    points: List[Any] = field(default_factory=list)
    #: Decoded strings, span-merged.
    texts: List[str] = field(default_factory=list)
    #: Palette colours, as `(r, g, b)` 0-255 triples.
    colours: List[List[tuple]] = field(default_factory=list)
    #: Bounding boxes as `[xmin, ymin, zmin, xmax, ymax, zmax]` in [-1, 1].
    boxes: List[List[float]] = field(default_factory=list)
    #: Written files by kind — `ply`, `video`, `obj`.
    files: Dict[str, List[str]] = field(default_factory=dict)
    #: The intermediate `decode_tokens` produced, for a caller that needs the tensor itself.
    raw: Any = None
    #: Set when the artifact could not be produced at full quality, with the reason.
    degraded: str = ""

    def add_file(self, kind: str, path: str) -> None:
        self.files.setdefault(kind, []).append(path)

    def summary(self) -> str:
        parts = [
            f"{len(self.images)} image(s)" if self.images else "",
            f"{len(self.meshes)} mesh(es)" if self.meshes else "",
            f"{len(self.points)} point set(s)" if self.points else "",
            f"{len(self.texts)} text(s)" if self.texts else "",
            *(f"{len(paths)} {kind}" for kind, paths in self.files.items()),
        ]
        body = ", ".join(p for p in parts if p) or "nothing"
        return f"{self.modality}: {body}" + (f"  DEGRADED — {self.degraded}" if self.degraded else "")


@dataclass
class Context:
    """What a decoder needs besides the tokens. Built by `TokenizerPool.decode_context`."""

    tokenizer: Any
    device: Any
    temp_folder: str
    modality_info: Mapping[str, Any]
    #: Views held by the entry being decoded. Only the image family uses it.
    n_views: int = 1
    #: The dataset class owning `tensor_to_image`. Only the image family uses it.
    image_dataset: Any = None
    #: Text tokenizer, for the sequence family.
    text_tokenizer: Any = None
    #: TRELLIS only: decode through the token-conditioned diffusion decoder.
    use_diffusion_decoder: bool = False


def decode(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """Decode one modality's tokens. Raises for a modality with no decoder."""
    decoder = DECODERS.get(modality)
    if decoder is None:
        raise KeyError(
            f"no decoder for {modality!r}. Registered: {sorted(DECODERS)}."
        )
    return decoder(modality, entry, ctx)


def decode_tokens(entry: Mapping[str, Any], ctx: Context) -> Dict[str, Any]:
    """Decode tokens and optional spatial centers with the modality tokenizer."""
    payload: Dict[str, Any] = {"tokens": entry["tensor"]}
    if entry.get("centers") is not None:
        payload["centers"] = entry["centers"]
    tokenizer = unwrap(ctx.tokenizer)
    if ctx.use_diffusion_decoder and hasattr(tokenizer, "decode_tokens_diffusion"):
        return {"grid": tokenizer.decode_tokens_diffusion(**_to_device(payload, ctx.device))}
    return tokenizer.decode_tokens(**_to_device(payload, ctx.device))


#: Re-exported, so a decoder author finds them here rather than in `utils/`.
unwrap = _unwrap
_to_device = _to_device_impl


def _register(modality_or_list, decoder: Callable[..., Decoded]) -> None:
    names = [modality_or_list] if isinstance(modality_or_list, str) else list(modality_or_list)
    for name in names:
        DECODERS[name] = decoder


env_flag = _env_flag


def unique_path(folder: str, stem: str, suffix: str) -> str:
    """`<folder>/<stem>_<n><suffix>`, with `n` the count of matching files already there."""
    import glob
    import os

    os.makedirs(folder, exist_ok=True)
    existing = glob.glob(os.path.join(folder, f"{stem}_*{suffix}"))
    return os.path.join(folder, f"{stem}_{len(existing)}{suffix}")
