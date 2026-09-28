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
"""Write the non-tokenized inputs used by the standalone modality codecs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
from PIL import Image


VIEW_IMAGE_MODALITIES = (
    "image_cosmos",
    "image_cosmos_448",
    "depth_cosmos",
    "normals_v2@224",
    "mask",
    "canny_edges",
    "raw_rgb_448",
)
FEATURE_MODALITIES = ("CLIP-B16-224", "DINOv2-B14-224", "DINOv2-B14-global")
LRM_MODALITIES = ("triplane", "nerf_outputs")


@dataclass
class RawPreparationContext:
    """The small context needed by the mesh labellers before a codec is loaded."""

    temp_folder: Path
    device: torch.device

    def __post_init__(self) -> None:
        self.pool = SimpleNamespace(temp_folder=str(self.temp_folder))

    def side(self, modality: str) -> int:
        """Return the fixed input grid side for a dense-grid modality."""
        sides = {"sdf_64": 64, "voxel_grid_3dvqvae": 32, "nerf_outputs": 64}
        try:
            return sides[modality]
        except KeyError:
            raise ValueError(f"{modality} is not a dense-grid modality") from None


def generate_raw_modalities(
    mesh: Path,
    out: Path,
    rendered: Any,
    *,
    uid: str,
    folder: str,
    caption: str,
    metadata: Mapping[str, str] | None,
    modalities: Sequence[str],
    device: torch.device,
    blender: str | None = None,
    lrm_views: int = 12,
    t5_model_name: str | None = None,
    t5_dtype: str | None = None,
    t5_max_length: int = 256,
) -> Dict[str, Any]:
    """Generate and persist the raw payload for each requested modality."""
    selected = set(modalities)
    root = out / "modalities"
    root.mkdir(parents=True, exist_ok=True)
    work = out / ".work"
    work.mkdir(parents=True, exist_ok=True)
    descriptors: Dict[str, Any] = {}

    from omnidimm.data.raw_shards import RawObject, _marvel_text, _metadata_text, _palette_text

    raw_object = RawObject(
        uid=uid,
        folder=folder,
        mesh_path=mesh,
        caption=caption,
        marvel_fields=dict(metadata or {}),
    )

    if "marvel_text" in selected:
        descriptors["marvel_text"] = _write_json_fields(
            root / "marvel_text" / "text.json", _marvel_text(raw_object), out
        )
    if "metadata_text" in selected:
        descriptors["metadata_text"] = _write_json_fields(
            root / "metadata_text" / "text.json", _metadata_text(raw_object), out
        )
    if "t5_embedding" in selected:
        _require_caption(caption, "t5_embedding")
        from omnidimm.data.t5_embedding import CaptionT5Encoder

        encoder = CaptionT5Encoder(
            device,
            model_name=t5_model_name,
            dtype=t5_dtype,
            max_length=t5_max_length,
            cache_dir=os.environ.get("OMNIDIMM_CACHE"),
        )
        hidden, _ = encoder.encode_one(caption)
        path = root / "t5_embedding" / "data.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, hidden.cpu().numpy().astype(np.float16))
        descriptors["t5_embedding"] = {
            "kind": "fields",
            "fields": {"data.npy": _relative(path, out)},
        }

    if "palette" in selected:
        from omnidimm.data.labelling.structured import palette_levels_from_mesh

        palettes, _ = palette_levels_from_mesh(mesh, work, binary=blender)
        descriptors["palette"] = _write_json_fields(
            root / "palette" / "text.json", _palette_text(palettes), out
        )
    if "bbox" in selected:
        from omnidimm.data.labelling.structured import bbox_from_mesh

        corners, _ = bbox_from_mesh(mesh, work, binary=blender)
        path = root / "bbox" / "text.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(" ".join(f"{value:.8f}" for value in corners), encoding="utf-8")
        descriptors["bbox"] = {"kind": "fields", "fields": {"text.txt": _relative(path, out)}}

    view_modalities = selected.intersection(VIEW_IMAGE_MODALITIES + FEATURE_MODALITIES)
    if view_modalities:
        feature_models: Dict[str, torch.nn.Module] = {}
        for modality in sorted(view_modalities):
            descriptor: Dict[str, Any] = {
                "kind": "views",
                "encoding": "features" if modality in FEATURE_MODALITIES else "image",
                "views": {},
            }
            for view in rendered.views:
                if view.rgb is None:
                    raise RuntimeError(f"view {view.view} has no RGB render")
                if modality in FEATURE_MODALITIES:
                    image = Image.open(view.rgb).convert("RGBA")
                    model_key = "DINOv2-B14" if modality.startswith("DINOv2") else modality
                    model = feature_models.get(model_key)
                    if model is None:
                        model = _load_feature_model(modality, device)
                        feature_models[model_key] = model
                    array = _extract_feature_map(image, modality, model, device)
                    path = root / modality / f"view-{view.view:04d}.npy"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, array.astype(np.float16))
                else:
                    image = _view_image(rendered, view.view, modality)
                    path = root / modality / f"view-{view.view:04d}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(path)
                descriptor["views"][str(view.view)] = _relative(path, out)
            descriptors[modality] = descriptor

    geometry_modalities = {
        "mesh_cube3d",
        "voxel_grid_3dvqvae",
        "sdf_64",
        "ulip",
        "partfield",
    }
    for modality in selected.intersection(geometry_modalities):
        from omnidimm.data.labelling import PREPARE

        context = RawPreparationContext(temp_folder=work, device=device)
        payload = PREPARE[modality](mesh, context, modality)
        key = "planes" if modality == "partfield" else next(iter(payload))
        path = root / modality / "data.npz"
        _write_npz(path, {key: payload[key]})
        descriptors[modality] = {
            "kind": "payload",
            "path": _relative(path, out),
        }

    if "trellis" in selected:
        from omnidimm.data.labelling.trellis import from_mesh

        source, _ = from_mesh(mesh, work / "trellis", device=device)
        with np.load(source) as payload:
            path = root / "trellis" / "data.npz"
            _write_npz(path, {"coords": payload["coords"], "feats": payload["feats"]})
        descriptors["trellis"] = {"kind": "payload", "path": _relative(path, out)}

    for modality in selected.intersection(LRM_MODALITIES):
        if lrm_views < 1:
            raise ValueError("lrm_views must be positive")
        views = list(rendered.views)[:lrm_views]
        if len(views) < lrm_views or any(view.rgb is None for view in views):
            raise RuntimeError(
                f"{modality} needs {lrm_views} rendered RGB views, but only "
                f"{len(views)} are available"
            )
        source = {
            "images": [_relative(view.rgb, out) for view in views],
            "poses": [view.transform_matrix.tolist() for view in views],
            "camera_angle_x": float(rendered.camera_angle_x),
        }
        path = root / modality / "source.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(source, indent=2), encoding="utf-8")
        descriptors[modality] = {
            "kind": "posed_source",
            "path": _relative(path, out),
        }

    return descriptors


def _require_caption(caption: str, modality: str) -> None:
    if not str(caption).strip():
        raise ValueError(f"--caption is required when generating {modality}")


def _relative(path: Path, root: Path) -> str:
    """Return a portable path relative to the raw bundle."""
    return path.resolve().relative_to(root.resolve()).as_posix()


def _write_json_fields(path: Path, fields: Mapping[str, Any], root: Path) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(fields), indent=2), encoding="utf-8")
    return {"kind": "fields", "fields": {path.name: _relative(path, root)}}


def _write_npz(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        arrays[key] = np.asarray(value)
    np.savez_compressed(path, **arrays)


def _view_image(rendered: Any, view: int, modality: str) -> Image.Image:
    """Read the renderer's modality-specific image convention."""
    if modality == "raw_rgb_448":
        source = rendered.view(view).rgb
        if source is None:
            raise RuntimeError(f"view {view} has no RGB render")
        return Image.open(source).convert("RGBA")
    return rendered.images(view, modalities=[modality], allow_size_mismatch=True)[modality]


def _load_feature_model(modality: str, device: torch.device) -> torch.nn.Module:
    """Load the public feature extractor, without loading an OmniDiMM codec."""
    if modality.startswith("DINOv2"):
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    elif modality == "CLIP-B16-224":
        from omnidimm.tokenizers.features.clip import clip

        model = clip.load("ViT-B/16", device="cpu", jit=False)[0].visual
    else:
        raise ValueError(f"no feature extractor is registered for {modality}")
    return model.eval().to(device)


def _extract_feature_map(
    image: Image.Image,
    modality: str,
    model: torch.nn.Module,
    device: torch.device,
) -> np.ndarray:
    """Extract one codec input feature map from an RGB render."""
    from omnidimm.tokenizers.features.data import FeaturesImageDataset

    extractor = "CLIP-B16" if modality.startswith("CLIP") else "DINOv2-B14"
    pixels = FeaturesImageDataset.image_to_feature_tensor(
        np.asarray(image), feature_extractor=extractor, image_size=224
    )
    with torch.inference_mode():
        if extractor.startswith("DINO"):
            output = model(pixels.unsqueeze(0).to(device), is_training=True)
        else:
            output = model(
                pixels.unsqueeze(0).to(device), return_final_tokens_no_cls=True
            )
    if extractor.startswith("DINO"):
        if modality == "DINOv2-B14-global":
            array = output["x_norm_clstoken"][0].reshape(-1, 1, 1)
        else:
            patches = output["x_norm_patchtokens"][0]
            side = int(round(patches.shape[0] ** 0.5))
            array = patches.transpose(0, 1).reshape(patches.shape[1], side, side)
    else:
        tokens = output[0]
        side = int(round(tokens.shape[0] ** 0.5))
        array = tokens.transpose(0, 1).reshape(tokens.shape[1], side, side)
    return array.detach().cpu().numpy()


__all__ = [
    "FEATURE_MODALITIES",
    "LRM_MODALITIES",
    "VIEW_IMAGE_MODALITIES",
    "generate_raw_modalities",
]
