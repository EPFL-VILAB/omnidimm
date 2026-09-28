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
"""Encode one raw input into a shard-ready sample for a selected modality."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from omnidimm.data.raw_shards import RAW_MODALITIES


TOKEN_MODALITIES = RAW_MODALITIES


def parser() -> argparse.ArgumentParser:
    """Create the per-modality tokenization command-line parser."""
    command = argparse.ArgumentParser(
        description=(
            "Encode a mesh, rendered view, raw image, caption, or raw-data manifest. "
            "The output directory contains sample.json and the arrays that build_webdataset.py "
            "reads."
        )
    )
    command.add_argument("--modality", required=True, choices=TOKEN_MODALITIES)
    command.add_argument(
        "--input",
        type=Path,
        required=True,
        help="mesh, image, caption text file, raw-data manifest, or raw-data directory",
    )
    command.add_argument("--out", type=Path, required=True, help="sample output directory")
    command.add_argument(
        "--root",
        type=Path,
        default=None,
        help="asset/tokenizer root (default: OMNIDIMM_ROOT, OMNIDIMM_CACHE, or ~/.cache/omnidimm)",
    )
    command.add_argument(
        "--uid", default=None, help="object UID (default: input stem or manifest UID)"
    )
    command.add_argument(
        "--folder", default=None, help="object-key folder (default: manifest folder or local)"
    )
    command.add_argument("--caption", default=None, help="caption for text and T5 modalities")
    command.add_argument(
        "--view", type=int, default=0, help="render/view index for image modalities"
    )
    command.add_argument(
        "--device", default=None, help="torch device; defaults to CUDA when available"
    )
    command.add_argument(
        "--blender",
        default=os.environ.get("OMNIDIMM_BLENDER_BIN"),
        help="Blender 5 binary for mesh preprocessing such as bbox/palette routes",
    )
    command.add_argument(
        "--camera-angle-x",
        type=float,
        default=None,
        help="camera angle for a direct image input; manifests carry this automatically",
    )
    return command


def _load_raw_manifest(path: Path) -> tuple[dict[str, Any], Path] | None:
    """Read a data-generation manifest, returning it and its directory."""
    if path.is_dir():
        path = path / "raw_data.json"
    if path.suffix.lower() != ".json":
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("format") not in {
        "omnidimm-raw-data-v1",
        "omnidimm-raw-data-v2",
    }:
        return None
    return payload, path.parent


def _raw_descriptor(
    manifest: Mapping[str, Any], root: Path, modality: str, view: int
) -> tuple[Mapping[str, Any], Path | None] | None:
    """Find the generated raw payload for one modality and, when needed, one view."""
    raw_modalities = manifest.get("raw_modalities")
    if not isinstance(raw_modalities, Mapping) or modality not in raw_modalities:
        return None
    descriptor = raw_modalities[modality]
    if not isinstance(descriptor, Mapping):
        raise ValueError(f"raw modality descriptor for {modality!r} is not an object")
    if descriptor.get("kind") == "views":
        views = descriptor.get("views")
        if not isinstance(views, Mapping):
            raise ValueError(f"raw modality descriptor for {modality!r} has no views")
        value = views.get(str(view))
        if value is None:
            raise FileNotFoundError(f"raw modality {modality!r} has no generated view {view}")
        return descriptor, _resolve_manifest_path(root, str(value))
    value = descriptor.get("path")
    if value is not None:
        return descriptor, _resolve_manifest_path(root, str(value))
    return descriptor, None


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_raw_source(
    descriptor: Mapping[str, Any], path: Path | None, root: Path
) -> Any:
    """Load a generated payload in the representation accepted by the builder."""
    kind = descriptor.get("kind")
    if kind == "views":
        if path is None:
            raise ValueError("raw view descriptor has no path")
        if descriptor.get("encoding") == "features":
            return {"features": np.load(path, allow_pickle=False)}
        from PIL import Image

        return Image.open(path).copy()
    if path is None:
        raise ValueError(f"raw modality descriptor has no path: {descriptor}")
    if kind == "posed_source":
        payload = _load_json(path)
        if not isinstance(payload, dict):
            raise ValueError(f"posed raw source must be a JSON object: {path}")
        images = []
        for image in payload.get("images", []):
            image_path = Path(str(image))
            if not image_path.is_absolute():
                image_path = root / image_path
            images.append(str(image_path.resolve()))
        payload["images"] = images
        return payload
    return path


def _copy_raw_fields(out: Path, descriptor: Mapping[str, Any], root: Path) -> dict[str, str]:
    """Copy a data-only text/T5 payload into the token-sample directory."""
    fields = descriptor.get("fields")
    if not isinstance(fields, Mapping):
        raise ValueError("raw field descriptor has no fields mapping")
    copied: dict[str, str] = {}
    for name, value in fields.items():
        source = _resolve_manifest_path(root, str(value))
        if source is None or not source.is_file():
            raise FileNotFoundError(f"raw modality field does not exist: {source}")
        target = out / str(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[str(name)] = str(name)
    return copied


def _resolve_manifest_path(root: Path, value: str | None) -> Path | None:
    """Resolve an optional path stored relative to a raw-data manifest."""
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def _image_source(
    manifest: Mapping[str, Any], root: Path, view_index: int, modality: str
) -> tuple[Any, Any, float | None]:
    """Return a rendered PIL input, its camera, and the render field of view."""
    from omnidimm.generation.camera import GTPose
    from omnidimm.data.labelling.renders import read_render_set

    render_root = _resolve_manifest_path(root, str(manifest.get("render_root", "."))) or root
    rendered = read_render_set(render_root)
    view = rendered.view(view_index)
    image = rendered.images(view_index, modalities=[modality], allow_size_mismatch=True)[modality]
    return image, GTPose({view_index: view.transform_matrix}), rendered.camera_angle_x


def _manifest_camera(manifest: Mapping[str, Any], view_index: int) -> Any:
    """Build a camera spec from the transform stored beside a generated raw view."""
    from omnidimm.generation.camera import GTPose

    for view in manifest.get("views", []):
        if int(view.get("view", -1)) == view_index:
            return GTPose({view_index: np.asarray(view["transform_matrix"], dtype=np.float32)})
    raise KeyError(f"raw-data manifest has no camera for view {view_index}")


def _posed_source(manifest: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Return the multi-view source expected by the LRM-based tokenizers."""
    from omnidimm.data.labelling.renders import read_render_set

    render_root = _resolve_manifest_path(root, str(manifest.get("render_root", "."))) or root
    rendered = read_render_set(render_root)
    return {
        "images": [str(view.rgb) for view in rendered.views if view.rgb is not None],
        "poses": [view.transform_matrix for view in rendered.views],
        "camera_angle_x": rendered.camera_angle_x,
    }


def _entry(condition: Any, modality: str, view: int) -> Mapping[str, Any]:
    """Get the one condition entry produced for a modality."""
    key = f"{modality}_view_{view}" if modality in {
        "image_cosmos", "image_cosmos_448", "depth_cosmos", "normals_v2@224", "mask",
        "canny_edges", "CLIP-B16-224", "DINOv2-B14-224", "DINOv2-B14-global", "raw_rgb_448",
    } else modality
    try:
        return condition.entries[key]
    except KeyError:
        if len(condition.entries) == 1:
            return next(iter(condition.entries.values()))
        raise KeyError(f"no {key!r} in condition entries {sorted(condition.entries)}") from None


def _save_payload(
    out: Path,
    modality: str,
    condition: Any,
    source: Any,
    view: int,
    caption: str | None,
) -> dict[str, str]:
    """Save a condition entry using the field names expected by the shard loader."""
    import torch

    entry = _entry(condition, modality, view)
    files: dict[str, str] = {}

    if modality == "marvel_text":
        text = " ".join((caption or str(source)).split())
        (out / "text.json").write_text(
            json.dumps({"caption": f"v0=0 {text.rstrip('.')}.", "has_marvel": "0"}),
            encoding="utf-8",
        )
        files["text.json"] = "text.json"
        return files

    tensor = entry["tensor"]
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(tensor)
    array = tensor.detach().cpu().numpy()
    if modality == "t5_embedding":
        np.save(
            out / "data.npy",
            np.asarray(array[0] if array.ndim > 2 else array, dtype=np.float16),
        )
        files["data.npy"] = "data.npy"
    elif modality == "raw_rgb_448":
        from PIL import Image

        image = (
            source.convert("RGBA")
            if hasattr(source, "convert")
            else Image.open(source).convert("RGBA")
        )
        image.save(out / "images.png")
        files["images.png"] = "images.png"
        centers = entry.get("centers")
        if centers is None:
            raise ValueError("raw_rgb_448 did not produce patch centres")
        center_array = centers.detach().cpu().numpy()[0]
        side = int(round(center_array.shape[0] ** 0.5))
        if side * side != center_array.shape[0]:
            raise ValueError(f"raw_rgb_448 centres are not a square grid: {center_array.shape}")
        np.save(out / "448_16.npy", center_array.T.reshape(center_array.shape[1], side, side))
        files["448_16.npy"] = "448_16.npy"
    else:
        np.save(
            out / "tokens.npy",
            np.asarray(array[0] if array.ndim > 1 else array, dtype=np.int64),
        )
        files["tokens.npy"] = "tokens.npy"
        centers = entry.get("centers")
        if centers is not None:
            center_array = centers.detach().cpu().numpy()
            np.save(out / "centers.npy", center_array[0] if center_array.ndim > 2 else center_array)
            files["centers.npy"] = "centers.npy"
    return files


def main(argv: Sequence[str] | None = None) -> int:
    """Encode one input and write a ``sample.json`` descriptor."""
    args = parser().parse_args(argv)
    input_path = args.input.expanduser().resolve()
    manifest_record = _load_raw_manifest(input_path)
    manifest, manifest_root = manifest_record or ({}, input_path.parent)

    if manifest_record:
        mesh = _resolve_manifest_path(manifest_root, manifest.get("mesh"))
        source_path = mesh or input_path
        uid = args.uid or str(manifest.get("uid") or input_path.stem)
        folder = args.folder or str(manifest.get("folder") or "local")
        caption = args.caption if args.caption is not None else manifest.get("caption")
    else:
        source_path = input_path
        uid = args.uid or input_path.stem
        folder = args.folder or "local"
        caption = args.caption

    raw_descriptor = (
        _raw_descriptor(manifest, manifest_root, args.modality, args.view)
        if manifest_record
        else None
    )
    if (
        not source_path.exists()
        and raw_descriptor is None
        and args.modality not in {"marvel_text", "t5_embedding"}
    ):
        raise FileNotFoundError(f"input does not exist: {source_path}")
    if not uid or "/" in uid or not folder or "/" in folder:
        raise ValueError("--uid and --folder must be non-empty path components")
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    # Text and T5 fields are already in the shard format. Do not load a tokenizer just to copy
    # them; this is the main reason the data-only bundle is useful for large preprocessing jobs.
    if raw_descriptor is not None and raw_descriptor[0].get("kind") == "fields":
        files = _copy_raw_fields(out, raw_descriptor[0], manifest_root)
        descriptor = {
            "format": "omnidimm-token-sample-v1",
            "key": f"{folder}/{uid}",
            "modalities": {args.modality: files},
        }
        (out / "sample.json").write_text(json.dumps(descriptor, indent=2), encoding="utf-8")
        print(f"wrote {out / 'sample.json'} from raw data")
        return 0

    import torch

    from omnidimm.core.address import Addr
    from omnidimm.data.raw_shards import build_generation_builder
    from omnidimm.generation.camera import GTPose, PoseFree, Rig

    root = args.root or Path(
        os.environ.get("OMNIDIMM_ROOT")
        or os.environ.get("OMNIDIMM_CACHE")
        or Path.home() / ".cache" / "omnidimm"
    )
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest_views = len(manifest.get("views", [])) if manifest_record else 0
    _, builder, _ = build_generation_builder(
        asset_root=root,
        run_dir=out / "run",
        temp_folder=out / "work",
        device=device,
        max_views=max(1, args.view + 1, manifest_views),
    )

    modality = args.modality
    if modality in {"marvel_text", "t5_embedding"}:
        if not caption:
            if modality == "marvel_text" and input_path.is_file() and not manifest_record:
                caption = input_path.read_text(encoding="utf-8").strip()
            else:
                raise ValueError(f"--caption is required for {modality}")
        condition = builder.from_raw(caption, Addr(modality))
        source = caption
    elif modality in {"triplane", "nerf_outputs"}:
        if not manifest_record and raw_descriptor is None:
            raise ValueError(f"{modality} requires a raw_data.json manifest with rendered views")
        source = (
            _load_raw_source(raw_descriptor[0], raw_descriptor[1], manifest_root)
            if raw_descriptor is not None
            else _posed_source(manifest, manifest_root)
        )
        condition = builder.from_raw(source, Addr(modality))
    elif modality in {
        "image_cosmos", "image_cosmos_448", "depth_cosmos", "normals_v2@224", "mask",
        "canny_edges", "CLIP-B16-224", "DINOv2-B14-224", "DINOv2-B14-global", "raw_rgb_448",
    }:
        if raw_descriptor is not None:
            source = _load_raw_source(raw_descriptor[0], raw_descriptor[1], manifest_root)
            cameras = _manifest_camera(manifest, args.view)
            camera_angle_x = float(manifest["camera_angle_x"])
        elif manifest_record:
            source, cameras, camera_angle_x = _image_source(
                manifest, manifest_root, args.view, modality
            )
        else:
            from PIL import Image

            source = Image.open(source_path).convert("RGBA")
            cameras = PoseFree(1) if modality == "raw_rgb_448" else Rig(1)
            camera_angle_x = args.camera_angle_x
        condition = builder.from_raw(
            source,
            Addr(modality, view=args.view),
            cameras=cameras,
            camera_angle_x=camera_angle_x,
        )
    else:
        source = (
            _load_raw_source(raw_descriptor[0], raw_descriptor[1], manifest_root)
            if raw_descriptor is not None
            else source_path
        )
        condition = builder.from_raw(source, Addr(modality), binary=args.blender)

    files = _save_payload(out, modality, condition, source, args.view, caption)
    descriptor = {
        "format": "omnidimm-token-sample-v1",
        "key": f"{folder}/{uid}",
        "modalities": {modality: files},
    }
    (out / "sample.json").write_text(json.dumps(descriptor, indent=2), encoding="utf-8")
    print(f"wrote {out / 'sample.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
