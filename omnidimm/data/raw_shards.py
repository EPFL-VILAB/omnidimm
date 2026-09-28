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
"""Build aligned WebDataset shards from raw meshes and captions; modality tars share object-key order."""

from __future__ import annotations

import csv
import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import webdataset as wds
from loguru import logger
from PIL import Image

DEFAULT_T5_MAX_LENGTH = 256
DEFAULT_T5_HIDDEN_SIZE = 4096


# Modalities generated from raw meshes, captions, or the standalone T5 encoder.
RAW_MODALITIES: Tuple[str, ...] = (
    "marvel_text",
    "t5_embedding",
    "metadata_text",
    "palette",
    "bbox",
    "raw_rgb_448",
    "image_cosmos",
    "image_cosmos_448",
    "depth_cosmos",
    "normals_v2@224",
    "mask",
    "canny_edges",
    "CLIP-B16-224",
    "DINOv2-B14-224",
    "DINOv2-B14-global",
    "mesh_cube3d",
    "voxel_grid_3dvqvae",
    "sdf_64",
    "trellis",
    "triplane",
    "nerf_outputs",
    "ulip",
    "partfield",
)

VIEW_MODALITIES = (
    "image_cosmos",
    "image_cosmos_448",
    "depth_cosmos",
    "normals_v2@224",
    "mask",
    "canny_edges",
    "CLIP-B16-224",
    "DINOv2-B14-224",
    "DINOv2-B14-global",
)
WHOLE_OBJECT_MODALITIES = (
    "mesh_cube3d",
    "voxel_grid_3dvqvae",
    "sdf_64",
    "trellis",
    "triplane",
    "nerf_outputs",
    "ulip",
    "partfield",
)
DEPTH_RANGE = (1.0, 3.0)
PALETTE_LEVELS = tuple(range(1, 8))

# Fallback shapes used when no real sample exists for a modality.
DUMMY_VIEW_TOKEN_COUNTS = {
    # These are tokens per view.  The shard loader flattens the leading view dimension later.
    "image_cosmos": 196,
    "image_cosmos_448": 784,
    "depth_cosmos": 196,
    "normals_v2@224": 196,
    "mask": 196,
    "canny_edges": 196,
    "CLIP-B16-224": 196,
    "DINOv2-B14-224": 256,
    "DINOv2-B14-global": 16,
}
DUMMY_WHOLE_TOKEN_COUNTS = {
    "mesh_cube3d": 512,
    "voxel_grid_3dvqvae": 64,
    "sdf_64": 512,
    "trellis": 4096,
    "triplane": 3072,
    "nerf_outputs": 512,
    "ulip": 256,
    "partfield": 768,
}
DUMMY_CENTER_MODALITIES = {
    "image_cosmos",
    "image_cosmos_448",
    "depth_cosmos",
    "normals_v2@224",
    "mask",
    "canny_edges",
    "CLIP-B16-224",
    "DINOv2-B14-224",
    "DINOv2-B14-global",
    "voxel_grid_3dvqvae",
    "sdf_64",
    "trellis",
    "triplane",
    "nerf_outputs",
}


@dataclass(frozen=True)
class RawObject:
    """One raw Objaverse mesh and the caption used for its text labels."""

    uid: str
    folder: str
    mesh_path: Path
    caption: str
    marvel_fields: Dict[str, str] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """The public shard key, including the stable object folder."""
        return f"{self.folder}/{self.uid}"


def _zero_payload_value(value: Any, *, key: str = "") -> Any:
    """Make a zero-like value while preserving the serialization type of a shard field."""
    if isinstance(value, Image.Image):
        fill = (0, 0, 0, 0) if "A" in value.getbands() else 0
        return Image.new(value.mode, value.size, fill)
    if isinstance(value, torch.Tensor):
        return torch.zeros_like(value)
    if isinstance(value, np.ndarray):
        return np.zeros_like(value)
    if isinstance(value, dict):
        return {name: _zero_payload_value(item, key=name) for name, item in value.items()}
    if isinstance(value, str):
        return ""
    if isinstance(value, bytes):
        return b""
    if isinstance(value, (int, float, bool)):
        return type(value)()
    if isinstance(value, (list, tuple)):
        return type(value)(_zero_payload_value(item, key=key) for item in value)
    return copy.deepcopy(value)


def _canonical_dummy_payload(
    modality: str, n_views: int, *, t5_max_length: int = DEFAULT_T5_MAX_LENGTH
) -> Dict[str, Any]:
    """Return a serializable dummy payload when no real template exists for a modality."""
    if modality == "marvel_text":
        return {"text.json": {"caption": "v0=0 .", "has_marvel": "0"}}
    if modality == "t5_embedding":
        return {
            "data.npy": np.zeros(
                (t5_max_length, DEFAULT_T5_HIDDEN_SIZE), dtype=np.float16
            )
        }
    if modality == "metadata_text":
        return {"text.json": {}}
    if modality == "palette":
        return {"text.json": {f"palette_{level}": "" for level in PALETTE_LEVELS}}
    if modality == "bbox":
        return {"text.txt": "0 0 0 0 0 0"}
    if modality == "raw_rgb_448":
        return {
            "images.png": Image.new("RGBA", (448, 448), (0, 0, 0, 0)),
            "448_16.npy": np.zeros((1, 8, 28, 28), dtype=np.float32),
        }
    if modality in DUMMY_VIEW_TOKEN_COUNTS:
        token_count = DUMMY_VIEW_TOKEN_COUNTS[modality]
        payload: Dict[str, Any] = {
            "tokens.npy": np.zeros((max(1, n_views), token_count), dtype=np.int64)
        }
        if modality in DUMMY_CENTER_MODALITIES:
            center_dim = 3 if modality == "DINOv2-B14-global" else 8
            payload["centers.npy"] = np.zeros(
                (max(1, n_views), token_count, center_dim), dtype=np.float32
            )
        return payload
    if modality in DUMMY_WHOLE_TOKEN_COUNTS:
        token_count = DUMMY_WHOLE_TOKEN_COUNTS[modality]
        payload = {"tokens.npy": np.zeros(token_count, dtype=np.int64)}
        if modality in DUMMY_CENTER_MODALITIES:
            payload["centers.npy"] = np.zeros((token_count, 3), dtype=np.float32)
        return payload
    raise ValueError(f"no canonical dummy payload is defined for modality {modality!r}")


def _dummy_payload(
    modality: str,
    template: Mapping[str, Any] | None,
    n_views: int,
    *,
    t5_max_length: int = DEFAULT_T5_MAX_LENGTH,
) -> Dict[str, Any]:
    """Create a dummy from a real modality template, with safe special cases for text."""
    if modality in {"marvel_text", "t5_embedding", "metadata_text", "palette", "bbox"}:
        return _canonical_dummy_payload(modality, n_views, t5_max_length=t5_max_length)
    if template is None:
        return _canonical_dummy_payload(modality, n_views, t5_max_length=t5_max_length)
    return {
        key: _zero_payload_value(value, key=key)
        for key, value in template.items()
        if key != "is_sample.npy"
    }


class _AlignedShardWriter:
    """Write modality-separated shards with optional expected-key completion."""

    def __init__(
        self,
        dataset_root: Path,
        modalities: Sequence[str],
        maxcount: int,
        *,
        expected_keys: Sequence[str] | None,
        n_views: int,
        t5_max_length: int = DEFAULT_T5_MAX_LENGTH,
    ) -> None:
        self.modalities = tuple(modalities)
        self.expected_keys = tuple(expected_keys) if expected_keys is not None else None
        if self.expected_keys is not None and len(set(self.expected_keys)) != len(
            self.expected_keys
        ):
            raise ValueError("expected_keys must be unique")
        self.n_views = n_views
        self.t5_max_length = t5_max_length
        self.writers = {
            modality: _new_writer(dataset_root / modality, maxcount)
            for modality in self.modalities
        }
        self.templates: Dict[str, Dict[str, Any]] = {}
        self.missing_counts = {modality: 0 for modality in self.modalities}
        self.written_counts = {modality: 0 for modality in self.modalities}
        self.next_expected_index = 0
        self.seen_keys: set[str] = set()

    @property
    def presence_flags(self) -> bool:
        """Whether each written payload carries an ``is_sample`` presence flag."""
        return self.expected_keys is not None

    def write(self, key: str, labels: Mapping[str, Mapping[str, Any]]) -> None:
        """Write one object, inserting dummies only when expected-key mode is enabled."""
        if key in self.seen_keys:
            raise ValueError(f"duplicate object key while writing shards: {key}")
        self.seen_keys.add(key)
        if self.expected_keys is None:
            for modality, payload in labels.items():
                if modality in self.writers:
                    self.writers[modality].write({"__key__": key, **payload})
                    self.written_counts[modality] += 1
            return

        if self.next_expected_index >= len(self.expected_keys):
            raise ValueError(f"received unexpected object key after expected set: {key}")
        expected_key = self.expected_keys[self.next_expected_index]
        if key != expected_key:
            raise ValueError(
                f"objects must be processed in expected-key order; got {key}, "
                f"expected {expected_key}"
            )
        self._write_expected(key, labels)
        self.next_expected_index += 1

    def close(self) -> Dict[str, Dict[str, int]]:
        """Complete missing expected keys, close all tar writers, and return counts."""
        try:
            if self.expected_keys is not None:
                while self.next_expected_index < len(self.expected_keys):
                    key = self.expected_keys[self.next_expected_index]
                    self._write_expected(key, {})
                    self.next_expected_index += 1
        finally:
            for writer in self.writers.values():
                writer.close()
        return {
            "written": dict(self.written_counts),
            "missing": dict(self.missing_counts),
        }

    def _write_expected(self, key: str, labels: Mapping[str, Mapping[str, Any]]) -> None:
        """Write one payload for every selected modality in the expected-key mode."""
        for modality in self.modalities:
            payload = labels.get(modality)
            is_sample = payload is not None
            if payload is None:
                payload = _dummy_payload(
                    modality,
                    self.templates.get(modality),
                    self.n_views,
                    t5_max_length=self.t5_max_length,
                )
                self.missing_counts[modality] += 1
            elif modality not in self.templates:
                self.templates[modality] = copy.deepcopy(dict(payload))
            payload = {
                key: value for key, value in payload.items() if key != "is_sample.npy"
            }
            payload["is_sample.npy"] = np.asarray(is_sample)
            self.writers[modality].write({"__key__": key, **payload})
            self.written_counts[modality] += 1


def write_aligned_shards(
    samples: Mapping[str, Mapping[str, Mapping[str, Any]]],
    output_root: Path,
    *,
    modalities: Sequence[str] | None = None,
    expected_keys: Sequence[str] | None = None,
    n_views: int = 20,
    shard_maxcount: int = 1000,
    t5_max_length: int = DEFAULT_T5_MAX_LENGTH,
    dataset_name: str = "objaverse",
    split: str = "train",
) -> Dict[str, Any]:
    """Write pre-labelled payloads, optionally filling missing expected keys with dummies."""
    selected = _validate_modalities(modalities)
    output_root = Path(output_root)
    if not dataset_name or "/" in dataset_name or not split or "/" in split:
        raise ValueError("dataset_name and split must be non-empty path components")
    dataset_root = output_root / dataset_name / split
    dataset_root.mkdir(parents=True, exist_ok=True)
    writer = _AlignedShardWriter(
        dataset_root,
        selected,
        shard_maxcount,
        expected_keys=expected_keys,
        n_views=n_views,
        t5_max_length=t5_max_length,
    )
    if expected_keys is None:
        items: Iterable[Tuple[str, Mapping[str, Mapping[str, Any]]]] = samples.items()
    else:
        # Preserve expected-key order so missing objects receive dummies.
        items = ((key, samples.get(key, {})) for key in expected_keys)
    for key, labels in items:
        writer.write(key, labels)
    counts = writer.close()
    if expected_keys is not None:
        expected = tuple(expected_keys)
    else:
        expected = tuple(samples)
    manifest = {
        "format": "omnidimm-release-wds-v1",
        "split": split,
        "dataset_name": dataset_name,
        "n_views": n_views,
        "lrm_views": None,
        "shard_maxcount": shard_maxcount,
        "modalities": list(selected),
        "expected_keys": list(expected),
        "presence_flags": writer.presence_flags,
        "written_counts": counts["written"],
        "missing_counts": counts["missing"],
        "objects": [{"key": key} for key in expected],
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_root / "SHARDS_READY").touch()
    return manifest


def _validate_modalities(modalities: Sequence[str] | None) -> Tuple[str, ...]:
    """Validate and normalize the selected modality list."""
    selected = tuple(RAW_MODALITIES if modalities is None else modalities)
    if not selected:
        raise ValueError("at least one modality must be selected")
    unknown = sorted(set(selected) - set(RAW_MODALITIES))
    if unknown:
        raise ValueError(f"unknown modalities: {unknown}")
    if len(set(selected)) != len(selected):
        raise ValueError("modalities must be unique")
    return selected


def choose_cap3d_objects(
    count: int,
    cache: Path,
    split: str = "train",
    subset: str = "cap3d_filtered",
    uids: Sequence[str] | None = None,
    require_metadata: bool = False,
) -> Tuple[RawObject, ...]:
    """Select captioned downloadable objects, optionally in requested UID order."""
    if count < 1:
        raise ValueError(f"count must be positive, got {count}")
    if uids is not None and len(uids) != count:
        raise ValueError(f"count={count} does not match the {len(uids)} requested uids")

    from ..assets import captions as download_captions
    from ..assets import marvel_captions as download_marvel_captions
    from ..assets import mesh as download_mesh
    from .indices.object_index import objects

    caption_path = Path(download_captions(cache))
    caption_map = _read_cap3d(caption_path)
    index = {uid: (relative_path, folder) for uid, relative_path, folder in objects(split, subset)}
    requested = list(uids) if uids is not None else []
    if uids is None:
        requested = [
            uid
            for uid, relative_path, _ in objects(split, subset)
            if relative_path.startswith("hf-objaverse-v1/") and _caption_for(caption_map, uid)
        ][:count]

    marvel_map: Dict[str, Dict[str, str]] = {}
    if require_metadata:
        marvel_path = Path(download_marvel_captions(cache))
        marvel_map = _read_marvel_for_uids(marvel_path, set(requested))

    chosen: List[RawObject] = []
    missing: List[str] = []
    for uid in requested:
        record = index.get(uid)
        if record is None:
            missing.append(f"{uid}: not in {subset}/{split}")
            continue
        relative_path, folder = record
        if not relative_path.startswith("hf-objaverse-v1/"):
            continue
        caption = _caption_for(caption_map, uid)
        if not caption:
            missing.append(f"{uid}: no Cap3D caption")
            continue
        marvel_fields = marvel_map.get(uid, {})
        if require_metadata and not marvel_fields:
            missing.append(f"{uid}: no MARVEL metadata row")
            continue
        mesh_path = Path(download_mesh(uid, cache))
        chosen.append(
            RawObject(
                uid=uid,
                folder=folder,
                mesh_path=mesh_path,
                caption=caption,
                marvel_fields=marvel_fields,
            )
        )

    if missing:
        raise RuntimeError("known raw-object selection failed: " + "; ".join(missing))

    if len(chosen) != count:
        raise RuntimeError(
            f"found only {len(chosen)}/{count} train objects with Cap3D captions and v1 meshes; "
            f"caption file={caption_path}"
        )
    return tuple(chosen)


def _read_cap3d(path: Path) -> Dict[str, str]:
    """Read Cap3D despite its column-name variants."""
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        first = next(reader, None)
        if first is None:
            raise ValueError(f"Cap3D file is empty: {path}")
        first_key = first[0].strip().lower() if first else ""
        is_header = first_key in {"objaverse_id", "objaverse_uid", "uid", "id"}
        rows = reader if not is_header else reader
        if not is_header and len(first) >= 2:
            rows = iter([first, *reader])
        for row in rows:
            if len(row) < 2:
                continue
            uid, text = row[0].strip(), row[1].strip()
            if uid and text:
                out.setdefault(uid, text)
    if not out:
        raise ValueError(f"Cap3D file contained no recognizable uid/caption rows: {path}")
    return out


def _read_marvel_for_uids(path: Path, wanted: set[str]) -> Dict[str, Dict[str, str]]:
    """Read only requested rows from the public MARVEL annotation CSV."""
    if not wanted:
        return {}
    out: Dict[str, Dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = {str(name).strip().lower() for name in (reader.fieldnames or [])}
        id_field = next(
            (name for name in ("id", "objaverse_id", "objaverse_uid", "uid") if name in fieldnames),
            None,
        )
        if id_field is None:
            raise ValueError(f"MARVEL file has no UID column: {path}")
        original_id_field = next(
            name for name in (reader.fieldnames or []) if str(name).strip().lower() == id_field
        )
        for row in reader:
            uid = str(row.get(original_id_field, "")).strip()
            if uid in wanted:
                out[uid] = {
                    str(key).strip(): str(value or "").strip()
                    for key, value in row.items()
                    if key is not None and value not in (None, "")
                }
                if len(out) == len(wanted):
                    break
    return out


def _caption_for(captions: Mapping[str, str], uid: str) -> str:
    """Return a clean, bounded caption suitable for every text field in a smoke shard."""
    text = " ".join(captions.get(uid, "").split())
    return text[:2000]


def build_generation_builder(
    asset_root: Path,
    run_dir: Path,
    temp_folder: Path,
    device: torch.device,
    max_views: int,
) -> Tuple[Any, Builder, TokenizerPool]:
    """Compose the standalone tokenizer pool without instantiating the FM."""
    from ..data import labelling
    from ..generation.conditioning.build import Builder
    from ..generation.tokenizers import TokenizerPool

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate

    from ..utils.hydra import register_custom_resolvers

    register_custom_resolvers()
    conf_dir = Path(__file__).resolve().parents[1] / "conf"
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    # Keep Hydra initialized for lazy tokenizer configuration during object processing.
    if not GlobalHydra.instance().is_initialized():
        initialize_config_dir(config_dir=str(conf_dir), version_base=None).__enter__()
    cfg = compose(
        config_name="generation",
        overrides=[
            "training_config=a2a_1B",
            f"root={asset_root}",
            f"trellis_root={asset_root}",
            f"run_dir={run_dir}",
            f"min_views=1",
            f"max_views={max_views}",
            "model_pth=null",
        ],
    )
    text_tokenizer = instantiate(cfg.fourm_text_tokenizer)
    pool = TokenizerPool(
        cfg=cfg,
        device=device,
        temp_folder=str(temp_folder),
        text_tokenizer=text_tokenizer,
    )
    pool.tokenizers.max_resident = 1
    pool.datasets.max_resident = 1
    builder = Builder(cfg, pool, device, text_tokenizer.eos_id)
    labelling.register_all(builder)
    return cfg, builder, pool


def build_raw_webdataset(
    objects: Sequence[RawObject],
    output_root: Path,
    asset_root: Path,
    *,
    device: torch.device = torch.device("cuda"),
    n_views: int = 20,
    lrm_views: int = 12,
    shard_maxcount: int = 1000,
    include_trellis: bool = True,
    modalities: Sequence[str] | None = None,
    expected_keys: Sequence[str] | None = None,
    blender_render_binary: str | None = None,
    blender_binary: str | None = None,
    t5_model_name: str | None = None,
    t5_dtype: str | torch.dtype | None = None,
    t5_max_length: int = DEFAULT_T5_MAX_LENGTH,
) -> Dict[str, Any]:
    """Generate selected raw modalities and write aligned shards; ``expected_keys`` adds zero-valued records for missing labels."""
    from ..data.t5_embedding import CaptionT5Encoder

    if n_views < 1 or lrm_views < 1 or lrm_views > n_views:
        raise ValueError(f"need 1 <= lrm_views <= n_views, got {lrm_views}, {n_views}")
    if shard_maxcount < 1:
        raise ValueError(f"shard_maxcount must be positive, got {shard_maxcount}")
    objects = tuple(objects)
    if not objects and expected_keys is None:
        raise ValueError("no objects supplied")

    output_root = Path(output_root)
    ready_path = output_root / "SHARDS_READY"
    # Remove any stale completion marker before rebuilding.
    ready_path.unlink(missing_ok=True)
    dataset_root = output_root / "objaverse" / "train"
    work_root = output_root / "work"
    run_dir = output_root / "run"
    dataset_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    selected_modalities = list(_validate_modalities(modalities))
    if not include_trellis:
        selected_modalities = [
            modality for modality in selected_modalities if modality != "trellis"
        ]
    if not selected_modalities:
        raise ValueError("no modalities remain after applying the TRELLIS selection")
    if expected_keys is not None:
        expected_keys = tuple(expected_keys)
        if len(set(expected_keys)) != len(expected_keys):
            raise ValueError("expected_keys must be unique")
        objects_by_key = {raw_object.key: raw_object for raw_object in objects}
        objects = tuple(objects_by_key[key] for key in expected_keys if key in objects_by_key)
    if t5_max_length < 1:
        raise ValueError(f"t5_max_length must be positive, got {t5_max_length}")
    writer = _AlignedShardWriter(
        dataset_root,
        selected_modalities,
        shard_maxcount,
        expected_keys=expected_keys,
        n_views=n_views,
        t5_max_length=t5_max_length,
    )
    manifest: Dict[str, Any] = {
        "format": "omnidimm-release-wds-v1",
        "split": "train",
        "dataset_name": "objaverse",
        "n_views": n_views,
        "lrm_views": lrm_views,
        "shard_maxcount": shard_maxcount,
        "modalities": selected_modalities,
        "expected_keys": list(expected_keys) if expected_keys is not None else None,
        "presence_flags": writer.presence_flags,
        "untokenized_input_modalities": ["t5_embedding"]
        if "t5_embedding" in selected_modalities
        else [],
        "objects": [],
    }

    os.environ.setdefault("OMNIDIMM_TRELLIS_CACHE", str(output_root / "trellis_cache"))
    device = torch.device(device)
    try:
        builder = None
        t5_encoder = None
        if objects:
            _, builder, _ = build_generation_builder(
                asset_root=asset_root,
                run_dir=run_dir,
                temp_folder=work_root,
                device=device,
                max_views=n_views,
            )
            if "t5_embedding" in selected_modalities:
                t5_encoder = CaptionT5Encoder(
                    device,
                    model_name=t5_model_name,
                    dtype=t5_dtype,
                    max_length=t5_max_length,
                    cache_dir=asset_root,
                )
                builder.set_t5_encoder(t5_encoder)
        for index, raw_object in enumerate(objects):
            logger.info(
                f"[raw-shards] object {index + 1}/{len(objects)} {raw_object.uid} "
                f"({raw_object.mesh_path.name})"
            )
            object_work = work_root / raw_object.uid
            if builder is None:
                raise RuntimeError("internal error: raw objects require a generation builder")
            labels, label_errors = _label_object(
                raw_object,
                builder,
                object_work,
                n_views=n_views,
                lrm_views=lrm_views,
                include_trellis=include_trellis,
                modalities=selected_modalities,
                allow_missing=expected_keys is not None,
                blender_render_binary=blender_render_binary,
                blender_binary=blender_binary,
            )
            writer.write(raw_object.key, labels)
            manifest["objects"].append(
                {
                    "uid": raw_object.uid,
                    "folder": raw_object.folder,
                    "key": raw_object.key,
                    "mesh_path": str(raw_object.mesh_path),
                    "caption": raw_object.caption,
                    "missing_modalities": sorted(label_errors),
                }
            )
            _release_cuda()
    finally:
        counts = writer.close()

    manifest["written_counts"] = counts["written"]
    manifest["missing_counts"] = counts["missing"]
    if expected_keys is not None:
        present_keys = {raw_object.key for raw_object in objects}
        manifest["dummy_only_keys"] = [key for key in expected_keys if key not in present_keys]
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ready_path.touch()
    logger.success(
        f"[raw-shards] wrote {len(expected_keys) if expected_keys is not None else len(objects)} "
        f"expected objects x {len(selected_modalities)} modalities under {dataset_root}"
    )
    return manifest


def _new_writer(modality_dir: Path, maxcount: int) -> Any:
    modality_dir.mkdir(parents=True, exist_ok=True)
    return wds.ShardWriter(str(modality_dir / "shard-%05d.tar"), maxcount=maxcount, verbose=0)


def _label_object(
    raw_object: RawObject,
    builder: Builder,
    work_dir: Path,
    *,
    n_views: int,
    lrm_views: int,
    include_trellis: bool,
    modalities: Sequence[str],
    allow_missing: bool,
    blender_render_binary: str | None,
    blender_binary: str | None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Label selected modalities, sharing one render set across image and LRM routes."""
    from ..core.address import Addr
    from ..data.labelling import renders
    from ..data.labelling.structured import bbox_from_mesh, palette_levels_from_mesh

    work_dir.mkdir(parents=True, exist_ok=True)
    selected = set(modalities)
    labels: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}

    def attempt(modality: str, fn: Any) -> None:
        """Run one label route, optionally converting an unavailable route into a dummy later."""
        try:
            labels[modality] = fn()
        except Exception as exc:
            if not allow_missing:
                raise
            errors[modality] = f"{type(exc).__name__}: {exc}"
            logger.warning(
                f"[raw-shards] {raw_object.uid}: omitting unavailable {modality}; "
                f"expected-key mode will write a dummy ({errors[modality]})"
            )

    render_modalities = selected.intersection(
        {"raw_rgb_448", *VIEW_MODALITIES, "triplane", "nerf_outputs"}
    )
    render_set: Any | None = None
    render_error: Exception | None = None

    def get_render_set() -> Any:
        """Render once on demand, retaining a failure for each dependent modality."""
        nonlocal render_set, render_error
        if render_set is None and render_error is None:
            try:
                render_set = renders.render_views(
                    raw_object.mesh_path,
                    work_dir / "renders",
                    n_views=n_views,
                    resolution=renders.source_render_size(),
                    rgb_only=False,
                    binary=blender_render_binary,
                    cam_sample_mode="random",
                    seed=0,
                )
                if len(render_set.views) != n_views or not render_set.has_passes:
                    raise RuntimeError(
                        f"expected {n_views} full Blender views, got {len(render_set.views)} "
                        f"(all passes={render_set.has_passes})"
                    )
            except Exception as exc:
                render_error = exc
        if render_error is not None:
            raise RuntimeError(f"render set unavailable: {render_error}") from render_error
        return render_set

    if render_modalities:
        # Probe shared renders once so dependent routes reuse one failure.
        try:
            get_render_set()
        except Exception:
            pass

    if "marvel_text" in selected:
        attempt("marvel_text", lambda: {"text.json": _marvel_text(raw_object)})
    if "t5_embedding" in selected:
        def label_t5() -> Dict[str, Any]:
            condition = builder.from_text(Addr("t5_embedding"), raw_object.caption)
            tensor = condition.entries["t5_embedding"]["tensor"][0]
            return {
                "data.npy": tensor.detach().cpu().numpy().astype(np.float16),
                # Mark this real subset sample; the writer sets presence flags in key-completion mode.
                "is_sample.npy": np.asarray(True),
            }

        attempt("t5_embedding", label_t5)
    if "metadata_text" in selected:
        attempt(
            "metadata_text",
            lambda: {"text.json": _metadata_text(raw_object), "is_sample.npy": np.asarray(True)},
        )
    if "palette" in selected:
        def label_palette() -> Dict[str, Any]:
            palettes, palette_dir = palette_levels_from_mesh(
                raw_object.mesh_path,
                work_dir,
                levels=PALETTE_LEVELS,
                binary=blender_render_binary,
            )
            logger.info(f"[raw-shards] {raw_object.uid}: palette renders={palette_dir}")
            return {"text.json": _palette_text(palettes)}

        attempt("palette", label_palette)
    if "bbox" in selected:
        def label_bbox() -> Dict[str, Any]:
            corners, bbox_file = bbox_from_mesh(
                raw_object.mesh_path,
                work_dir,
                binary=blender_binary,
            )
            logger.info(f"[raw-shards] {raw_object.uid}: bbox={bbox_file}")
            return {"text.txt": " ".join(f"{value:.8f}" for value in corners)}

        attempt("bbox", label_bbox)

    if "raw_rgb_448" in selected:
        attempt("raw_rgb_448", lambda: _label_raw_rgb(builder, get_render_set()))
    for modality in VIEW_MODALITIES:
        if modality in selected:
            attempt(
                modality,
                lambda modality=modality: _label_view_modality(
                    builder, get_render_set(), modality, n_views
                ),
            )

    for modality in ("triplane", "nerf_outputs"):
        if modality in selected:
            def label_lrm(modality=modality) -> Dict[str, Any]:
                current_render_set = get_render_set()
                lrm_source = {
                    "images": [
                        str(current_render_set.view(view).rgb) for view in range(lrm_views)
                    ],
                    "poses": [current_render_set.poses[view] for view in range(lrm_views)],
                    "camera_angle_x": current_render_set.camera_angle_x,
                }
                return _label_whole(builder, lrm_source, modality)

            attempt(modality, label_lrm)

    for modality in ("mesh_cube3d", "voxel_grid_3dvqvae", "sdf_64", "ulip", "partfield"):
        if modality in selected:
            attempt(
                modality,
                lambda modality=modality: _label_whole(builder, raw_object.mesh_path, modality),
            )
    if include_trellis and "trellis" in selected:
        def label_trellis() -> Dict[str, Any]:
            payload = _label_whole(builder, raw_object.mesh_path, "trellis")
            # Mark TRELLIS as present for the subset-modality loader.
            payload["is_sample.npy"] = np.asarray(True)
            return payload

        attempt("trellis", label_trellis)

    return labels, errors


def _marvel_text(raw_object: RawObject) -> Dict[str, str]:
    """Build the public MARVEL text schema from Cap3D and optional MARVEL rows."""
    fields = raw_object.marvel_fields or {}
    output = {"caption": _text_value(raw_object.caption, 0)}
    for level in range(1, 6):
        output[f"marvel_level_{level}"] = _text_value(
            fields.get(f"marvel_level_{level}", "."), level
        )
    output["has_marvel"] = "1" if fields else "0"
    return output


def _metadata_text(raw_object: RawObject) -> Dict[str, str]:
    """Build metadata fields using the same MARVEL annotation parsing as tokenization."""
    fields = raw_object.marvel_fields or {}
    output: Dict[str, str] = {}
    if fields:
        if fields.get("filtered_name"):
            output["human_name"] = fields["filtered_name"]
        if fields.get("filtered_tags"):
            output["human_tags"] = " ".join(fields["filtered_tags"].split("|"))
        if fields.get("filtered_description"):
            output["human_description"] = fields["filtered_description"]

        dense = fields.get("marvel_dense_description", "")
        markers = (
            ("name_and_components", ("Name and Components", "Name:")),
            ("shape_and_geometry", ("Shape and Geometry",)),
            ("texture_and_materials", ("Texture and Materials", "Textures and Materials")),
            ("colors", ("Colors",)),
            ("contextual_environment", ("Contextual Environment",)),
        )
        remainder = dense
        current = None
        while current is None and remainder:
            found = [
                (remainder.find(marker), key, marker)
                for key, options in markers
                for marker in options
            ]
            found = [(index, key, marker) for index, key, marker in found if index >= 0]
            if not found:
                break
            index, current, marker = min(found, key=lambda item: item[0])
            remainder = remainder[index + len(marker) :]
        while current is not None:
            found = [
                (remainder.find(marker), key, marker)
                for key, options in markers
                for marker in options
            ]
            found = [(index, key, marker) for index, key, marker in found if index >= 0]
            if not found:
                output[current] = remainder
                break
            index, next_key, marker = min(found, key=lambda item: item[0])
            output[current] = remainder[:index]
            current, remainder = next_key, remainder[index + len(marker) :]

    if not output:
        output["human_description"] = raw_object.caption
    return {
        key: _text_value(value, index)
        for index, (key, value) in enumerate(
            (
                ("human_name", output.get("human_name", "")),
                ("human_tags", output.get("human_tags", "")),
                ("human_description", output.get("human_description", "")),
                ("name_and_components", output.get("name_and_components", "")),
                ("shape_and_geometry", output.get("shape_and_geometry", "")),
                ("texture_and_materials", output.get("texture_and_materials", "")),
                ("colors", output.get("colors", "")),
                ("contextual_environment", output.get("contextual_environment", "")),
            )
        )
        if str(value).strip()
    }


def _text_value(value: str, index: int) -> str:
    """Normalize one annotation field to the ``v0=<type>`` text format."""
    text = " ".join(str(value).split()).strip().strip("\"'").lower()
    if not text:
        text = "."
    if text[-1] != ".":
        text += "."
    return f"v0={index} {text}"


def _palette_text(palettes: Mapping[int, Sequence[Sequence[int]]]) -> Dict[str, str]:
    from ..tokenizers.palette.data import convert_palettes_to_string

    return {
        f"palette_{level}": (
            ""
            if not colors
            else convert_palettes_to_string(
                list(np.asarray(colors, dtype=np.int64).reshape(-1)),
                color_encoding="alternative",
            )
        )
        for level, colors in sorted(palettes.items())
    }


def _label_raw_rgb(builder: Builder, render_set: Any) -> Dict[str, Any]:
    """Store the original RGBA render and exact camera-ray centers for raw_rgb_448."""
    from ..core.address import Addr
    from ..generation.camera import GTPose

    view = render_set.view(0)
    if view.rgb is None:
        raise RuntimeError("raw_rgb_448 view 0 has no RGB render")
    with Image.open(view.rgb) as image:
        rgba = image.convert("RGBA").copy()
    condition = builder.from_raw(
        rgba,
        Addr("raw_rgb_448", view=0),
        cameras=GTPose({0: view.transform_matrix}),
        camera_angle_x=render_set.camera_angle_x,
    )
    entry = condition.entries["raw_rgb_448_view_0"]
    centers = entry.get("centers")
    if centers is None:
        raise RuntimeError("raw_rgb_448 did not produce camera centers")
    flat = centers[0].detach().cpu().numpy().astype(np.float32)
    side = int(round(flat.shape[0] ** 0.5))
    if side * side != flat.shape[0]:
        raise ValueError(f"raw_rgb_448 centers are not a square patch grid: {flat.shape}")
    # multi_image_mask consumes centers in spatial form (views, dimensions, height, width),
    # unlike the flat centers used by the tokenized multi-view image modalities.
    spatial = flat.T.reshape(flat.shape[1], side, side)[None]
    return {
        "images.png": rgba,
        "448_16.npy": spatial,
    }


def _label_view_modality(
    builder: Builder,
    render_set: Any,
    modality: str,
    n_views: int,
) -> Dict[str, Any]:
    """Tokenize a Blender pass at every view as public (V, tokens_per_view) arrays."""
    from ..core.address import Addr
    from ..generation.camera import GTPose

    tokens: List[torch.Tensor] = []
    centers: List[torch.Tensor] = []
    camera_spec = GTPose(render_set.poses)
    for view_index in range(n_views):
        image = render_set.images(
            view_index,
            modalities=[modality],
            depth_range=DEPTH_RANGE,
        )[modality]
        condition = builder.from_raw(
            image,
            Addr(modality, view=view_index),
            cameras=camera_spec,
            camera_angle_x=render_set.camera_angle_x,
        )
        entry = condition.entries[f"{modality}_view_{view_index}"]
        token = entry["tensor"].detach().cpu()
        if token.ndim != 2 or token.shape[0] != 1:
            raise ValueError(
                f"{modality} view {view_index} returned token shape {tuple(token.shape)}"
            )
        tokens.append(token[0])
        entry_centers = entry.get("centers")
        if entry_centers is None:
            raise ValueError(f"{modality} view {view_index} returned no centers")
        centers.append(entry_centers[0].detach().cpu())

    token_array = torch.stack(tokens).numpy().astype(np.int64)
    center_array = torch.stack(centers).numpy().astype(np.float32)
    logger.info(
        f"[raw-shards] {modality}: {token_array.shape[0]} views x "
        f"{token_array.shape[1]} tokens"
    )
    return {"tokens.npy": token_array, "centers.npy": center_array}


def _label_whole(builder: Builder, source: Any, modality: str) -> Dict[str, Any]:
    """Run a whole-object labeller and retain its token/center arrays."""
    from ..core.address import Addr

    condition = builder.from_raw(source, Addr(modality))
    entry = condition.entries[modality]
    tokens = entry["tensor"].detach().cpu().numpy().astype(np.int64).reshape(-1)
    payload: Dict[str, Any] = {"tokens.npy": tokens}
    if entry.get("centers") is not None:
        centers = entry["centers"].detach().cpu().numpy().astype(np.float32)
        payload["centers.npy"] = centers.reshape(-1, centers.shape[-1])
    logger.info(
        f"[raw-shards] {modality}: {tokens.shape[0]} tokens"
        + (f", centers={payload['centers.npy'].shape}" if "centers.npy" in payload else "")
    )
    return payload


def _release_cuda() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = [
    "RAW_MODALITIES",
    "RawObject",
    "build_generation_builder",
    "build_raw_webdataset",
    "choose_cap3d_objects",
    "write_aligned_shards",
]
