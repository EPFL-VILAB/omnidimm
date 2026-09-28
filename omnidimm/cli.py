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
"""User-facing commands for building WebDatasets from raw meshes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import torch
from loguru import logger

from .data.raw_shards import (
    RAW_MODALITIES,
    RawObject,
    build_raw_webdataset,
    choose_cap3d_objects,
)


def build_webdataset_parser() -> argparse.ArgumentParser:
    """Create the parser shared by the console command and checkout script."""
    parser = argparse.ArgumentParser(
        prog="omnidimm-build-webdataset",
        description=(
            "Build a complete aligned OmniDiMM WebDataset from Objaverse IDs or local mesh files. "
            "All view renders and tokenizer outputs are produced on the target machine."
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="empty output dataset directory")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("OMNIDIMM_CACHE", Path.home() / ".cache" / "omnidimm")),
        help="HF/checkpoint/mesh cache (default: OMNIDIMM_CACHE)",
    )

    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--objaverse-ids",
        "--uids",
        dest="uids",
        nargs="+",
        help="Objaverse-v1 IDs, in output order",
    )
    source.add_argument(
        "--objaverse-ids-file",
        "--uids-file",
        dest="uids_file",
        type=Path,
        help="newline-delimited Objaverse IDs; comments and blank lines are ignored",
    )
    source.add_argument(
        "--mesh-files",
        nargs="+",
        type=Path,
        help="local mesh files already present on the machine running this command",
    )
    source.add_argument(
        "--mesh-list-file",
        type=Path,
        help="newline-delimited local mesh paths; paths are relative to this file",
    )
    source.add_argument(
        "--mesh-manifest",
        type=Path,
        help=(
            "JSON/JSONL mesh manifest with path, optional uid/folder/caption, and optional "
            "marvel_fields"
        ),
    )

    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="number of indexed objects when no explicit source is supplied (default: 10)",
    )
    parser.add_argument("--split", default="train", help="Objaverse object-index split")
    parser.add_argument("--subset", default="cap3d_filtered", help="Objaverse object-index subset")
    parser.add_argument(
        "--require-metadata",
        action="store_true",
        help="require a MARVEL annotation row for every Objaverse ID",
    )
    parser.add_argument(
        "--captions-file",
        type=Path,
        help="line-aligned captions for --mesh-files or --mesh-list-file",
    )
    parser.add_argument(
        "--caption",
        default=None,
        help="caption applied to every local mesh when no per-mesh caption is supplied",
    )
    parser.add_argument(
        "--mesh-folder",
        default="local",
        help="WebDataset key folder for local meshes (default: local)",
    )
    parser.add_argument("--n-views", type=int, default=20, help="views for every view modality")
    parser.add_argument("--lrm-views", type=int, default=12, help="views passed to the LRM")
    parser.add_argument(
        "--shard-maxcount",
        type=int,
        default=1000,
        help="samples per modality tar shard (default: 1000)",
    )
    parser.add_argument(
        "--skip-trellis",
        action="store_true",
        help="skip TRELLIS for a partial/faster smoke run; full datasets include it by default",
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=RAW_MODALITIES,
        default=None,
        help="modalities to generate/write (default: all, including T5 caption embeddings)",
    )
    parser.add_argument(
        "--t5-model-name",
        default=os.environ.get("OMNIDIMM_T5_MODEL_NAME"),
        help="T5 encoder checkpoint for t5_embedding (default: google/t5-v1_1-xxl)",
    )
    parser.add_argument(
        "--t5-dtype",
        default=os.environ.get("OMNIDIMM_T5_DTYPE"),
        help="T5 load dtype, e.g. bfloat16 or float32 (default: bfloat16)",
    )
    parser.add_argument(
        "--t5-max-length",
        type=int,
        default=256,
        help="padded T5 sequence length written to t5_embedding.data (default: 256)",
    )
    parser.add_argument(
        "--expected-uids-file",
        "--expected-objects-file",
        dest="expected_objects_file",
        type=Path,
        help=(
            "newline-delimited expected UIDs or folder/UID keys; enables aligned dummy insertion "
            "for selected modalities that have no label for an expected object"
        ),
    )
    parser.add_argument(
        "--device", default=None, help="torch device; defaults to CUDA when present"
    )
    parser.add_argument(
        "--blender-render",
        default=os.environ.get("OMNIDIMM_BLENDER_RENDER_BIN"),
        help="Blender 4 binary for RGB/depth/normal/alpha renders",
    )
    parser.add_argument(
        "--blender",
        default=os.environ.get("OMNIDIMM_BLENDER_BIN"),
        help="Blender 5 binary for normalized bbox and TRELLIS preprocessing",
    )
    return parser


def build_webdataset_main(argv: Sequence[str] | None = None) -> None:
    """Build an aligned raw-mesh WebDataset from the command line."""
    args = build_webdataset_parser().parse_args(argv)
    _ensure_empty_output(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMNIDIMM_CACHE", str(args.cache))
    os.environ.setdefault("OMNIDIMM_ROOT", str(args.cache))
    # Export Blender paths so one CLI invocation is self-contained.
    if args.blender_render:
        os.environ["OMNIDIMM_BLENDER_RENDER_BIN"] = str(args.blender_render)
    if args.blender:
        os.environ["OMNIDIMM_BLENDER_BIN"] = str(args.blender)

    objects, source_name = _select_objects(args)
    modalities = _resolve_modalities(args)
    expected_keys = _resolve_expected_keys(args.expected_objects_file, objects)
    selection = [
        {
            "source": source_name,
            "uid": obj.uid,
            "folder": obj.folder,
            "key": obj.key,
            "mesh_path": str(obj.mesh_path),
            "caption": obj.caption,
            "marvel_fields": sorted(obj.marvel_fields),
        }
        for obj in objects
    ]
    (args.out / "selected_objects.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest = build_raw_webdataset(
        objects,
        args.out,
        args.cache,
        device=device,
        n_views=args.n_views,
        lrm_views=args.lrm_views,
        shard_maxcount=args.shard_maxcount,
        include_trellis=not args.skip_trellis,
        modalities=modalities,
        expected_keys=expected_keys,
        blender_render_binary=args.blender_render,
        blender_binary=args.blender,
        t5_model_name=args.t5_model_name,
        t5_dtype=args.t5_dtype,
        t5_max_length=args.t5_max_length,
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "objects"}, indent=2))
    print(f"objects={len(manifest['objects'])} device={device} output={args.out}")


def _resolve_modalities(args: argparse.Namespace) -> List[str]:
    """Resolve the CLI modality subset while retaining the TRELLIS convenience switch."""
    modalities = list(args.modalities or RAW_MODALITIES)
    if args.skip_trellis:
        modalities = [modality for modality in modalities if modality != "trellis"]
    if not modalities:
        raise ValueError("no modalities selected; --skip-trellis removed the only modality")
    return modalities


def _resolve_expected_keys(path: Path | None, objects: Sequence[RawObject]) -> List[str] | None:
    """Resolve expected UID/key lines against the selected source records."""
    if path is None:
        return None
    by_uid = {obj.uid: obj.key for obj in objects}
    by_key = {obj.key: obj.key for obj in objects}
    expected: List[str] = []
    unknown: List[str] = []
    for token in _read_ids(path):
        key = by_key.get(token) or by_uid.get(token)
        if key is None:
            unknown.append(token)
        else:
            expected.append(key)
    if unknown:
        raise ValueError(
            "expected UID/key file contains records not present in the selected source: "
            f"{unknown[:5]}"
        )
    if not expected:
        raise ValueError(f"expected UID/key file is empty: {path}")
    if len(set(expected)) != len(expected):
        raise ValueError(f"expected UID/key file contains duplicates: {path}")
    return expected


def _select_objects(args: argparse.Namespace) -> tuple[tuple[RawObject, ...], str]:
    """Resolve one of the supported Objaverse or local-mesh input forms."""
    explicit_uids = list(args.uids or [])
    if args.uids_file is not None:
        explicit_uids = _read_ids(args.uids_file)

    local_sources = [args.mesh_files, args.mesh_list_file, args.mesh_manifest]
    if explicit_uids and any(source is not None for source in local_sources):
        raise ValueError("choose either Objaverse IDs or local meshes, not both")

    if explicit_uids:
        count = _resolve_count(args.count, len(explicit_uids), "Objaverse IDs")
        return (
            choose_cap3d_objects(
                count,
                args.cache,
                split=args.split,
                subset=args.subset,
                uids=explicit_uids,
                require_metadata=args.require_metadata,
            ),
            "objaverse",
        )

    if any(source is not None for source in local_sources):
        objects = _local_mesh_objects(args)
        _resolve_count(args.count, len(objects), "local meshes")
        return objects, "mesh_file"

    count = args.count if args.count is not None else 10
    return (
        choose_cap3d_objects(
            count,
            args.cache,
            split=args.split,
            subset=args.subset,
            require_metadata=args.require_metadata,
        ),
        "objaverse",
    )


def _resolve_count(requested: int | None, found: int, source: str) -> int:
    """Validate an optional count and return the resolved number of inputs."""
    if found < 1:
        raise ValueError(f"no {source} were supplied")
    if requested is not None and requested != found:
        raise ValueError(f"--count={requested} but received {found} {source}")
    return found


def _read_ids(path: Path) -> List[str]:
    """Read a newline-delimited UID file."""
    return [
        clean
        for line in path.read_text(encoding="utf-8").splitlines()
        if (clean := line.split("#", 1)[0].strip())
    ]


def _local_mesh_objects(args: argparse.Namespace) -> tuple[RawObject, ...]:
    """Build RawObject records from direct paths or a JSON/JSONL mesh manifest."""
    if args.mesh_manifest is not None:
        records = _read_mesh_manifest(args.mesh_manifest)
    elif args.mesh_list_file is not None:
        records = [
            {"path": path, "base_dir": str(args.mesh_list_file.parent)}
            for path in _read_path_lines(args.mesh_list_file)
        ]
    else:
        records = [{"path": str(path)} for path in (args.mesh_files or [])]

    captions = _read_caption_lines(args.captions_file) if args.captions_file else None
    if captions is not None and len(captions) != len(records):
        raise ValueError(
            f"--captions-file has {len(captions)} captions for {len(records)} local meshes"
        )

    objects: List[RawObject] = []
    seen_keys = set()
    for index, record in enumerate(records):
        base_dir = Path(str(record.get("base_dir", "")))
        mesh_path = Path(str(record.get("path", ""))).expanduser()
        if not mesh_path.is_absolute() and str(base_dir):
            mesh_path = base_dir / mesh_path
        mesh_path = mesh_path.resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(f"local mesh does not exist: {mesh_path}")

        uid = str(record.get("uid") or mesh_path.stem).strip()
        folder = str(record.get("folder") or args.mesh_folder).strip()
        if not uid or not folder or "/" in uid or "/" in folder:
            raise ValueError(
                f"local mesh {mesh_path}: uid/folder must be non-empty path components"
            )
        key = f"{folder}/{uid}"
        if key in seen_keys:
            raise ValueError(f"duplicate local WebDataset key: {key}")
        seen_keys.add(key)

        caption = str(record.get("caption") or "").strip()
        if not caption and captions is not None:
            caption = captions[index]
        if not caption and args.caption:
            caption = args.caption.strip()
        if not caption:
            caption = mesh_path.stem.replace("_", " ").replace("-", " ")
            logger.warning(
                f"{mesh_path}: no caption supplied; using filename-derived caption {caption!r}"
            )
        marvel_fields = record.get("marvel_fields") or {}
        if not isinstance(marvel_fields, Mapping):
            raise ValueError(f"{mesh_path}: marvel_fields must be a JSON object")
        objects.append(
            RawObject(
                uid=uid,
                folder=folder,
                mesh_path=mesh_path,
                caption=caption,
                marvel_fields={str(key): str(value) for key, value in marvel_fields.items()},
            )
        )
    return tuple(objects)


def _read_path_lines(path: Path) -> List[str]:
    """Read a plain local-mesh list file."""
    return [
        clean
        for line in path.read_text(encoding="utf-8").splitlines()
        if (clean := line.split("#", 1)[0].strip())
    ]


def _read_caption_lines(path: Path) -> List[str]:
    """Read line-aligned captions for a local-mesh list."""
    captions = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if any(not caption for caption in captions):
        raise ValueError(f"caption file contains a blank line: {path}")
    return captions


def _read_mesh_manifest(path: Path) -> List[Dict[str, Any]]:
    """Read a JSON, JSONL, or tab-separated local-mesh manifest."""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if path.suffix.lower() == ".json" or stripped.startswith("["):
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload = payload.get("objects", payload.get("meshes"))
        if not isinstance(payload, list):
            raise ValueError(f"mesh manifest must contain a list or an objects/meshes list: {path}")
        records = payload
    else:
        records = []
        for line in text.splitlines():
            clean = line.split("#", 1)[0].strip()
            if not clean:
                continue
            if clean.startswith("{"):
                records.append(json.loads(clean))
            else:
                parts = clean.split("\t", 1)
                records.append(
                    {"path": parts[0], **({"caption": parts[1]} if len(parts) == 2 else {})}
                )
    output: List[Dict[str, Any]] = []
    for record in records:
        if isinstance(record, str):
            record = {"path": record}
        if not isinstance(record, dict) or not record.get("path"):
            raise ValueError(f"invalid local mesh record in {path}: {record!r}")
        output.append({**record, "base_dir": str(path.parent)})
    return output


def _ensure_empty_output(path: Path) -> None:
    """Refuse to mix a new build with stale shards or a previous completion marker."""
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {path}; choose a new path to avoid mixing shards"
        )


__all__ = ["build_webdataset_main", "build_webdataset_parser"]


if __name__ == "__main__":
    build_webdataset_main()
