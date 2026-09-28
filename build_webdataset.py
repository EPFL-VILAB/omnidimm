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
"""Build aligned WebDataset shards from token samples or raw meshes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def _token_parser() -> argparse.ArgumentParser:
    """Create the parser for the pre-tokenized-sample mode."""
    command = argparse.ArgumentParser(
        description=(
            "Build modality-separated, key-aligned WebDataset shards from sample.json files "
            "written by tokenization.py. Without --samples-root or --sample-manifest, the "
            "raw-mesh builder options are used."
        )
    )
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--samples-root",
        type=Path,
        help="directory searched recursively for sample.json",
    )
    source.add_argument("--sample-manifest", type=Path, help="JSON/JSONL list of sample.json paths")
    command.add_argument("--out", type=Path, required=True, help="empty dataset output directory")
    command.add_argument("--modalities", nargs="+", default=None)
    command.add_argument("--expected-keys-file", type=Path, default=None)
    command.add_argument("--dataset-name", default="objaverse")
    command.add_argument("--split", default="train")
    command.add_argument("--n-views", type=int, default=20)
    command.add_argument("--shard-maxcount", type=int, default=1000)
    return command


def _read_records(path: Path) -> list[Any]:
    """Read JSON, JSONL, or a descriptor path list."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return list(payload["samples"])
    return [payload]


def _descriptor_paths(args: argparse.Namespace) -> list[Path]:
    """Resolve the sample descriptors in stable order."""
    if args.samples_root is not None:
        root = args.samples_root.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"sample root does not exist: {root}")
        paths = sorted(root.rglob("sample.json"))
    else:
        manifest = args.sample_manifest.expanduser().resolve()
        paths = []
        for record in _read_records(manifest):
            value = record.get("sample") if isinstance(record, Mapping) else record
            if not isinstance(value, str):
                raise ValueError(f"sample manifest entries must be paths: {record!r}")
            path = Path(value).expanduser()
            paths.append((manifest.parent / path).resolve() if not path.is_absolute() else path)
    if not paths:
        raise ValueError("no sample.json files were found")
    return paths


def _load_field(path: Path) -> Any:
    """Load one serialized field from a token sample."""
    import numpy as np

    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        return {key: value for key, value in np.load(path, allow_pickle=False).items()}
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        from PIL import Image

        return Image.open(path).copy()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix in {".txt", ".text"}:
        return path.read_text(encoding="utf-8")
    raise ValueError(f"unsupported token-sample field {path}")


def _load_samples(
    descriptors: Iterable[Path], selected: Sequence[str] | None
) -> tuple[dict[str, dict[str, dict[str, Any]]], tuple[str, ...]]:
    """Load token-sample descriptors into the mapping used by the shard writer."""
    samples: dict[str, dict[str, dict[str, Any]]] = {}
    found_modalities: list[str] = []
    for descriptor_path in descriptors:
        if not descriptor_path.is_file():
            raise FileNotFoundError(f"sample descriptor does not exist: {descriptor_path}")
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
        if descriptor.get("format") != "omnidimm-token-sample-v1":
            raise ValueError(f"unsupported sample descriptor format: {descriptor_path}")
        key = str(descriptor.get("key", ""))
        if not key or "/" not in key:
            raise ValueError(f"sample descriptor has an invalid key: {descriptor_path}")
        modality_payloads = descriptor.get("modalities")
        if not isinstance(modality_payloads, Mapping):
            raise ValueError(f"sample descriptor has no modalities mapping: {descriptor_path}")
        target = samples.setdefault(key, {})
        for modality, fields in modality_payloads.items():
            modality = str(modality)
            if selected is not None and modality not in selected:
                continue
            if modality in target:
                raise ValueError(f"duplicate {modality!r} payload for {key!r}")
            if not isinstance(fields, Mapping):
                raise ValueError(f"fields for {modality!r} must be a mapping")
            payload = {}
            for field, value in fields.items():
                path = Path(str(value)).expanduser()
                if not path.is_absolute():
                    path = descriptor_path.parent / path
                payload[str(field)] = _load_field(path.resolve())
            target[modality] = payload
            if modality not in found_modalities:
                found_modalities.append(modality)
    if not samples:
        raise ValueError("no token payloads remained after applying --modalities")
    modalities = tuple(selected or found_modalities)
    missing = sorted(set(modalities) - set(found_modalities))
    if missing:
        raise ValueError(f"requested modalities have no payloads: {missing}")
    return samples, modalities


def _expected_keys(path: Path | None) -> list[str] | None:
    """Read an optional expected-key file."""
    if path is None:
        return None
    keys = [line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    keys = [key for key in keys if key]
    if not keys:
        raise ValueError(f"expected-key file is empty: {path}")
    if len(set(keys)) != len(keys):
        raise ValueError(f"expected-key file contains duplicates: {path}")
    return keys


def _build_from_tokens(argv: Sequence[str]) -> int:
    """Build shards from serialized token samples."""
    args = _token_parser().parse_args(argv)
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out}")
    descriptors = _descriptor_paths(args)
    samples, modalities = _load_samples(descriptors, args.modalities)
    from omnidimm.data.raw_shards import write_aligned_shards

    manifest = write_aligned_shards(
        samples,
        out,
        modalities=modalities,
        expected_keys=_expected_keys(args.expected_keys_file),
        n_views=args.n_views,
        shard_maxcount=args.shard_maxcount,
        dataset_name=args.dataset_name,
        split=args.split,
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "objects"}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Build shards from token samples, or delegate raw-mesh options to the existing builder."""
    values = list(argv) if argv is not None else None
    probe = values if values is not None else __import__("sys").argv[1:]
    if "--samples-root" in probe or "--sample-manifest" in probe:
        return _build_from_tokens(probe)
    from omnidimm.cli import build_webdataset_main

    build_webdataset_main(values)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
