#!/usr/bin/env python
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
"""Validate aligned raw-mesh shards through the training dataloader."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Sequence

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _sample_keys(tar_path: Path) -> set[str]:
    """Return the WebDataset sample keys in one modality tar."""
    keys = set()
    with tarfile.open(tar_path, mode="r:") as archive:
        for member in archive:
            if member.isfile():
                keys.add(member.name.split(".", 1)[0])
    return keys


def _validate_tar_alignment(split_root: Path, modalities: Sequence[str]) -> Dict[str, object]:
    """Check shard counts, per-shard sample counts, and cross-modality key alignment."""
    shard_map: Dict[str, List[Path]] = {}
    key_sets: Dict[str, set[str]] = {}
    for modality in modalities:
        shards = sorted((split_root / modality).glob("shard-*.tar"))
        if not shards:
            raise RuntimeError(f"{modality}: no shard-*.tar files under {split_root / modality}")
        shard_map[modality] = shards
        all_keys = set()
        for shard in shards:
            keys = _sample_keys(shard)
            if not keys:
                raise RuntimeError(f"{shard}: empty shard")
            all_keys.update(keys)
        key_sets[modality] = all_keys

    shard_counts = {modality: len(shards) for modality, shards in shard_map.items()}
    if len(set(shard_counts.values())) != 1:
        raise RuntimeError(f"modalities have different shard counts: {shard_counts}")
    reference = next(iter(key_sets.values()))
    mismatched = {
        modality: sorted(keys ^ reference)
        for modality, keys in key_sets.items()
        if keys != reference
    }
    if mismatched:
        raise RuntimeError(f"cross-modality key mismatch: {mismatched}")
    return {
        "shard_counts": shard_counts,
        "objects": len(reference),
        "keys": sorted(reference),
        "per_modality_samples": {
            modality: sum(len(_sample_keys(shard)) for shard in shards)
            for modality, shards in shard_map.items()
        },
    }


def main() -> int:
    """Validate tar alignment and consume one batch with the selected raw modalities."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="raw shard output directory")
    parser.add_argument("--cache", type=Path, required=True, help="asset and checkpoint cache")
    parser.add_argument("--out", type=Path, default=None, help="optional validation JSON path")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=None,
        help="modalities to validate; defaults to manifest.json or all raw modalities",
    )
    parser.add_argument(
        "--subset-modalities-missing",
        nargs="*",
        default=None,
        help="explicit missing-capable modalities whose is_sample flags should drive masking",
    )
    parser.add_argument(
        "--filter-uids",
        nargs="+",
        default=None,
        help="consume only these UID samples after reading the aligned shard set",
    )
    args = parser.parse_args()

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from omnidimm.data.raw_shards import RAW_MODALITIES
    from omnidimm.utils.hydra import register_custom_resolvers

    split_root = args.root / "objaverse" / "train"
    manifest_path = args.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    modalities = tuple(args.modalities or manifest.get("modalities") or RAW_MODALITIES)
    report: Dict[str, object] = _validate_tar_alignment(split_root, modalities)

    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    register_custom_resolvers()
    conf_dir = REPO / "omnidimm" / "conf"
    with initialize_config_dir(version_base=None, config_dir=str(conf_dir.resolve())):
        cfg = compose(
            config_name="4m_config_raw_all_modalities",
            overrides=[
                f"root={args.cache}",
                f"train_dataloader.multimodal_dataset_root={args.root}",
                "train_dataloader.split=train",
                "train_dataloader.single_pass=true",
                "train_dataloader.n_repeats=1",
                "train_dataloader.shuffle=false",
                "train_dataloader.shuffle_shards=false",
                "train_dataloader.num_workers=0",
                "train_dataloader.batch_size=1",
                "train_dataloader.epoch_size=1",
                "batch_size=1",
                "num_input_tokens=100",
                "num_target_tokens=100",
                "min_views=1",
                "max_views=20",
                "debug=true",
            ],
        )
        OmegaConf.update(cfg, "train_dataloader.modalities", list(modalities), merge=False)
        if args.filter_uids is not None:
            OmegaConf.update(
                cfg,
                "train_dataloader.data_filter_list",
                list(args.filter_uids),
                merge=False,
            )
        if args.subset_modalities_missing is not None:
            OmegaConf.update(
                cfg,
                "train_dataloader.masking.subset_modalities_missing",
                list(args.subset_modalities_missing),
                merge=False,
            )
        OmegaConf.update(
            cfg,
            "train_dataloader.shard_allowlist",
            ["shard-00000.tar", "shard-00001.tar"],
            merge=False,
        )
        loader = instantiate(cfg.train_dataloader)
        batch = next(iter(loader))

    if not isinstance(batch, dict) or set(batch) != set(modalities):
        raise RuntimeError(
            "loader returned modalities "
            f"{sorted(batch) if isinstance(batch, dict) else type(batch)}"
        )
    report["loader_modalities"] = sorted(batch)
    report["subset_modalities_missing"] = list(args.subset_modalities_missing or [])
    report["filter_uids"] = list(args.filter_uids or [])
    report["loader_batch_shapes"] = {
        modality: tuple(value["tensor"].shape)
        for modality, value in batch.items()
        if isinstance(value, dict) and "tensor" in value and hasattr(value["tensor"], "shape")
    }
    report["status"] = "ok"
    output = args.out or args.root / "validation.json"
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
