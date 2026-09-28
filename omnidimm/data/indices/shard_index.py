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
"""Resolve object UIDs to their WebDataset shard files using the local index.

The index preserves subset order across modality shards.
"""
from __future__ import annotations

import gzip
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict

#: The default index directory.
INDICES_DIR = Path(__file__).resolve().parent
DEFAULT_SUBSET = "cap3d_filtered"


def indices_dir() -> Path:
    """Where the `<subset>/<split>_uid_to_shard.json[.gz]` files live."""
    return Path(os.environ.get("OMNIDIMM_SHARD_INDEX_DIR") or INDICES_DIR)


@lru_cache(maxsize=None)
def shard_index(split: str = "test", subset: str = DEFAULT_SUBSET) -> Dict[str, str]:
    """Load and cache the UID-to-shard map for a subset and split from JSON or gzipped JSON."""
    stem = indices_dir() / subset / f"{split}_uid_to_shard.json"
    if stem.is_file():
        return json.loads(stem.read_text())
    gz = stem.with_suffix(".json.gz")
    if gz.is_file():
        with gzip.open(gz, "rt") as f:
            return json.load(f)
    raise FileNotFoundError(
        f"no shard index at {stem}(.gz); {DEFAULT_SUBSET} uses "
        f"the default index location. "
        f"({os.environ.get('OMNIDIMM_SHARD_INDEX_DIR') or 'unset'}) points somewhere without one. "
        f"Build an index by scanning the bbox shards, one shard per UID in subset order.")


def shard_for_uid(uid: str, split: str = "test", subset: str = DEFAULT_SUBSET) -> str:
    """Return the shard filename containing ``uid``; raise ``KeyError`` if it is absent."""
    idx = shard_index(split, subset)
    try:
        return idx[uid]
    except KeyError:
        raise KeyError(f"{uid} absent from {subset}/{split} shard index") from None
