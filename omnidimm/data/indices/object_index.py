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
"""Read object records for each dataset subset and split.

Paths are relative to the dataset root, and records preserve subset order.
"""
from __future__ import annotations

import gzip
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import orjson

#: The default index directory.
INDICES_DIR = Path(__file__).resolve().parent
DEFAULT_SUBSET = "cap3d_filtered"

#: Accepted dataset-root prefixes for relative object paths.
FAMILIES = ("hf-objaverse-v1", "objaverse-xl")


def objects_dir() -> Path:
    """Where the `<subset>/<split>_objects.jsonl.gz` files live."""
    return Path(os.environ.get("OMNIDIMM_OBJECT_INDEX_DIR") or INDICES_DIR)


def shipped_path(split: str = "test", subset: str = DEFAULT_SUBSET) -> Optional[Path]:
    """Return the index for this subset and split, or ``None`` when absent."""
    for name in (f"{split}_objects.jsonl.gz", f"{split}_objects.jsonl"):
        candidate = objects_dir() / subset / name
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=None)
def objects(split: str = "test", subset: str = DEFAULT_SUBSET) -> Tuple[Tuple[str, str, str], ...]:
    """Return ordered ``(uid, relative_path, folder)`` records for a subset and split."""
    path = shipped_path(split, subset)
    if path is None:
        raise FileNotFoundError(
            f"no object list for {subset}/{split} at {objects_dir() / subset}. "
            f"The bundled subset is {DEFAULT_SUBSET}; for another subset, point `subset_path` at a dataset root "
            f"holding `<subset>/{split}.json`, or set OMNIDIMM_OBJECT_INDEX_DIR "
            f"({os.environ.get('OMNIDIMM_OBJECT_INDEX_DIR') or 'unset'}) at a directory that has one."
        )
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        return tuple(
            (record["id"], record["file_path"], record["folder"])
            for record in (orjson.loads(line) for line in handle if line.strip())
        )
