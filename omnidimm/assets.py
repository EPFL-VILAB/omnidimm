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
"""Download and cache model checkpoints, tokenizers, and example data."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, Optional

MODEL_REPO = "EPFL-VILAB/OmniDiMM-model"
A2A_FILE = "a2a_jul14_1B_last_0126.pth"
SR_FILE = "sr_rgb_1B_last.pth"
TEXT_TOKENIZER_FILE = "text_tokenizer_llama.json"

PUBLIC_ENDPOINT = "https://datasets.epfl.ch"
PUBLIC_BUCKET = "vilab"
PUBLIC_PREFIX = "omnidimm/multimodal_wds/objaverse"

# Checkpoints for roll, scale/translation, and camera prediction.
POSE_FILES = {
    "roll": "pose/unroll-448-v1.pth",
    "unnorm": "pose/denorm-scaleshift-448-v1.pth",
    "pose": "pose/pose-on-upright-448-v1.pth",
}


def cache_dir(cache: Optional[Path] = None) -> Path:
    path = Path(cache or os.environ.get("OMNIDIMM_CACHE") or Path.home() / ".cache" / "omnidimm")
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoints(cache: Optional[Path] = None) -> Dict[str, str]:
    """`{"a2a": ..., "sr": ..., "text": ...}`, downloaded on first use."""
    import shutil

    from huggingface_hub import hf_hub_download

    root = cache_dir(cache)
    out = {}
    for label, filename in (("a2a", A2A_FILE), ("sr", SR_FILE), ("text", TEXT_TOKENIZER_FILE)):
        out[label] = hf_hub_download(
            repo_id=MODEL_REPO, filename=filename, local_dir=str(root / "model"),
        )
    # The configs read it from the cache root, not from under model/.
    at_root = root / TEXT_TOKENIZER_FILE
    if not at_root.exists():
        shutil.copy(out["text"], at_root)
    return out


def pose_checkpoints(cache: Optional[Path] = None) -> Dict[str, str]:
    """Pipeline A's `{"roll": ..., "unnorm": ..., "pose": ...}`, downloaded on first use."""
    from huggingface_hub import hf_hub_download

    root = cache_dir(cache)
    return {
        label: hf_hub_download(repo_id=MODEL_REPO, filename=filename,
                               local_dir=str(root / "model"))
        for label, filename in POSE_FILES.items()
    }


def tokenizers(cache: Optional[Path] = None, max_workers: Optional[int] = None) -> Path:
    """The per-modality codec suite."""
    from .tokenizers.hf_assets import ensure_tokenizer_checkpoints

    root = cache_dir(cache)
    workers = int(max_workers or os.environ.get("OMNIDIMM_TOKENIZERS_MAX_WORKERS", "2"))
    paths = ensure_tokenizer_checkpoints(
        target_dir=root / "tokenizer_checkpoints", max_workers=workers,
    )
    # Point the retrieval modalities at the index inside this cache.
    retrieval = Path(paths.tokenizers_dir) / "retrieval"
    if retrieval.is_dir():
        os.environ.setdefault("OMNIDIMM_RETRIEVAL_INDEX_DIR", str(retrieval))
    return Path(paths.tokenizers_dir)


def shards(modalities: Iterable[str], split: str = "test", shard: str = "shard-00042.tar",
           cache: Optional[Path] = None) -> Path:
    """One shard per modality. Returns the root to hand the dataloader."""
    root = cache_dir(cache) / "shards"
    for modality in modalities:
        target = root / "objaverse" / split / modality / shard
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        _download(f"{PUBLIC_PREFIX}/{split}/{modality}/{shard}", target)
    return root


def mesh(uid: str, cache: Optional[Path] = None) -> Path:
    """A raw Objaverse `.glb` — the input the data-creation path starts from."""
    from huggingface_hub import hf_hub_download

    root = cache_dir(cache) / "meshes"
    root.mkdir(parents=True, exist_ok=True)
    local = root / f"{uid}.glb"
    if local.exists():
        return local
    path = hf_hub_download(
        repo_id="allenai/objaverse", repo_type="dataset",
        filename=_objaverse_path(uid), local_dir=str(root),
    )
    return Path(path)


def captions(cache: Optional[Path] = None) -> str:
    """Download and return the Cap3D caption CSV."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="tiange/Cap3D", repo_type="dataset",
        filename="Cap3D_automated_Objaverse_full.csv",
        cache_dir=str(cache_dir(cache) / "hf"),
    )


def marvel_captions(cache: Optional[Path] = None) -> str:
    """Download and return the MARVEL annotation CSV."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="sankalpsinha77/MARVEL-40M", repo_type="dataset",
        filename="annotation/objaverse.csv",
        cache_dir=str(cache_dir(cache) / "hf"),
    )


def _objaverse_path(uid: str) -> str:
    """Objaverse stores `glbs/000-<NNN>/<uid>.glb`, where NNN comes from the object index."""
    import gzip
    import json

    from huggingface_hub import hf_hub_download

    listing = hf_hub_download(
        repo_id="allenai/objaverse", repo_type="dataset", filename="object-paths.json.gz",
    )
    with gzip.open(listing, "rt", encoding="utf-8") as handle:
        paths = json.load(handle)
    if uid not in paths:
        raise KeyError(f"{uid} is not in Objaverse's object-paths listing")
    return paths[uid]


def _download(key: str, target: Path) -> None:
    """Plain HTTPS, which is what the bucket serves anonymously."""
    import urllib.request

    url = f"{PUBLIC_ENDPOINT}/{PUBLIC_BUCKET}/{key}"
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as response, open(partial, "wb") as handle:
        while True:
            chunk = response.read(8 << 20)
            if not chunk:
                break
            handle.write(chunk)
    partial.rename(target)
