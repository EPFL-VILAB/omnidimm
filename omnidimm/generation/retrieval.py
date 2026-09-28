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
"""Retrieval: generated features -> the nearest real objects."""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import tarfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

#: The two retrieval modalities, and what their index looks like.
PROFILES: Dict[str, Dict[str, Any]] = {
    "DINOv2-B14-global": {
        "rows_per_object": "per_view",
        "metric": "l2",
        "normalise": False,
        "views_per_object": 20,
        "feature_dim": 768,
    },
    "ulip": {
        "rows_per_object": "single",
        "metric": "ip",          # features are L2-normalised, so inner product is cosine
        "normalise": True,
        "views_per_object": None,
        "feature_dim": 1280,
    },
}

#: (lists pickle, faiss index) filenames, as published in `EPFL-VILAB/OmniDiMM-tokenizers`.
INDEX_FILES: Dict[str, Tuple[str, str]] = {
    "DINOv2-B14-global": ("lists.pkl", "test_data_index.idx"),
    "ulip": ("lists_ulip_ip.pkl", "test_data_index_ulip_ip.idx"),
}

#: Per-modality env override prefix: `OMNIDIMM_DINO_RETRIEVAL_LISTS`, `OMNIDIMM_ULIP_RETRIEVAL_INDEX`, ...
ENV_PREFIX = {"DINOv2-B14-global": "DINO", "ulip": "ULIP"}

#: Where the render tarballs come from when they are not already cached.
DEFAULT_RENDER_BASE_URL = "https://datasets.epfl.ch/vilab/omnidimm/renders_cap3d"

_CACHE: Dict[Tuple[str, str], "Index"] = {}
_LOCK = threading.Lock()


def profile(modality: str) -> Dict[str, Any]:
    if modality not in PROFILES:
        raise ValueError(
            f"retrieval is not defined for {modality!r}; supported: {sorted(PROFILES)}"
        )
    return PROFILES[modality]


# --------------------------------------------------------------------------- the index

@dataclass(frozen=True)
class Entry:
    """One row: which object, and (for a per-view index) which of its cameras."""

    object_uid: str
    object_key: str          # e.g. `000-260/c9bd2046...` — the dataloader's key shape
    view_idx: Optional[int] = None


@dataclass(frozen=True)
class Hit:
    """One match. `score` is the raw FAISS distance — lower is closer for L2, higher for IP."""

    rank: int
    score: float
    object_uid: str
    object_key: str
    view_idx: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "score": float(self.score),
            "object_uid": self.object_uid,
            "object_key": self.object_key,
            "view_idx": None if self.view_idx is None else int(self.view_idx),
        }


@dataclass
class Index:
    """A FAISS index with object and view identifiers."""

    modality: str
    metric: str
    feature_dim: int
    entries: List[Entry]
    faiss_index: Any = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.entries)

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, lists_path: Any, index_path: Any) -> "Index":
        """Load a FAISS index and its object mapping."""
        import faiss

        with open(lists_path, "rb") as handle:
            blob = pickle.load(handle)
        faiss_index = faiss.read_index(str(index_path))
        metric = "ip" if int(faiss_index.metric_type) == int(faiss.METRIC_INNER_PRODUCT) else "l2"

        if "entries" in blob:
            entries = [Entry(**row) for row in blob["entries"]]
            modality = blob.get("modality", "unknown")
        else:
            modality, entries = _entries_from_legacy(blob, lists_path)

        if modality in PROFILES and metric != profile(modality)["metric"]:
            raise ValueError(
                f"{modality} index at {index_path} uses metric {metric!r} but PROFILES says "
                f"{profile(modality)['metric']!r}. One of the two is wrong, and the search would "
                f"rank by the opposite direction without failing."
            )
        if len(entries) != faiss_index.ntotal:
            raise ValueError(
                f"{modality}: {len(entries)} metadata rows but {faiss_index.ntotal} index rows. "
                f"Every hit would point at the wrong object."
            )
        return cls(
            modality=modality,
            metric=metric,
            feature_dim=int(faiss_index.d),
            entries=entries,
            faiss_index=faiss_index,
        )

    def save(self, lists_path: Any, index_path: Any) -> None:
        import faiss

        if self.faiss_index is None:
            raise ValueError("no faiss index to save — build or load one first")
        os.makedirs(os.path.dirname(str(lists_path)) or ".", exist_ok=True)
        with open(lists_path, "wb") as handle:
            pickle.dump({
                "modality": self.modality,
                "metric": self.metric,
                "feature_dim": self.feature_dim,
                "entries": [vars(entry) for entry in self.entries],
            }, handle)
        faiss.write_index(self.faiss_index, str(index_path))

    # ------------------------------------------------------------------ building

    @classmethod
    def build(cls, modality: str, rows: Iterable[Tuple[str, Any]]) -> "Index":
        """`(object_key, features)` pairs -> an index. `features` is `(D,)` or `(V, D)`."""
        import faiss
        import numpy as np

        spec = profile(modality)
        entries: List[Entry] = []
        chunks: List[Any] = []
        for object_key, features in rows:
            array = np.atleast_2d(np.asarray(features, dtype=np.float32))
            uid = object_key.strip("/").split("/")[-1]
            if spec["rows_per_object"] == "per_view":
                entries.extend(
                    Entry(object_uid=uid, object_key=object_key, view_idx=view)
                    for view in range(array.shape[0])
                )
            else:
                if array.shape[0] != 1:
                    raise ValueError(
                        f"{modality} is a one-row-per-object index but {object_key} produced "
                        f"{array.shape[0]} rows"
                    )
                entries.append(Entry(object_uid=uid, object_key=object_key, view_idx=None))
            chunks.append(array)

        if not chunks:
            raise ValueError(f"no rows supplied for the {modality} index")
        embeddings = np.concatenate(chunks, axis=0).astype(np.float32)
        index = (
            faiss.IndexFlatIP(embeddings.shape[1])
            if spec["metric"] == "ip"
            else faiss.IndexFlatL2(embeddings.shape[1])
        )
        index.add(embeddings)
        return cls(
            modality=modality,
            metric=spec["metric"],
            feature_dim=int(embeddings.shape[1]),
            entries=entries,
            faiss_index=index,
        )

    # ------------------------------------------------------------------ searching

    def search(
        self,
        query: Any,
        k: int = 4,
        one_per_object: bool = True,
        exclude_uids: Optional[Iterable[str]] = None,
    ) -> List[Hit]:
        """Top-`k` after filtering."""
        import numpy as np

        if self.faiss_index is None:
            raise ValueError("index not loaded")
        vector = np.asarray(query, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector[None, :]
        if vector.shape[-1] != self.feature_dim:
            raise ValueError(
                f"query is {vector.shape[-1]}-d but the {self.modality} index is "
                f"{self.feature_dim}-d"
            )
        if profile(self.modality)["normalise"]:
            vector = vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)

        excluded = set(exclude_uids or ())
        wanted = int(k)
        depth = min(wanted * 8 + len(excluded) * 4, max(wanted + 1, len(self.entries)))
        scores, rows = self.faiss_index.search(vector, depth)

        hits: List[Hit] = []
        seen: set = set()
        for row, score in zip(rows[0], scores[0]):
            if row < 0 or row >= len(self.entries):
                continue
            entry = self.entries[int(row)]
            if entry.object_uid in excluded:
                continue
            if one_per_object and entry.object_uid in seen:
                continue
            seen.add(entry.object_uid)
            hits.append(Hit(
                rank=len(hits),
                score=float(score),
                object_uid=entry.object_uid,
                object_key=entry.object_key,
                view_idx=entry.view_idx,
            ))
            if len(hits) >= wanted:
                break
        return hits


def _entries_from_legacy(blob: Dict[str, Any], lists_path: Any) -> Tuple[str, List[Entry]]:
    """Rebuild entries from the legacy pickle layout."""
    keys = list(blob["object_keys"])
    uids = list(blob.get("object_uids") or [k.strip("/").split("/")[-1] for k in keys])

    if "object_keys_with_repeats" not in blob:
        return "ulip", [
            Entry(object_uid=uid, object_key=key, view_idx=None) for uid, key in zip(uids, keys)
        ]

    repeats = list(blob["object_keys_with_repeats"])
    per_object = len(repeats) // max(1, len(keys))
    verify_layout(keys, repeats, per_object, lists_path)
    return "DINOv2-B14-global", [
        Entry(object_uid=uids[obj], object_key=keys[obj], view_idx=view)
        for obj in range(len(keys))
        for view in range(per_object)
    ]


def verify_layout(
    keys: Sequence[str],
    repeats: Sequence[str],
    per_object: int,
    lists_path: Any = "",
    samples: int = 4000,
) -> None:
    """Assert `repeats` is block-ordered: row *i* belongs to object `i // per_object`."""
    if len(repeats) != len(keys) * per_object:
        raise ValueError(
            f"{lists_path}: {len(repeats)} repeats is not {len(keys)} objects x {per_object} views"
        )
    for i in range(0, min(len(repeats), samples)):
        if repeats[i] != keys[i // per_object]:
            raise ValueError(
                f"{lists_path}: row {i} is {repeats[i]!r} but block ordering expects "
                f"{keys[i // per_object]!r}. This index is not block-ordered, so entries cannot be "
                f"reconstructed from `object_keys` alone — every hit would name the wrong object."
            )


# --------------------------------------------------------------------------- file resolution

def resolve_files(modality: str, root: Optional[str] = None) -> Tuple[Path, Path]:
    """`(lists.pkl, index.idx)` for a modality: explicit env, then known roots, then the HF repo."""
    prefix = ENV_PREFIX[modality]
    lists = os.environ.get(f"OMNIDIMM_{prefix}_RETRIEVAL_LISTS")
    index = os.environ.get(f"OMNIDIMM_{prefix}_RETRIEVAL_INDEX")
    if lists or index:
        if not (lists and index):
            raise ValueError(
                f"set both OMNIDIMM_{prefix}_RETRIEVAL_LISTS and OMNIDIMM_{prefix}_RETRIEVAL_INDEX, or "
                f"neither"
            )
        pair = (Path(lists), Path(index))
        missing = [str(p) for p in pair if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"retrieval files not found: {missing}")
        return pair

    names = INDEX_FILES[modality]
    roots = [Path(p) for p in (os.environ.get("OMNIDIMM_RETRIEVAL_INDEX_DIR"),) if p]
    asset_root = (
        root
        or os.environ.get("OMNIDIMM_ROOT")
        or os.environ.get("OMNIDIMM_CACHE")
        or Path.home() / ".cache" / "omnidimm"
    )
    roots.append(Path(asset_root) / "tokenizer_checkpoints" / "retrieval")
    for candidate in roots:
        pair = (candidate / names[0], candidate / names[1])
        if all(p.is_file() for p in pair):
            return pair

    if os.environ.get("OMNIDIMM_DISABLE_HF_ASSET_DOWNLOAD", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise FileNotFoundError(
            f"no {modality} retrieval index under {[str(r) for r in roots]} and downloads are "
            f"disabled by OMNIDIMM_DISABLE_HF_ASSET_DOWNLOAD"
        )
    from huggingface_hub import hf_hub_download

    destination = roots[-1]
    destination.mkdir(parents=True, exist_ok=True)
    fetched = [
        Path(hf_hub_download(
            repo_id=os.environ.get("OMNIDIMM_TOKENIZERS_REPO", "EPFL-VILAB/OmniDiMM-tokenizers"),
            filename=f"retrieval/{name}",
            repo_type="model",
            token=os.environ.get("HF_TOKEN"),
            local_dir=str(destination),
        ))
        for name in names
    ]
    return fetched[0], fetched[1]


def load(modality: str, root: Optional[str] = None) -> Index:
    """Load and cache the retrieval index for a modality."""
    lists_path, index_path = resolve_files(modality, root)
    key = (str(lists_path.resolve()), str(index_path.resolve()))
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = Index.load(lists_path, index_path)
        return _CACHE[key]


# --------------------------------------------------------------------------- tokens -> features

def decode_features(modality: str, tokenizer: Any, tokens: Any) -> Any:
    """Generated tokens -> the query vectors to search with. `(N, D)` numpy."""
    import torch

    profile(modality)
    inner = getattr(tokenizer, "module", tokenizer)
    ids = tokens.long() if hasattr(tokens, "long") else torch.as_tensor(tokens).long()

    if modality == "ulip":
        out = inner.decode_tokens(ids)["data"].squeeze()
        if out.ndim == 1:
            out = out.unsqueeze(0)
        out = out / out.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return out.detach().cpu().numpy()

    if "global" in str(getattr(inner, "feature_extractor", "")) and hasattr(inner, "vqvae_model"):
        vqvae = inner.vqvae_model
        embedding = vqvae.tokens_to_embedding(ids)                     # (B, 1, D)
        embedding = embedding.permute(0, 2, 1).unsqueeze(-1).contiguous()  # (B, D, 1, 1)
        out = vqvae.decode_quant(embedding)
    else:
        out = inner.decode_tokens(ids)["pred"]
    # Drop the (1, 1) spatial tail: (V, 768, 1, 1) -> (V, 768).
    while out.ndim > ids.ndim and out.size(-1) == 1:
        out = out.squeeze(-1)
    return out.detach().cpu().numpy()


def queries(modality: str, tokenizer: Any, entry: Any) -> List[Any]:
    """A decoded state entry -> one query vector per view (DINO) or per object (ULIP)."""
    import numpy as np

    tokens = entry["tensor"]
    if modality == "ulip":
        return [np.asarray(row, dtype=np.float32)
                for row in np.atleast_2d(decode_features(modality, tokenizer, tokens))]

    view_num = entry.get("view_num")
    n_views = int(view_num.shape[1]) if view_num is not None else 1
    batch, total = tokens.shape
    if total % n_views:
        raise ValueError(
            f"{modality}: {total} tokens do not divide into {n_views} views — the view axis and the "
            f"token axis disagree"
        )
    per_view = total // n_views
    out: List[Any] = []
    for index in range(batch):
        features = decode_features(modality, tokenizer, tokens[index].reshape(n_views, per_view))
        out.extend(np.atleast_2d(features).astype(np.float32))
    return out


# --------------------------------------------------------------------------- hits -> pictures

def render_thumbnail(hit: Hit, cache_dir: str, size: int = 384) -> Any:
    """Return one hit's RGB render from the local cache, root, or tarballs."""
    from PIL import Image

    archive = _archive(hit.object_key, cache_dir)
    image = _rgb_from_tar(archive, hit.view_idx)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return image


def contact_sheet(hits: Sequence[Hit], cache_dir: str, cell: int = 384) -> Any:
    """The top-k as one square grid, with a labelled placeholder for anything unavailable."""
    from PIL import Image

    columns = max(1, math.ceil(math.sqrt(len(hits) or 1)))
    rows = max(1, math.ceil((len(hits) or 1) / columns))
    sheet = Image.new("RGB", (columns * cell, rows * cell), "white")
    for position, hit in enumerate(hits):
        try:
            image = render_thumbnail(hit, cache_dir, size=cell)
        except Exception as exc:  # noqa: BLE001 — one missing render must not lose the others
            image = _placeholder(cell, f"unavailable\n{hit.object_uid[:16]}\n{type(exc).__name__}")
        x = (position % columns) * cell + (cell - image.width) // 2
        y = (position // columns) * cell + (cell - image.height) // 2
        sheet.paste(image, (x, y))
    return sheet


def _placeholder(size: int, message: str) -> Any:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (size, size), (242, 242, 242))
    ImageDraw.Draw(image).multiline_text((12, 12), message[:120], fill=(80, 80, 80), spacing=4)
    return image


def _archive(object_key: str, cache_dir: str) -> Path:
    """The render tarball for an object, downloading it once if needed."""
    # Strips any leading `.` or `/`, both of which the index keys carry and the URL join adds back.
    key = object_key.replace("\\", "/").lstrip("./")
    cached = Path(cache_dir) / f"{key}.tar.gz"
    if cached.is_file() and cached.stat().st_size > 0:
        return cached

    local_root = os.environ.get("OMNIDIMM_RETRIEVAL_RENDER_ROOT")
    if local_root:
        candidate = Path(local_root) / f"{key}.tar.gz"
        if candidate.is_file():
            return candidate

    import requests
    from urllib.parse import quote

    base = os.environ.get("OMNIDIMM_RETRIEVAL_RENDER_BASE_URL", DEFAULT_RENDER_BASE_URL).rstrip("/")
    cached.parent.mkdir(parents=True, exist_ok=True)
    partial = cached.with_suffix(cached.suffix + ".part")
    response = requests.get(f"{base}/{quote(key, safe='/')}.tar.gz", stream=True, timeout=(10, 120))
    response.raise_for_status()
    with partial.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    partial.replace(cached)
    return cached


def _rgb_from_tar(archive: Path, view_idx: Optional[int]) -> Any:
    """The requested view's RGB from a render tarball, compositing alpha onto white."""
    from PIL import Image

    with tarfile.open(archive, "r:gz") as tar:
        view = _front_view(tar) if view_idx is None else int(view_idx)
        names = tar.getnames()
        # The render layout splits views across train/val by index: every fifth is val.
        preferred = f"./rgb/{'val' if view % 5 == 0 else 'train'}/{view:04d}.png"
        member = next((n for n in (preferred, preferred.lstrip("./")) if n in names), None)
        if member is None:
            suffix = f"/{view:04d}.png"
            member = next(
                (n for n in names if "/rgb/" in f"/{n}" and n.endswith(suffix)), None
            )
        if member is None:
            raise KeyError(f"view {view} is not in {archive.name}")
        handle = tar.extractfile(member)
        if handle is None:
            raise OSError(f"could not read {member} from {archive}")
        image = Image.open(io.BytesIO(handle.read()))
        image.load()
    if image.mode == "RGBA":
        image = Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image)
    return image.convert("RGB")


def _front_view(tar: tarfile.TarFile) -> int:
    """The view whose camera is most aligned with `OMNIDIMM_RETRIEVAL_FRONT_VECTOR` (default +x)."""
    import numpy as np

    payload = _transforms(tar)
    front = np.fromstring(
        os.environ.get("OMNIDIMM_RETRIEVAL_FRONT_VECTOR", "1,0,0"), sep=",", dtype=np.float32
    )
    if front.shape != (3,) or float(np.linalg.norm(front[:2])) < 1e-8:
        raise ValueError("OMNIDIMM_RETRIEVAL_FRONT_VECTOR must be a non-vertical x,y,z vector")
    front_xy = front[:2] / np.linalg.norm(front[:2])

    best_score, best_view = -2.0, 0
    for fallback, frame in enumerate(payload.get("frames", [])):
        matrix = np.asarray(frame.get("transform_matrix"), dtype=np.float32)
        if matrix.shape != (4, 4):
            continue
        position = matrix[:3, 3]
        radius = float(np.linalg.norm(position[:2]))
        if radius < 1e-8:
            continue
        score = float(np.dot(position[:2] / radius, front_xy))
        try:
            view = int(Path(str(frame.get("file_path", ""))).stem)
        except ValueError:
            view = fallback
        if score > best_score:
            best_score, best_view = score, view
    return best_view


def _transforms(tar: tarfile.TarFile) -> Dict[str, Any]:
    """The render set's camera JSON, whether it ships as one file or split by partition."""
    names = set(tar.getnames())
    for candidate in ("./transforms_all.json", "transforms_all.json"):
        if candidate in names:
            handle = tar.extractfile(candidate)
            if handle is not None:
                return json.loads(handle.read())
    merged: Dict[str, Any] = {}
    frames: List[Dict[str, Any]] = []
    for partition in ("train", "val"):
        for candidate in (f"./transforms_{partition}.json", f"transforms_{partition}.json"):
            if candidate not in names:
                continue
            handle = tar.extractfile(candidate)
            if handle is not None:
                payload = json.loads(handle.read())
                merged.update({k: v for k, v in payload.items() if k != "frames"})
                frames.extend(payload.get("frames", []))
    merged["frames"] = frames
    return merged
