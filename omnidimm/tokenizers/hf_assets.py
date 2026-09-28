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
"""Download tokenizer checkpoints and resolve Hugging Face asset paths."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


DEFAULT_TOKENIZERS_REPO = "EPFL-VILAB/OmniDiMM-tokenizers"
DEFAULT_TRELLIS_GS_DECODER_REPO = "microsoft/TRELLIS-image-large"
DEFAULT_TRELLIS_GS_DECODER_FILE = "ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors"

# ULIP-2 encoder for XYZRGB points, hosted in a Hugging Face dataset repository.
DEFAULT_ULIP_REPO = "SFXX/ulip"
DEFAULT_ULIP_FILE = (
    "ULIP-2/pretrained_models/"
    "ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt"
)

# Download checkpoints, Blender scenes, and retrieval indices.
_TOKENIZER_SUITE_PATTERNS = ("*.pth", "*.safetensors", "*.ckpt", "*.blend", "*.idx", "*.pkl")


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class TokenizerAssetPaths:
    """Where the snapshot landed plus the trellis decoder file (if downloaded)."""

    tokenizers_dir: Path
    trellis_gs_decoder: Optional[Path]


def ensure_tokenizer_checkpoints(
    target_dir: Path | str | None = None,
    repo_id: Optional[str] = None,
    allow_patterns: Iterable[str] = _TOKENIZER_SUITE_PATTERNS,
    token: Optional[str] = None,
    include_trellis_gs_decoder: bool = True,
    max_workers: Optional[int] = None,
) -> TokenizerAssetPaths:
    """Download tokenizer checkpoints and optional TRELLIS decoder weights.

    Args:
        target_dir: Destination directory; defaults to the configured asset cache.
        repo_id: Hugging Face repository; defaults to the OmniDiMM tokenizer suite.
        allow_patterns: File patterns to download.
        token: Hugging Face access token; defaults to HF_TOKEN.
        include_trellis_gs_decoder: Also download the TRELLIS Gaussian decoder.
        max_workers: Number of parallel download workers.

    Returns:
        Paths to the tokenizer directory and optional TRELLIS decoder.
    """
    repo_id = repo_id or os.environ.get("OMNIDIMM_TOKENIZERS_REPO", DEFAULT_TOKENIZERS_REPO)
    if target_dir is None:
        target_dir = os.environ.get("OMNIDIMM_TOKENIZERS_DIR")
    if target_dir is None:
        asset_root = Path(
            os.environ.get("OMNIDIMM_ASSET_DIR")
            or os.environ.get("OMNIDIMM_CACHE")
            or Path.home() / ".cache" / "omnidimm"
        )
        target_dir = asset_root / "tokenizer_checkpoints"
    target_dir = Path(target_dir)
    token = token or os.environ.get("HF_TOKEN")

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "huggingface_hub is required for HF tokenizer download. "
            "`pip install huggingface_hub` or pass --no-hf to opt out.",
        ) from exc

    if max_workers is None:
        env_workers = os.environ.get("OMNIDIMM_TOKENIZERS_MAX_WORKERS")
        max_workers = int(env_workers) if env_workers else None

    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        local_dir=str(target_dir),
        allow_patterns=list(allow_patterns),
        # Only override when asked — passing None would replace the Hub's default with None.
        **({"max_workers": max_workers} if max_workers else {}),
    )
    os.environ["OMNIDIMM_TOKENIZERS_DIR"] = str(target_dir)

    trellis_gs: Optional[Path] = None
    if include_trellis_gs_decoder:
        trellis_dir = target_dir / "trellis"
        trellis_dir.mkdir(parents=True, exist_ok=True)
        trellis_gs = trellis_dir / Path(DEFAULT_TRELLIS_GS_DECODER_FILE).name
        if not trellis_gs.exists():
            downloaded = hf_hub_download(
                repo_id=os.environ.get(
                    "OMNIDIMM_TRELLIS_GS_DECODER_REPO",
                    DEFAULT_TRELLIS_GS_DECODER_REPO,
                ),
                filename=os.environ.get(
                    "OMNIDIMM_TRELLIS_GS_DECODER_FILE",
                    DEFAULT_TRELLIS_GS_DECODER_FILE,
                ),
                repo_type="model",
            )
            shutil.copy(downloaded, trellis_gs)

    return TokenizerAssetPaths(tokenizers_dir=target_dir, trellis_gs_decoder=trellis_gs)


def ensure_ulip_backbone(
    root: Path | str | None = None,
    destination: Path | str | None = None,
    repo_id: Optional[str] = None,
    filename: Optional[str] = None,
) -> Optional[Path]:
    """Return the ULIP-2 checkpoint path, or None if downloading is disabled or fails."""
    override = os.environ.get("OMNIDIMM_ULIP_CHECKPOINT")
    if override:
        return Path(override) if Path(override).is_file() else None

    if destination is None:
        base = Path(root or os.environ.get("OMNIDIMM_ROOT", ".")) / "ulip_checkpoints"
        destination = base / Path(filename or DEFAULT_ULIP_FILE).name
    destination = Path(destination)
    if destination.is_file():
        return destination
    if _truthy(os.environ.get("OMNIDIMM_DISABLE_HF_ASSET_DOWNLOAD")):
        return None

    try:
        from huggingface_hub import hf_hub_download

        fetched = hf_hub_download(
            repo_id=repo_id or os.environ.get("OMNIDIMM_ULIP_REPO", DEFAULT_ULIP_REPO),
            filename=filename or os.environ.get("OMNIDIMM_ULIP_FILE", DEFAULT_ULIP_FILE),
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN"),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[hf_assets] ULIP-2 backbone fetch failed: {exc}; relying on local paths.")
        return None

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(fetched, destination)
    return destination


def maybe_fetch_tokenizer_suite(root: Path | str) -> Optional[TokenizerAssetPaths]:
    """Return tokenizer asset paths when enabled, fetching the suite if absent."""
    if not _truthy(os.environ.get("OMNIDIMM_USE_HF_TOKENIZERS")):
        return None
    target = Path(root) / "tokenizer_checkpoints"
    # Already populated? (Heuristic: any safetensors/.pth/.ckpt under it.)
    if target.is_dir() and any(
        target.rglob(pat) for pat in ("*.safetensors", "*.pth", "*.ckpt")
    ):
        return TokenizerAssetPaths(tokenizers_dir=target, trellis_gs_decoder=None)
    try:
        return ensure_tokenizer_checkpoints(target_dir=target)
    except Exception as exc:  # noqa: BLE001
        # Don't fail the run on network errors — the user may have local mounts.
        print(f"[hf_assets] tokenizer suite fetch failed: {exc}; relying on local paths.")
        return None


def resolve_hf_uri(checkpoint_uri: str) -> str:
    """Download an hf:// asset and return its local path; leave other paths unchanged."""
    if not checkpoint_uri.startswith("hf://"):
        return checkpoint_uri
    rest = checkpoint_uri[len("hf://"):]
    parts = rest.split("/")
    if len(parts) < 3:
        raise ValueError(
            f"Bad hf:// URI {checkpoint_uri!r}: expected hf://<owner>/<repo>/<path>, "
            f"got {len(parts)} segments.",
        )
    repo_id = "/".join(parts[:2])
    filename = "/".join(parts[2:])
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "huggingface_hub is required for hf:// URIs. `pip install huggingface_hub`.",
        ) from exc
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        token=os.environ.get("HF_TOKEN"),
    )
