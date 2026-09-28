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
"""Load tokenizer checkpoints and report key and shape mismatches.

The diagnostic loader reports key and shape mismatches instead of failing with
an unstructured load error.

The diagnostic loader compares key sets and shapes and can perform a partial
load when the caller allows it.

Usage::

    from omnidimm.tokenizers._loading import load_checkpoint_with_diagnostics

    res = load_checkpoint_with_diagnostics(model, checkpoint_path)
    if res.shape_mismatches:
        raise RuntimeError(f"Checkpoint architecture drift; refusing to load: {res}")
    if res.missing_keys:
        # Optional: warn but continue. The model's missing-key params keep
        # their initialised values; OK for finetune-from-pretrained.
        ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import torch
from loguru import logger


@dataclass
class LoadResult:
    """Outcome of a checkpoint load + state-dict diff."""

    checkpoint_path: str
    n_loaded: int
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)
    shape_mismatches: List[Tuple[str, tuple, tuple]] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not (self.missing_keys or self.unexpected_keys or self.shape_mismatches)

    def summarize(self) -> str:
        lines = [f"Checkpoint: {self.checkpoint_path}",
                 f"  loaded: {self.n_loaded} tensors"]
        if self.missing_keys:
            preview = self.missing_keys[:5]
            more = f" (+{len(self.missing_keys) - 5} more)" if len(self.missing_keys) > 5 else ""
            lines.append(f"  missing in ckpt: {len(self.missing_keys)} {preview}{more}")
        if self.unexpected_keys:
            preview = self.unexpected_keys[:5]
            more = f" (+{len(self.unexpected_keys) - 5} more)" if len(self.unexpected_keys) > 5 else ""
            lines.append(f"  unexpected in ckpt: {len(self.unexpected_keys)} {preview}{more}")
        if self.shape_mismatches:
            for name, model_shape, ckpt_shape in self.shape_mismatches[:5]:
                lines.append(f"  shape mismatch: {name}  model={model_shape}  ckpt={ckpt_shape}")
            if len(self.shape_mismatches) > 5:
                lines.append(f"  ... +{len(self.shape_mismatches) - 5} more shape mismatches")
        return "\n".join(lines)


def _read_state_dict(path: str | Path) -> dict:
    """Read a .safetensors or .pth checkpoint into a flat tensor dict."""
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    # Common nesting: {"model": <state_dict>, "epoch": ..., ...}
    if isinstance(blob, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in blob and isinstance(blob[key], dict):
                inner = blob[key]
                # Sanity: does it look like a state dict (str → Tensor)?
                if all(isinstance(v, torch.Tensor) for v in inner.values()):
                    return inner
        if all(isinstance(v, torch.Tensor) for v in blob.values()):
            return blob
    raise ValueError(
        f"Could not extract a state_dict from {path!r} — unrecognised checkpoint layout.",
    )


def load_checkpoint_with_diagnostics(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    strict_on_shape: bool = True,
    log: bool = True,
) -> LoadResult:
    """Load a checkpoint into ``model``, returning a structured diff result.

    Args:
        model: target ``torch.nn.Module`` (or trainer carrying one).
        checkpoint_path: path to ``.safetensors`` or ``.pth``.
        strict_on_shape: when True (default), raise ``RuntimeError`` if any
            tensor's shape mismatches what the model expects. Missing /
            unexpected keys never raise — they're just reported. Set False
            if you want a "best-effort partial load" (e.g. the demo's
            finetuned-overlay path).
        log: emit the result summary via ``loguru``.
    """
    state_dict = _read_state_dict(checkpoint_path)
    target_state = model.state_dict()
    target_keys = set(target_state.keys())
    ckpt_keys = set(state_dict.keys())

    missing = sorted(target_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - target_keys)
    shape_mismatches: List[Tuple[str, tuple, tuple]] = []

    # Build a clean-shape state dict from the intersection.
    aligned: dict = {}
    for key in target_keys & ckpt_keys:
        ckpt_tensor = state_dict[key]
        target_tensor = target_state[key]
        if tuple(ckpt_tensor.shape) != tuple(target_tensor.shape):
            shape_mismatches.append(
                (key, tuple(target_tensor.shape), tuple(ckpt_tensor.shape)),
            )
            continue
        aligned[key] = ckpt_tensor

    res = LoadResult(
        checkpoint_path=str(checkpoint_path),
        n_loaded=len(aligned),
        missing_keys=missing,
        unexpected_keys=unexpected,
        shape_mismatches=shape_mismatches,
    )

    if log and not res.is_clean:
        logger.warning("Tokenizer checkpoint diff:\n" + res.summarize())
    elif log:
        logger.info(f"Tokenizer checkpoint clean load: {res.n_loaded} tensors from {checkpoint_path}")

    if strict_on_shape and shape_mismatches:
        raise RuntimeError(
            "Refusing to load checkpoint due to shape mismatch(es) — pass "
            "`strict_on_shape=False` to force a partial load.\n"
            + res.summarize(),
        )

    incompatible = model.load_state_dict(aligned, strict=False)
    # We've already built `aligned` from the intersection so PyTorch's own
    # missing/unexpected lists should be subsets of ours; warn if they
    # diverge unexpectedly.
    if log and (incompatible.missing_keys or incompatible.unexpected_keys):
        if set(incompatible.missing_keys) - set(missing) or set(incompatible.unexpected_keys) - set(unexpected):
            logger.warning(
                "load_state_dict reported mismatches not seen in our diff:\n"
                f"  missing: {incompatible.missing_keys}\n"
                f"  unexpected: {incompatible.unexpected_keys}",
            )
    return res
