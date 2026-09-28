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
"""Instantiate and validate tokenizers from Hydra configs."""

from __future__ import annotations

from typing import Any, Optional

import torch
from hydra.utils import instantiate


def ensure_accelerate_state() -> bool:
    """Initialize Accelerate if installed; return whether it is available."""
    try:
        from accelerate.state import PartialState
    except ImportError:
        return False
    PartialState()
    return True


def load_from_config(cfg: Any, device: Any = None, modality: Optional[str] = None) -> Any:
    """Build a tokenizer from its config and prepare it for inference."""
    ensure_accelerate_state()
    tokenizer = instantiate(cfg.model)
    tokenizer = to_device(tokenizer, device, modality)
    require_loaded(tokenizer, modality)
    return tokenizer.eval() if hasattr(tokenizer, "eval") else tokenizer


def to_device(tokenizer: Any, device: Any, modality: Optional[str] = None) -> Any:
    """Move a tokenizer to device, leaving it in place if the move fails."""
    if device is None:
        return tokenizer
    try:
        return tokenizer.to(device)
    except Exception as exc:  # noqa: BLE001
        from loguru import logger

        logger.warning(f"tokenizer for {modality or '?'} did not accept .to({device}): {exc}")
        return tokenizer


def require_loaded(tokenizer: Any, modality: Optional[str] = None) -> None:
    """Raise if the tokenizer has not loaded its checkpoint."""
    if not getattr(tokenizer, "is_loaded", False):
        raise RuntimeError(
            f"{modality or type(tokenizer).__name__} did not load its checkpoint "
            f"(is_loaded is False) — check the config's checkpoint path"
        )


def rng_state() -> tuple:
    """Return the Python, NumPy, and PyTorch random generator states."""
    import random

    import numpy as np

    return (random.getstate(), np.random.get_state(), torch.get_rng_state())
