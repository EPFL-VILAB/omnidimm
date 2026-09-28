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
"""Reading images in, and converting arrays out."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def read_image(image: Any) -> Any:
    """Whatever the caller passed as an image -> RGB PIL. Path, PIL, ndarray or tensor."""
    import numpy as np
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        array = image if image.dtype == np.uint8 else (image * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    try:
        import torch
    except ModuleNotFoundError:  # pragma: no cover — torch is present wherever this path runs
        torch = None
    if torch is not None and isinstance(image, torch.Tensor):
        array = image.detach().cpu().numpy()
        if array.ndim == 3 and array.shape[0] in (1, 3):
            array = array.transpose(1, 2, 0)
        return Image.fromarray(array.astype(np.uint8)).convert("RGB")
    raise TypeError(f"cannot read an image from {type(image).__name__}")


def to_pil(array: Any) -> Any:
    """A decoder's `(H, W, C)` / `(H, W)` array -> PIL, values assumed already in 0..255."""
    import numpy as np
    from PIL import Image

    data = np.asarray(array)
    data = data if data.dtype == np.uint8 else np.clip(data, 0, 255).astype(np.uint8)
    if data.ndim == 3 and data.shape[2] == 4:
        return Image.fromarray(data, mode="RGBA").convert("RGB")
    if data.ndim == 2:
        return Image.fromarray(data, mode="L")
    return Image.fromarray(data)
