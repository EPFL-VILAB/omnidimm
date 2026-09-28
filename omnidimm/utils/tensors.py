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
"""Tensor and module plumbing: unwrap a payload, move it to a device, add a batch dimension."""

from __future__ import annotations

from typing import Any, Dict, Mapping


def unwrap(model: Any) -> Any:
    """A DDP-wrapped module's `.module`, or the model itself."""
    return getattr(model, "module", model)


def to_device(payload: Mapping[str, Any], device: Any) -> Dict[str, Any]:
    """Move every tensor value to `device`, leaving everything else alone."""
    import torch

    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in payload.items()
    }
