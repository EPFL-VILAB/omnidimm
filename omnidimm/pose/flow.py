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
"""Sample camera directions and image rotations with flow matching."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Output dimensions for the position and roll flow targets.
TARGET_DIM = {"position": 3, "roll": 2}


def target_dim(kind: str) -> int:
    if kind not in TARGET_DIM:
        raise ValueError(f"pipeline A predicts {sorted(TARGET_DIM)}, not {kind!r}")
    return TARGET_DIM[kind]


def decode_direction(pred: torch.Tensor) -> torch.Tensor:
    """Normalize a position sample into a camera direction."""
    return F.normalize(pred[..., :3], dim=-1)


def decode_roll_deg(pred: torch.Tensor) -> torch.Tensor:
    """Decode a two-value roll sample into degrees."""
    return torch.rad2deg(torch.atan2(pred[..., 1], pred[..., 0]))


def circular_error_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute a wrapped signed angular error in degrees."""
    return torch.remainder(a - b + 180.0, 360.0) - 180.0


@torch.no_grad()
def sample(model, batch: dict, dim: int, steps: int = 50, num_samples: int = 1) -> torch.Tensor:
    """Draw (B, num_samples, dim) flow samples with Heun integration."""
    seq, pooled = model.encode_cond(batch)
    batch_size, device = pooled.shape[0], pooled.device
    cond = (seq.repeat_interleave(num_samples, dim=0),
            pooled.repeat_interleave(num_samples, dim=0))
    n = batch_size * num_samples
    x = torch.randn(n, dim, device=device)
    dt = 1.0 / steps
    for step in range(steps):
        t = torch.full((n,), step * dt, device=device)
        velocity = model.velocity(x, t, cond)
        t_next = torch.full((n,), (step + 1) * dt, device=device)
        velocity_next = model.velocity(x + dt * velocity, t_next, cond)
        x = x + dt * 0.5 * (velocity + velocity_next)
    return x.reshape(batch_size, num_samples, dim)
