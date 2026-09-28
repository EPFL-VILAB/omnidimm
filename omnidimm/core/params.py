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
"""Default sampling parameters for each modality."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

#: Per-target-modality sampler settings. Anything absent falls back to `FALLBACK`.
STEP_PARAMS: Dict[str, Dict[str, Any]] = {
    "mesh_cube3d": {"decoding_steps": 32, "temps": 0.01, "cfg_scales": 3.0},
    "image_cosmos": {"decoding_steps": 24, "temps": 0.35, "cfg_scales": 3.0},
    # Cold, because the 448 head upsamples an image that already exists.
    "image_cosmos_448": {"decoding_steps": 32, "temps": 0.01, "cfg_scales": 2.0},
    "trellis": {"decoding_steps": 24, "temps": 0.05, "cfg_scales": 2.5},
}

#: Used for a target with no entry above. Same values `worker_steer.step_params` defaults to.
FALLBACK: Dict[str, Any] = {"decoding_steps": 24, "temps": 0.1, "cfg_scales": 3.0}


def from_config(node: Mapping[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """`(table, fallback)` as plain dicts, from a composed `sampler_params` node."""
    table = {
        str(base): {str(k): v for k, v in values.items()}
        for base, values in node["per_target"].items()
    }
    return table, {str(k): v for k, v in node["fallback"].items()}


def params_for(
    base: str,
    overrides: Optional[Mapping[str, Any]] = None,
    table: Optional[Mapping[str, Mapping[str, Any]]] = None,
    fallback: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The sampler settings for one target modality, with `overrides` applied last."""
    if table is None:
        table = STEP_PARAMS
    if fallback is None:
        fallback = FALLBACK
    settings = dict(table.get(base, fallback))
    if overrides:
        settings.update(overrides)
    return settings
