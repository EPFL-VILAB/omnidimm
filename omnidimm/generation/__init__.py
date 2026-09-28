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
"""Shared addresses, chain specs, plans, and sampling defaults."""

from ..core.address import Addr, METADATA_FIELDS, RESOLUTION_LEVELS, TEXT_LEVELS, tokens
from ..core.modalities import TEXT_TYPES, VIEW_DEPENDENT_TYPES, is_text_modality, is_view_dependent
from ..core.params import FALLBACK, STEP_PARAMS, params_for
from .plan import Capability, Plan, Run, plan
from .spec import AUTO, ChainSpec, Drop, Step, spread

__all__ = [
    "Addr",
    "METADATA_FIELDS",
    "RESOLUTION_LEVELS",
    "TEXT_LEVELS",
    "tokens",
    "TEXT_TYPES",
    "VIEW_DEPENDENT_TYPES",
    "is_text_modality",
    "is_view_dependent",
    "STEP_PARAMS",
    "FALLBACK",
    "params_for",
    "Capability",
    "Plan",
    "Run",
    "plan",
    "AUTO",
    "ChainSpec",
    "Drop",
    "Step",
    "spread",
]
