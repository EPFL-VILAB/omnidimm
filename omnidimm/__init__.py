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
"""OmniDiMM — scene/object-level 3D multimodal foundation model."""

import os

# Legacy environment variable prefix.
_LEGACY_PREFIX = "SLMM_"

_NEW_PREFIX = "OMNIDIMM_"


def adopt_legacy_env(environ=None):
    """Copy legacy SLMM_ environment settings, keeping existing OMNIDIMM_ values."""
    env = os.environ if environ is None else environ
    adopted = []
    for legacy in [key for key in env if key.startswith(_LEGACY_PREFIX)]:
        current = _NEW_PREFIX + legacy[len(_LEGACY_PREFIX) :]
        if current not in env:
            env[current] = env[legacy]
            adopted.append(current)
    return adopted


adopt_legacy_env()
