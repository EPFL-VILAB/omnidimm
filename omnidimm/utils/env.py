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
"""Read boolean flags from environment variables."""

from __future__ import annotations

import os

#: What counts as on.
TRUE = frozenset({"1", "true", "yes", "on"})


def env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in TRUE
