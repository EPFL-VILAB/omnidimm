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
"""Raw asset -> per-modality label, and the `generation` chain's `Labeller` seam."""

from . import fields as _fields  # noqa: F401  — imported for the side effect of registering
from . import mesh as _mesh      # noqa: F401
from . import structured as _structured  # noqa: F401
from . import trellis as _trellis  # noqa: F401
from . import volumes as _volumes  # noqa: F401
from .runner import PREPARE, MeshLabeller, labels, register_all

#: The families, in the order `__init__` imports them.
FAMILIES = (_mesh, _volumes, _fields, _structured, _trellis)

__all__ = ["PREPARE", "FAMILIES", "MeshLabeller", "labels", "register_all"]
