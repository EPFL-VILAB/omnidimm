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
"""Tokens back to artifacts. The contract is in `base.py`."""

from .base import (
    DECODERS,
    Context,
    Decoded,
    decode,
    decode_tokens,
    env_flag,
    unique_path,
    unwrap,
)

# Importing a family module is what registers its decoders (each calls `_register` at its bottom).
from . import images as _images          # noqa: E402
from . import latents as _latents        # noqa: E402
from . import retrieval as _retrieval    # noqa: E402
from . import sequences as _sequences    # noqa: E402
from . import volumes as _volumes        # noqa: E402

FAMILIES = (_images, _latents, _retrieval, _sequences, _volumes)

__all__ = [
    "DECODERS", "Context", "Decoded", "FAMILIES",
    "decode", "decode_tokens", "env_flag", "unique_path", "unwrap",
]
