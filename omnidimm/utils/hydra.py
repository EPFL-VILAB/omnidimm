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
from omegaconf import OmegaConf
from .misc import generate_uint15_hash


def register_custom_resolvers():
    # Idempotent: safe to call repeatedly even from a forked / restarted worker
    # (e.g. ZeroGPU re-spawns the inference process and our singleton ends up
    # initializing twice). OmegaConf raises ValueError when the same resolver
    # is registered without replace=True.
    OmegaConf.register_new_resolver("hash", lambda x: generate_uint15_hash(x), replace=True)
    OmegaConf.register_new_resolver(
        "sorted_join", lambda x, y: OmegaConf.create(sorted(list(set(x) | set(y)))), replace=True,
    )
    # Pass empty dictionary as a second argument to make it safer and avoid running malicious code.
    OmegaConf.register_new_resolver("eval", lambda x: eval(x, {}), replace=True)
