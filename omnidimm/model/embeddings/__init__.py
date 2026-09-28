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
"""One embedder per modality `type`: `encoder.py` on the way in, `decoder.py` on the way out.

Which class a modality gets is a `_target_` in `conf/modalities.yaml`, keyed off the `type` taxonomy in
`core/modalities.py`. `decoder.py` inherits from `encoder.py` — same patching and positional encoding,
plus `forward_embed` and `to_logits`.
"""
