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
"""Per-modality codecs: tokens in, tokens out.

    base.py   the `Tokenizer` interface — `tokenize`, `decode_tokens`, `is_loaded`.
    loader.py `load_modality_tokenizer(modality)`: fetch what a codec needs, then load it.
    hub.py    `load_from_config(cfg, device)`: instantiate a codec and check it loaded.

Inference only. A config here describes weights to load, never a training run to launch.

`nn/` holds the blocks several of them share (vqvae, quantizer, unet, uvit, vit, divae).
"""
