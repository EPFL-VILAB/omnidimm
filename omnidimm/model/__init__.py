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
"""Category 3 — the 4M transformer itself.

    fm.py          the encoder/decoder transformer, `FourM`.
    embeddings/    one embedder per modality `type`, chosen by the taxonomy in `core/modalities.py`.
    sampler.py     `GenerationSampler`, including `generate_multi_guided`, which had no caller until
                   `generation/chain/guidance.py`.
    checkpoint.py  `load_fm_checkpoint`.
    blocks.py      the attention / MLP / norm blocks `fm.py` and `conf/model/4m_mup_1B.yaml` name.
    base.py        the `Embedding` / `EncoderEmbedding` / `DecoderEmbedding` bases.

Still to land: `train/` — `slmm/trainers/fm_trainer.py` -> ddp.py, `fsdp2_fm_trainer.py` -> fsdp.py,
`slmm/__main__.py` -> __main__.py. It belongs here rather than in `training/` because the concrete
trainer knows the model's loss, masking and FSDP wrap policy.
"""
