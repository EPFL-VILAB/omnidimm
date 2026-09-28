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
"""Training the 4M transformer.

    ddp.py   `slmm/trainers/fm_trainer.py` — the DDP trainer named by every `conf/4m_config*.yaml`.
    fsdp.py  `slmm/trainers/fsdp2_fm_trainer.py` — the same loop under FSDP2, for the 1B configs.

Both subclass `omnidimm.training.base.BaseTrainer`.
"""
