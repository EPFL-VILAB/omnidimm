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
"""The two Blender scripts, reached by path and run as subprocesses — never imported.

They `import bpy` and execute inside Blender's own interpreter, so `renders.py` and `trellis.py`
resolve them as files. Copied byte-for-byte from `slmm/data/labelling/` and kept that way on purpose:
a newly labelled object is only comparable to the training shards if the same script rendered it.
"""
