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
"""Launch OmniDiMM training from the repository root."""

from __future__ import annotations

from typing import Sequence

from omnidimm.train import main as _main


def main(argv: Sequence[str] | None = None) -> None:
    """Delegate to the package training entry point."""
    _main(argv)


if __name__ == "__main__":
    main()
