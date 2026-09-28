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
"""Abstract base class template for modality-specific data parsers."""

from abc import ABC, abstractmethod
from typing import Optional, TypeAlias, TypeVar

import open3d as o3d

GeometryInput: TypeAlias = o3d.geometry.TriangleMesh | o3d.geometry.PointCloud | str
GeometryOutput = TypeVar("GeometryOutput", o3d.geometry.TriangleMesh, str)


class ModalityBase(ABC):
    """Abstract base class for modality-specific data parsers."""

    @abstractmethod
    def __init__(self, config) -> None:
        self.config = config  # Modality-specific configuration

    @abstractmethod
    def generate(self, geom_in: GeometryInput, **kwargs) -> GeometryOutput:
        """Generate the modality for a given input."""
        pass

    @abstractmethod
    def save(self, geometry: GeometryOutput, path: str) -> Optional[str]:
        """Save the modality to a file."""
        pass

    @abstractmethod
    def load(self, path: str) -> GeometryOutput:
        """Load the modality from a file."""
        pass
