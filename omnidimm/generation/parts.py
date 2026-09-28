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
"""Part decomposition: the partfield feature field -> k coloured parts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

#: The k range the website's part slider ships. k=1 is not clustering.
DEFAULT_KS: Tuple[int, ...] = tuple(range(2, 11))

#: How deep the agglomerative hierarchy is built before slicing it at `k`.
MAX_NUM_CLUSTERS = 50

#: RGB quantisation when grouping faces into parts.
COLOUR_TOL = 8

#: Preferred geometry sources for the partfield.
MESH_SOURCES: Tuple[str, ...] = ("mesh_cube3d", "sdf_64", "voxel_grid_3dvqvae", "nerf_outputs")

#: Points sampled on that mesh for the feature cloud. `ObjaversePartFieldDataset.pc_num_pts`.
POINT_SAMPLES = 100_000


@dataclass
class Parts:
    """One k: the coloured mesh, and it split into per-part geometry."""

    k: int
    mesh: Any
    pieces: List[Any] = field(default_factory=list)

    def scene(self, name_prefix: str = "part") -> Any:
        """The pieces as a `trimesh.Scene` with stable names, ready to explode in a viewer."""
        import trimesh

        scene = trimesh.Scene()
        for index, piece in enumerate(self.pieces):
            scene.add_geometry(piece, geom_name=f"{name_prefix}_{index:03d}")
        return scene


@dataclass
class Decomposition:
    """Everything the part pipeline produces for one object."""

    coloured: Any
    features: Any
    parts: Dict[int, Parts] = field(default_factory=dict)
    #: Written by `write`, so a caller can hand the whole thing to a viewer.
    files: Dict[str, str] = field(default_factory=dict)

    def write(self, out_dir: str, point_cloud: bool = True) -> Dict[str, str]:
        """Write the feature mesh, per-k meshes, and per-k scenes."""
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)
        written: Dict[str, str] = {}

        features_path = directory / "mesh_partfeatures.glb"
        self.coloured.export(str(features_path))
        written["features"] = str(features_path)

        if point_cloud:
            cloud = point_cloud_glb(self.coloured, str(directory / "partfield_pointcloud.glb"))
            if cloud:
                written["point_cloud"] = cloud

        for k, parts in sorted(self.parts.items()):
            mesh_path = directory / f"parts_k{k:02d}.glb"
            parts.mesh.export(str(mesh_path))
            written[f"parts_k{k:02d}"] = str(mesh_path)
            if parts.pieces:
                scene_path = directory / f"parts_scene_k{k:02d}.glb"
                parts.scene().export(str(scene_path))
                written[f"parts_scene_k{k:02d}"] = str(scene_path)

        self.files.update(written)
        return written


def decompose(
    planes: Any,
    mesh: Any,
    ks: Sequence[int] = DEFAULT_KS,
    max_num_clusters: int = MAX_NUM_CLUSTERS,
    colour_tol: int = COLOUR_TOL,
    by_component: bool = False,
    clean: bool = True,
) -> Decomposition:
    """The partfield triplane + a mesh -> k part-coloured meshes."""
    if any(k < 2 for k in ks):
        raise ValueError(f"k must be >= 2 (k=1 is no clustering); got {sorted(ks)}")

    from ..blender.run import remove_small_components
    # `partfield_dataset` lives on the data side because it builds a labelling dataset.
    from ..data.labelling.fields import partfield_dataset

    geometry = remove_small_components(mesh, keep_largest=False) if clean else mesh

    dataset = partfield_dataset(load_model=False)
    tensor = _as_planes(planes)
    if tensor.dim() == 5:  # (1, 3, C, H, W) -> (3, C, H, W)
        tensor = tensor[0]
    coloured, features = dataset.mesh_part_features(
        tensor.to(dataset.accel_device), geometry, n_point_per_face=1,
    )

    out = Decomposition(coloured=coloured, features=np.asarray(features))
    # One dendrogram for every k, not one per k. See `hierarchy`.
    labels_per_k = hierarchy(features, geometry, ks, max_num_clusters=max_num_clusters)
    for k in ks:
        out.parts[k] = _parts_from_labels(
            labels_per_k[k], geometry, k, colour_tol=colour_tol, by_component=by_component,
        )
    return out


def hierarchy(
    features: Any,
    mesh: Any,
    ks: Sequence[int],
    max_num_clusters: int = MAX_NUM_CLUSTERS,
) -> Dict[int, np.ndarray]:
    """Return face labels for each requested part count from one clustering hierarchy."""
    from sklearn.cluster import AgglomerativeClustering
    from omnidimm.tokenizers.partfield.adapted_partfield.run_part_clustering import (
        construct_face_adjacency_matrix_facemst,
        hierarchical_clustering_labels,
    )

    point_feat = np.asarray(features)
    point_feat = point_feat / np.linalg.norm(point_feat, axis=-1, keepdims=True)
    adjacency = construct_face_adjacency_matrix_facemst(mesh.faces, mesh.vertices, with_knn=True)
    clustering = AgglomerativeClustering(connectivity=adjacency, n_clusters=1).fit(point_feat)
    levels = hierarchical_clustering_labels(
        clustering.children_, point_feat.shape[0], max_cluster=max_num_clusters,
    )
    out: Dict[int, np.ndarray] = {}
    for k in ks:
        index = max_num_clusters - k
        if not 0 <= index < len(levels):
            raise ValueError(
                f"k={k} is outside the dendrogram: max_num_clusters={max_num_clusters} gives "
                f"{len(levels)} level(s), so k must be in "
                f"[{max_num_clusters - len(levels) + 1}, {max_num_clusters}]"
            )
        out[k] = np.asarray(levels[index])
    return out


def _parts_from_labels(
    labels: np.ndarray,
    mesh: Any,
    k: int,
    colour_tol: int = COLOUR_TOL,
    by_component: bool = False,
) -> Parts:
    """Per-face labels -> a colour-per-part mesh and its pieces."""
    from omnidimm.tokenizers.partfield.utils import mesh_with_labels_to_ply, prepare_mesh_no_bleed

    part_mesh = mesh_with_labels_to_ply(mesh.vertices, mesh.faces, labels)
    # Otherwise the GLB interpolates face colours across shared vertices and part edges smear.
    part_mesh = prepare_mesh_no_bleed(part_mesh)
    return Parts(k=k, mesh=part_mesh, pieces=split(part_mesh, colour_tol, by_component))


def _as_planes(planes: Any) -> Any:
    """The partfield feature planes as a float32 CPU tensor, from a tensor or an array."""
    import torch

    if isinstance(planes, torch.Tensor):
        return planes.detach().to(device="cpu", dtype=torch.float32)
    return torch.as_tensor(np.asarray(planes, dtype=np.float32))


def cluster(
    features: Any,
    mesh: Any,
    k: int,
    max_num_clusters: int = MAX_NUM_CLUSTERS,
    colour_tol: int = COLOUR_TOL,
    by_component: bool = False,
) -> Parts:
    """Cluster part features with the upstream implementation."""
    from omnidimm.tokenizers.partfield.data import ObjaversePartFieldDataset
    from omnidimm.tokenizers.partfield.utils import prepare_mesh_no_bleed

    _labels, part_mesh = ObjaversePartFieldDataset.cluster_features_agglomerative(
        np.asarray(features), gt=mesh, n_clusters=k, max_num_clusters=max_num_clusters,
    )
    # Otherwise the GLB interpolates face colours across shared vertices and part edges smear.
    part_mesh = prepare_mesh_no_bleed(part_mesh)
    return Parts(k=k, mesh=part_mesh, pieces=split(part_mesh, colour_tol, by_component))


def split(mesh: Any, colour_tol: int = COLOUR_TOL, by_component: bool = False) -> List[Any]:
    """One submesh per face colour, optionally split again per connected component."""
    import trimesh

    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected a trimesh.Trimesh, got {type(mesh).__name__}")
    if mesh.visual is None:
        raise ValueError("mesh carries no colours, so it cannot be split into parts")

    if mesh.visual.kind == "face":
        face_colours = mesh.visual.face_colors[:, :4]
    elif mesh.visual.kind == "vertex":
        face_colours = mesh.visual.vertex_colors[:, :4][mesh.faces].mean(axis=1).astype(np.uint8)
    else:
        raise ValueError(f"unsupported visual kind {mesh.visual.kind!r}")

    keys = (face_colours // colour_tol) * colour_tol if colour_tol > 0 else face_colours
    pieces: List[Any] = []
    for colour in np.unique(keys, axis=0):
        indices = np.where(np.all(keys == colour, axis=1))[0]
        if len(indices) == 0:
            continue
        piece = mesh.submesh([indices], append=True, repair=False)
        pieces.extend(piece.split(only_watertight=False) if by_component else [piece])
    return pieces


def point_cloud_glb(
    mesh: Any,
    destination: str,
    samples: int = 20000,
    point_size: float = 0.004,
    seed: int = 0,
) -> Optional[str]:
    """The coloured mesh as a cube-per-point cloud, matching the any-to-any grid's partfield cell.
    """
    import trimesh

    try:
        positions, face_indices = trimesh.sample.sample_surface(
            mesh, samples, seed=seed,
        ) if _accepts_seed() else trimesh.sample.sample_surface(mesh, samples)
        colours = _face_colours(mesh)[face_indices][:, :3]
        diagonal = float(np.linalg.norm(mesh.extents)) or 1.0
        half = point_size * diagonal
        box = trimesh.creation.box(extents=(half * 2, half * 2, half * 2))
        vertices, faces, vertex_colours = [], [], []
        for index, (centre, colour) in enumerate(zip(positions, colours)):
            vertices.append(box.vertices + centre)
            faces.append(box.faces + index * len(box.vertices))
            vertex_colours.append(np.tile(colour, (len(box.vertices), 1)))
        cloud = trimesh.Trimesh(
            vertices=np.concatenate(vertices),
            faces=np.concatenate(faces),
            vertex_colors=np.concatenate(vertex_colours).astype(np.uint8),
            process=False,
        )
        cloud.export(destination)
        return destination
    except Exception as exc:  # noqa: BLE001 — a missing preview must not lose the parts
        from loguru import logger

        logger.warning(f"partfield point cloud skipped: {type(exc).__name__}: {exc}")
        return None


def _accepts_seed() -> bool:
    import inspect

    import trimesh

    return "seed" in inspect.signature(trimesh.sample.sample_surface).parameters


# --------------------------------------------------------------------------- the feature cloud

def feature_point_cloud(planes: Any, mesh: Any, destination: str,
                        num_points: int = POINT_SAMPLES) -> str:
    """Build the partfield render input from PCA-coloured points on `mesh`."""
    from plyfile import PlyData
    from omnidimm.tokenizers.partfield.data import ObjaversePartFieldDataset

    tensor = _as_planes_on_device(planes)
    points = ObjaversePartFieldDataset.sample_points_for_planes(mesh, num_points)
    element, _features = ObjaversePartFieldDataset.get_point_cloud_part_features(
        tensor, points.to(tensor),
    )
    PlyData([element], text=True).write(str(destination))
    return str(destination)


def _as_planes_on_device(planes: Any) -> Any:
    """`(3, C, H, W)` float tensor, left on its own device. See `_as_planes` for the CPU variant."""
    import torch

    tensor = planes if isinstance(planes, torch.Tensor) else torch.as_tensor(np.asarray(planes))
    tensor = tensor.detach().float()
    return tensor[0] if tensor.dim() == 5 else tensor


def planes_from(result: Any) -> Optional[Any]:
    """The partfield feature planes out of a `Result`, or None if the chain has no partfield."""
    decoded = _step_value(result, "partfield", "decoded")
    raw = getattr(decoded, "raw", None) if decoded is not None else None
    if raw is None:
        raw = _step_value(result, "partfield", "raw")
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        for key in ("data", "images"):
            if key in raw:
                return raw[key]
        raise ValueError(
            f"the partfield decode produced {sorted(raw)} — none of which is the feature plane "
            f"tensor the clustering and the point cloud need."
        )
    return raw


def mesh_from(result: Any, sources: Sequence[str] = MESH_SOURCES) -> Optional[Any]:
    """Return the first available geometry for part decomposition, or ``None``."""
    for modality in sources:
        decoded = _step_value(result, modality, "decoded")
        if decoded is not None and getattr(decoded, "meshes", None):
            meshes = [m for m in decoded.meshes if len(getattr(m, "vertices", ())) > 0]
            if meshes:
                return meshes[0]
    return None


def _step_value(result: Any, modality: str, attribute: str) -> Any:
    """Return the latest generated value for a modality and attribute, or ``None``."""
    for step in reversed(getattr(result, "steps", ())):
        payload = getattr(step, attribute, {})
        if isinstance(payload, Mapping) and modality in payload:
            return payload[modality]
    return None


def _face_colours(mesh: Any) -> np.ndarray:
    if mesh.visual.kind == "face":
        return np.asarray(mesh.visual.face_colors)
    return np.asarray(mesh.visual.vertex_colors)[mesh.faces].mean(axis=1).astype(np.uint8)


