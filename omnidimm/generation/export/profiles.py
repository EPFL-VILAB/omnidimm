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
"""Which `.blend` scene and driver each 3D modality renders through, and which kinds are available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ...blender import discover as blender
from . import compress


@dataclass(frozen=True)
class RenderProfile:
    """How one modality is fed to Blender. Every field is an argument `run_script` receives."""

    #: `.blend` scene, or None for a modality that does not go through Blender.
    scene: Optional[str] = None
    #: The `post_processing/3D/render_*.py` driver.
    script: Optional[str] = None
    #: What feeds Blender, and in which file format.
    source: str = "mesh"
    #: Extra still-renderer flags.
    still_flags: Tuple[str, ...] = ()
    #: Whether the script can render from the generated cameras.
    supports_views: bool = True
    notes: str = ""


#: The render inputs `_blender_input` can produce. Each render script reads exactly one of them.
SOURCES: Tuple[str, ...] = ("mesh", "points", "point_ply", "image", "feature_points")


PROFILES: Dict[str, RenderProfile] = {
    "mesh_cube3d": RenderProfile(
        scene="mesh_base.blend",
        script="render_mesh_cube3d.py",
        source="mesh",
        notes=(
            "The peach look is fixed in the driver, not here: "
            "render_mesh_cube3d.py:35-37 pins MESH_MATERIAL_NAME='lambert3SG', "
            "MESH_SRGB_COLOR=(255,214,165) (#FFD6A5) and MESH_DIFFUSE_ROUGHNESS=0.3, and raises if "
            "the scene is missing that material. "
            "mesh_base.blend parents its lights to the Camera, so moving the camera moves the "
            "lights — override_camera must pin them at their authored world transforms. Judge "
            "exposure by clipped-white fraction, not mean luma."
        ),
    ),
    "voxel_grid_3dvqvae": RenderProfile(
        scene="voxels.blend",
        script="render_voxels.py",
        source="points",
        notes="The scene defines its own material; the driver scales each cube itself.",
    ),
    "sdf_64": RenderProfile(
        scene="sdf.blend",
        script="render_sdf.py",
        source="mesh",
        notes=(
            "sdf.blend's `distance_plane` geometry-node graph drives the visualisation off "
            "whatever Object Info input it gets; the imported .obj is the marching-cubes mesh."
        ),
    ),
    "nerf_outputs": RenderProfile(
        scene="nerf_grid.blend",
        script="render_nerf_outputs.py",
        source="point_ply",
        notes=(
            "The NeRF view uses the density point grid, not the surface. The .ply needs a "
            "per-vertex float `scale` so low-density cubes shrink; without it the object renders as "
            "a uniform solid block."
        ),
    ),
    "partfield": RenderProfile(
        scene="partfield.blend", script="render_partfield.py", source="feature_points",
        notes=(
            "The only profile whose input is a function of TWO decoded modalities. A feature field "
            "has no surface, so the render input is 100k points sampled on a mesh from elsewhere in "
            "the chain (see parts.MESH_SOURCES) coloured by PCA of the field at those points. The "
            "decoder's own output is the three-plane composite, which this scene does not read."
        ),
    ),
    "triplane": RenderProfile(
        scene="triplane_viz_tensorrt.blend",
        script="render_triplane.py",
        source="image",
        supports_views=False,
        notes=(
            "Not a surface model — a feature volume. The script textures the three orthogonal "
            "planes with the PCA composite. No --cameras-json: triplane is the one modality "
            "post_processing/render_any_to_any.sh marks supports_views=0."
        ),
    ),
    "trellis": RenderProfile(
        scene=None,             # CUDA splat renderer, no Blender
        still_flags=("--ply-transform", "yup"),
        notes=(
            "The only 3D modality that does NOT go through Blender: a CUDA splat renderer, plus "
            "OMNIDIMM_TRELLIS_PLY_ONLY for the .ply. The .ply is what the viewer loads and what `spz` "
            "compresses."
        ),
    ),
}



# --------------------------------------------------------------------------- kinds

#: What each artifact kind needs before it can be produced at full quality.
REQUIREMENTS: Dict[str, str] = {
    "png": "nothing beyond the decoder",
    "webp": "pillow with WebP support",
    "text": "nothing",
    "ply": "the TRELLIS decoder (CUDA splat path)",
    # The turntable the TRELLIS decoder renders with its own CUDA splat rasteriser. Trellis is the
    # one 3D modality with no `.blend` scene, so this is what "look at the splat" means for it.
    "video": "the TRELLIS decoder, without OMNIDIMM_TRELLIS_PLY_ONLY",
    "obj": "nothing — written by the decoder",
    "glb": "blender + the .blend scenes + post_processing/3D/",
    # PNG output: the scene camera plus one image per generated view. Reuse the GLB subprocess.
    "still": "blender + the .blend scenes + post_processing/3D/ (same call as glb)",
    "spz": f"the pinned {compress.CONFIG['spz']['converter_ref']} spz bindings",
    "decimated_glb": "open3d",
    "hits": "a built or downloaded retrieval index (faiss)",
    "provenance": "nothing",
    "inputs": "nothing — whatever the caller handed `conditions`",
    # A thumbnail of each conditioning entry, decoded.
    "preview": "nothing — numpy + PIL (see preview.py)",
}

#: Kinds that cannot exist without Blender.
BLENDER_KINDS = frozenset({"glb", "still"})

#: The default set: what you want to look at, and nothing that needs a subprocess.
DEFAULT_KINDS: Tuple[str, ...] = ("png", "text", "provenance", "inputs")


def check(kinds: Iterable[str]) -> Tuple[List[str], blender.Status]:
    """Check Blender availability for requested output kinds."""
    kinds = list(kinds)
    unknown = [k for k in kinds if k not in REQUIREMENTS]
    if unknown:
        raise ValueError(f"unknown export kind(s) {unknown}; known: {sorted(REQUIREMENTS)}")
    wants_blender = bool(BLENDER_KINDS & set(kinds))
    status = blender.status(configure=wants_blender)
    return (sorted(BLENDER_KINDS & set(kinds)) if not status.ready else []), status


def require(kinds: Iterable[str], log: Callable[[str], None] = print) -> blender.Status:
    """Require Blender for requested rendered outputs and return its status."""
    unavailable, status = check(kinds)
    if unavailable:
        raise RuntimeError(
            f"cannot produce {unavailable} at full quality.\n{status.explain()}\n"
            f"Install Blender and the scenes, or drop those kinds."
        )
    log(status.explain() if status.binary else "no Blender needed for the requested kinds")
    return status


KIND_SOURCES: Dict[str, Any] = {
    "png": (lambda d: bool(d.images), "decoded images"),
    "webp": (lambda d: bool(d.images), "decoded images"),
    "text": (lambda d: bool(d.texts), "decoded text"),
    "obj": (lambda d: "obj" in d.files, "mesh written by the decoder"),
    "ply": (lambda d: "ply" in d.files, "splat .ply written by the decoder"),
    "video": (lambda d: "video" in d.files, "turntable written by the decoder"),
    "spz": (lambda d: "ply" in d.files, ".ply to compress"),
    "glb": (lambda d: bool(PROFILES.get(d.modality, RenderProfile()).scene),
            "Blender render profile"),
    "decimated_glb": (lambda d: bool(PROFILES.get(d.modality, RenderProfile()).scene),
                      "Blender render profile, so no glb to decimate"),
    "hits": (lambda d: isinstance(d.raw, dict) and "hits" in d.raw, "retrieval hits"),
}
