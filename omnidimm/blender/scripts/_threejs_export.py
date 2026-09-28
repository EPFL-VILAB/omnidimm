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
"""Shared helper for the `render_*.py` scripts: export the just-imported
Blender object to a `.glb` for the threejs viewer, with the modality's
SRT baked into the vertices.

Each render script imports an `.obj`/`.ply`, applies a modality-specific
SRT (`obj.location`, `obj.rotation_*`, `obj.scale`), assigns a material,
and renders. Threejs exports happen after the SRT is set but before the
render call — the SRT is "applied" (baked into mesh data) so the resulting
.glb sits at identity world transform with the visual frame already
correct, which makes it trivial for a threejs viewer to compose multiple
modality outputs side-by-side without negotiating per-modality node
hierarchies.

For nerf_outputs / partfield the underlying data is a coloured point
cloud, but the Cycles render only "looks right" because the GN graphs in
`nerf_grid.blend` / `partfield.blend` go through `Mesh to Points → Set
Material` and Cycles draws point-cloud primitives as little spheres via
the assigned material. That POINTCLOUD geometry is invisible to glTF —
`bpy.ops.object.convert(target='MESH')` strips it down to zero verts
because there's no mesh-domain output. (The blend's older
`Instance on Points → Set Material` branch is wired up but orphaned, not
connected to the Group Output.)

For those modalities we sidestep the GN graph entirely: pass
`instance_shape='cube'` / `'sphere'` and the helper builds a real merged
cube/sphere-instance mesh from the source point cloud (vertex colours +
per-point scale preserved), so the threejs viewer sees actual geometry
matching what the render shows.
"""

import os
from pathlib import Path

import numpy as np

# `bpy` and `bmesh` are only available inside Blender. The non-Blender
# render scripts (currently `render_trellis.py`, which uses a CUDA Gaussian
# renderer) import this module purely for `compute_view_yaw_pitch`,
# `load_cameras_json`, and `get_modality_calibration` — none of which need
# Blender. Lazy-import bpy/bmesh so the Blender-only code paths can be
# defined without breaking importing this module from a plain venv.
try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None
# bmesh is imported on-demand inside `_build_instance_mesh`.


def _truthy(value):
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def should_skip_render():
    """Whether Blender scripts should export GLBs without writing PNG renders."""
    return _truthy(os.environ.get("OMNIDIMM_SKIP_BLENDER_RENDER"))


def maybe_export_threejs_glb(obj, threejs_root, modality, base_name,
                             *, bake_modifiers=False, instance_shape=None,
                             instance_size=None, instance_size_attr=None,
                             instance_size_scale=1.0,
                             instance_subdivisions=1):
    """Bake `obj`'s current SRT into mesh data and export `obj` as a `.glb`
    under `<threejs_root>/<modality>/<base_name>.glb`.

    Args:
      obj: the imported Blender object.
      threejs_root: parent directory for the threejs exports. No-op if falsy.
      modality: per-modality subdirectory name under `threejs_root`.
      base_name: filename stem (the `.glb` suffix is appended).
      bake_modifiers: when True, evaluate the dependency graph and replace
        `obj.data` with the modifier-applied mesh BEFORE export. Use this
        ONLY for modalities whose GN graph realises proper face geometry
        (e.g. an `Instance on Points` branch wired all the way to the
        Group Output). For nerf_outputs / partfield the GN graph emits a
        POINTCLOUD instead, which `convert(target='MESH')` can't realise —
        use `instance_shape` for those.
      instance_shape: when set to `'cube'` or `'sphere'`, the source point
        cloud's vertices, vertex colours, and per-point scale are read
        directly off `obj.data` and the export writes a freshly-built
        merged mesh of one small primitive per point. The original `obj`
        is left untouched so subsequent rendering still picks up the GN
        modifier's POINTCLOUD output. Per-vertex RGB attribute is required
        on the source mesh (we look for `Color` first, then `Col`).
      instance_size: base half-size of the instanced primitive, in object
        coords. Defaults to `0.02` for cubes and `0.015` for spheres —
        tuned so the threejs view roughly matches the Cycles render
        densities.
      instance_size_attr: optional name of a per-vertex float attribute on
        the source mesh (e.g. `"scale"` for nerf_outputs). When provided,
        each instance is scaled by that per-point value × `instance_size
        * instance_size_scale`. Falls back silently if the attribute is
        absent on a given source mesh.
      instance_size_scale: multiplier applied to either the constant
        `instance_size` or the per-point `instance_size_attr` value.
      instance_subdivisions: subdivisions for sphere primitives (passed
        to bmesh.ops.create_uvsphere via segments / ring_count). Ignored
        for cubes.

    No-op if `threejs_root` is falsy.
    """
    if not threejs_root:
        return
    out_dir = Path(threejs_root) / modality
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{base_name}.glb"

    # Make sure scene is up to date before we apply transforms.
    bpy.context.view_layer.update()

    # Select only this object so use_selection=True picks just it.
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Bake SRT into mesh data so the .glb file's local transform is identity.
    # The visual frame is now in vertex coords — caller can keep using `obj`
    # for the subsequent render (transform_apply preserves world position).
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if instance_shape is not None:
        # Build a real cube/sphere-instance mesh from the source point cloud,
        # bypassing the GN graph entirely. The resulting export object lives
        # in a temporary collection and is removed after export so the
        # subsequent Cycles render still uses the original GN-driven `obj`.
        export_obj = _build_instance_mesh(
            obj,
            shape=instance_shape,
            base_size=instance_size,
            size_attr=instance_size_attr,
            size_scale=instance_size_scale,
            subdivisions=instance_subdivisions,
        )
        if export_obj is None:
            print(f"      ! Failed to build instance mesh for {base_name} — "
                  "skipping threejs export.")
            return

        try:
            bpy.ops.object.select_all(action='DESELECT')
            export_obj.select_set(True)
            bpy.context.view_layer.objects.active = export_obj

            bpy.ops.export_scene.gltf(
                filepath=str(out_path),
                use_selection=True,
                export_format='GLB',
                export_apply=False,
                use_mesh_vertices=False,
                export_attributes=True,
                export_materials='EXPORT',
            )
            print(f"      Exported threejs GLB ({instance_shape}-instances): "
                  f"{out_path}  "
                  f"(V={len(export_obj.data.vertices)} F={len(export_obj.data.polygons)})")
        finally:
            ex_data = export_obj.data
            bpy.data.objects.remove(export_obj, do_unlink=True)
            if ex_data is not None and ex_data.users == 0:
                bpy.data.meshes.remove(ex_data)
        return

    if bake_modifiers and obj.modifiers:
        # Convert each Geometry Nodes (or other) modifier into mesh data on
        # `obj`. This is what `Object > Convert > Mesh` does in the UI.
        # Only useful when the GN graph emits real faces (an `Instance on
        # Points` branch wired to Group Output). If the graph emits POINTCLOUD
        # geometry — which is what `nerf_grid.blend` / `partfield.blend` do
        # via `Mesh to Points → Set Material` — convert produces an empty
        # mesh; use `instance_shape` for those modalities instead.
        bpy.context.view_layer.update()
        before_modifiers = len(obj.modifiers)
        bpy.ops.object.convert(target='MESH')
        bpy.context.view_layer.update()
        print(f"      Baked {before_modifiers} modifier(s) → "
              f"{len(obj.data.vertices)} verts / "
              f"{len(obj.data.polygons)} faces.")

    # Whether we need POINTS-primitive fallback depends on whether the mesh
    # has faces. After baking GN cubes/spheres it has faces; for raw point
    # clouds (faceless meshes) it doesn't.
    has_faces = len(obj.data.polygons) > 0
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        use_selection=True,
        export_format='GLB',
        export_apply=False,
        use_mesh_vertices=not has_faces,
        export_attributes=True,
        export_materials='EXPORT',
    )
    print(f"      Exported threejs GLB: {out_path}")


def _read_vertex_colours(mesh):
    """Pull per-vertex RGBA colours off `mesh.color_attributes` (Blender 4+).

    PLY imports usually expose a single colour attribute named `Col` on the
    POINT domain; the nerf script renames it to `Color` before rendering.
    Both names are tolerated here. If the attribute is on the CORNER domain
    (rare for PLY-imported point clouds) we average corner colours per
    vertex. Returns `np.ndarray` of shape (N_verts, 4) in linear-float
    space, or None if no colour attribute is found."""
    n = len(mesh.vertices)
    if n == 0:
        return None
    attr = mesh.color_attributes.get("Color") or mesh.color_attributes.get("Col")
    if attr is None:
        return None
    flat = np.zeros(len(attr.data) * 4, dtype=np.float32)
    attr.data.foreach_get("color", flat)
    rgba = flat.reshape(-1, 4)
    if attr.domain == 'POINT' and len(rgba) == n:
        return rgba
    if attr.domain == 'CORNER':
        # Average corners per vertex (rare path for our inputs).
        out = np.zeros((n, 4), dtype=np.float32)
        counts = np.zeros(n, dtype=np.int32)
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                out[vi] += rgba[li]
                counts[vi] += 1
        counts = np.maximum(counts, 1)
        return out / counts[:, None]
    return None


def _read_per_vertex_float(mesh, attr_name):
    """Read a per-POINT FLOAT attribute (e.g. nerf's `scale`). Returns
    (N_verts,) float32 array or None if missing/incompatible."""
    if not attr_name:
        return None
    n = len(mesh.vertices)
    attr = mesh.attributes.get(attr_name)
    if attr is None or attr.domain != 'POINT' or attr.data_type != 'FLOAT':
        return None
    out = np.zeros(len(attr.data), dtype=np.float32)
    attr.data.foreach_get("value", out)
    if len(out) != n:
        return None
    return out


def _build_instance_mesh(src_obj, *, shape, base_size, size_attr,
                         size_scale, subdivisions):
    """Build a single merged mesh containing one cube/sphere instance per
    vertex of `src_obj`. Vertex colours are propagated to face corners so
    the .glb's `COLOR_0` attribute carries the per-instance colour the
    threejs viewer needs.

    Returns the new bpy.types.Object (linked into the scene collection)
    or None if the source has no vertices."""
    src_mesh = src_obj.data
    n_pts = len(src_mesh.vertices)
    if n_pts == 0:
        return None

    if base_size is None:
        base_size = 0.02 if shape == "cube" else 0.015

    # Source attributes.
    positions = np.zeros(n_pts * 3, dtype=np.float32)
    src_mesh.vertices.foreach_get("co", positions)
    positions = positions.reshape(-1, 3)
    colours = _read_vertex_colours(src_mesh)
    per_point_size = _read_per_vertex_float(src_mesh, size_attr)

    # Build one prototype primitive in a bmesh, then duplicate for every
    # source point. We splat all instances into the same bmesh in one pass —
    # a per-point bm.ops.create_cube/uvsphere call would be O(N_pts) Python
    # overhead; we instead pre-extract the prototype's verts/faces and emit
    # them with offsets via numpy-friendly loops. Still O(N_pts) Python but
    # with the per-point cost dominated by C calls.
    import bmesh  # Blender-only; lazy import so non-Blender callers don't choke.
    proto = bmesh.new()
    if shape == "cube":
        bmesh.ops.create_cube(proto, size=2.0)   # unit-edge-length cube
    elif shape == "sphere":
        seg = max(6, int(8 * subdivisions))
        ring = max(3, int(4 * subdivisions))
        bmesh.ops.create_uvsphere(
            proto, u_segments=seg, v_segments=ring, radius=1.0,
        )
    else:
        proto.free()
        raise ValueError(f"instance_shape must be 'cube' or 'sphere', "
                         f"got {shape!r}")
    proto_verts = np.array([v.co[:] for v in proto.verts], dtype=np.float32)
    # Faces as tuples of vertex indices (variable length: cubes are quads,
    # uvspheres are triangles + quads).
    proto_faces = [tuple(v.index for v in f.verts) for f in proto.faces]
    proto.free()

    # Per-instance transform: half-extents already half via proto_verts of
    # ±1; we want each instance scaled to `size_per_point * 0.5` per axis
    # so the rendered cubes have edge length ~ size_per_point.
    if per_point_size is not None:
        sizes = per_point_size * (base_size * size_scale)
    else:
        sizes = np.full(n_pts, base_size * size_scale, dtype=np.float32)
    # Avoid degenerate zero-size instances — clamp to a tiny floor.
    sizes = np.clip(sizes, 1e-5, None)

    # Pre-compute the flat output arrays.
    n_proto_v = len(proto_verts)
    out_verts = np.empty((n_pts * n_proto_v, 3), dtype=np.float32)
    for i in range(n_pts):
        out_verts[i * n_proto_v:(i + 1) * n_proto_v] = (
            proto_verts * (sizes[i] * 0.5) + positions[i]
        )

    # Build the mesh.
    new_mesh = bpy.data.meshes.new(f"{src_obj.name}_threejs")
    new_mesh.vertices.add(out_verts.shape[0])
    new_mesh.vertices.foreach_set("co", out_verts.flatten())

    # Faces: per-prototype face × n_pts instances, with vertex offsets.
    # Represent as flat (loop_total, loop_start) + per-loop vertex indices.
    n_proto_loops = sum(len(f) for f in proto_faces)
    n_proto_faces = len(proto_faces)
    total_loops = n_proto_loops * n_pts
    total_faces = n_proto_faces * n_pts

    loop_total = np.empty(total_faces, dtype=np.int32)
    for i, f in enumerate(proto_faces):
        loop_total[i::n_proto_faces] = len(f)  # not quite — fix below
    # The above stride trick assumes interleaving; we want sequential blocks
    # per instance. Easier: tile per face for each instance.
    loop_total = np.tile(np.array([len(f) for f in proto_faces], dtype=np.int32), n_pts)
    loop_start = np.empty(total_faces, dtype=np.int32)
    np.cumsum(loop_total, out=loop_start)
    loop_start = np.concatenate(([0], loop_start[:-1])).astype(np.int32)

    vertex_indices = np.empty(total_loops, dtype=np.int32)
    proto_face_indices = []
    for f in proto_faces:
        proto_face_indices.extend(f)
    proto_face_indices = np.array(proto_face_indices, dtype=np.int32)
    for i in range(n_pts):
        vertex_indices[i * n_proto_loops:(i + 1) * n_proto_loops] = (
            proto_face_indices + i * n_proto_v
        )

    new_mesh.loops.add(total_loops)
    new_mesh.polygons.add(total_faces)
    new_mesh.loops.foreach_set("vertex_index", vertex_indices)
    new_mesh.polygons.foreach_set("loop_total", loop_total)
    new_mesh.polygons.foreach_set("loop_start", loop_start)
    new_mesh.update(calc_edges=True)

    # Vertex colours: copy the source's per-point colour onto every vertex
    # of the corresponding instance. We use a CORNER-domain colour
    # attribute named `Color` because that's what gltf's exporter
    # recognises (`COLOR_0`). POINT-domain works too but CORNER is safer
    # across viewers.
    if colours is not None:
        # Tile each source colour across `n_proto_v` vertices.
        per_vertex = np.repeat(colours, n_proto_v, axis=0)  # (n_pts*n_proto_v, 4)
        # Map vertex colours -> corner colours via the loop's vertex_index.
        corner_colours = per_vertex[vertex_indices]          # (total_loops, 4)
        col_attr = new_mesh.color_attributes.new(
            name="Color", domain='CORNER', type='FLOAT_COLOR',
        )
        col_attr.data.foreach_set("color", corner_colours.flatten())

    # Smooth shading on spheres so the .glb looks rounded in the viewer.
    if shape == "sphere":
        smooth_flags = np.ones(total_faces, dtype=np.bool_)
        new_mesh.polygons.foreach_set("use_smooth", smooth_flags)

    new_obj = bpy.data.objects.new(f"{src_obj.name}_threejs", new_mesh)
    bpy.context.collection.objects.link(new_obj)
    return new_obj



def parse_render_argv():
    """Standard CLI parser for the render scripts. Order:

        blender <blend> -b -P render_*.py -- <input_dir> <output_dir>
                                              [<threejs_root> <modality>]
                                              [--cameras-json <path>]
                                              [--extra-views 1,2,3,4]

    where `threejs_root` and `modality` are optional positional args used
    by the any-to-any pipeline. `--cameras-json` enables per-view aligned
    renders. `--extra-views` selects a subset of view indices to render
    (comma-separated, 0-based); omit it to skip aligned renders entirely
    even if `--cameras-json` is set. Returns a `RenderArgs` named-tuple-ish
    object; legacy callers can also unpack it as a 4-tuple
    `(input_dir, output_dir, threejs_root, modality)`.
    """
    import sys

    class RenderArgs:
        def __init__(self, input_dir=None, output_dir=None, threejs_root=None,
                     modality=None, cameras_json=None, extra_views=None,
                     calibration_deg=None):
            self.input_dir = input_dir
            self.output_dir = output_dir
            self.threejs_root = threejs_root
            self.modality = modality
            self.cameras_json = cameras_json
            # `extra_views` is None when the caller did NOT pass --extra-views
            # (skip aligned renders entirely), or a list[int] of 0-based view
            # indices to render. An empty list means "the flag was passed but
            # selected nothing", treated the same as None.
            self.extra_views = extra_views
            # `calibration_deg` is None to use MODALITY_CALIBRATION_DEG[modality],
            # or a (yaw_deg, pitch_deg) tuple override (mainly for local
            # iteration during the calibration step).
            self.calibration_deg = calibration_deg

        def __iter__(self):
            yield self.input_dir
            yield self.output_dir
            yield self.threejs_root
            yield self.modality

    try:
        argv = sys.argv[sys.argv.index("--") + 1:]
    except ValueError:
        return RenderArgs()

    # Strip flag args (anything that starts with --) before reading positionals.
    cameras_json = None
    extra_views = None
    calibration_deg = None
    positional = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--cameras-json":
            cameras_json = argv[i + 1] if i + 1 < len(argv) else None
            i += 2
        elif a == "--extra-views":
            raw = argv[i + 1] if i + 1 < len(argv) else ""
            try:
                extra_views = [int(x) for x in raw.split(",") if x.strip() != ""]
            except ValueError:
                print(f"  ! --extra-views: failed to parse {raw!r} as comma-"
                      "separated ints; ignoring.")
                extra_views = None
            i += 2
        elif a == "--calibration":
            raw = argv[i + 1] if i + 1 < len(argv) else ""
            try:
                parts = [float(x) for x in raw.split(",") if x.strip() != ""]
                if len(parts) == 2:
                    calibration_deg = (parts[0], parts[1])
                else:
                    print(f"  ! --calibration: expected 'yaw_deg,pitch_deg', "
                          f"got {raw!r}; ignoring.")
            except ValueError:
                print(f"  ! --calibration: failed to parse {raw!r}; ignoring.")
            i += 2
        else:
            positional.append(a)
            i += 1

    if len(positional) < 2:
        return RenderArgs(cameras_json=cameras_json, extra_views=extra_views,
                          calibration_deg=calibration_deg)

    return RenderArgs(
        input_dir=positional[0],
        output_dir=positional[1],
        threejs_root=positional[2] if len(positional) > 2 else None,
        modality=positional[3] if len(positional) > 3 else None,
        cameras_json=cameras_json,
        extra_views=extra_views,
        calibration_deg=calibration_deg,
    )


# ============================================================================
# Camera-aligned rendering: place the camera at the dataset's per-view yaw/
# pitch (with optional per-modality calibration offset), keeping the blend's
# canonical distance from origin.
#
# Approach
# --------
# Each render script's CANONICAL render is the truth — it's what every
# modality's grid cell shows when alignment is off, and the canonical camera
# happens to land at a "generic" pose (~yaw=-45°, pitch=19.47°, r=2.34) that
# isn't any of the dataset's view indices. So we don't try to match the
# canonical anchor against the dataset; we anchor each blend on whatever its
# default camera transform produces.
#
# For aligned views, we set the camera to:
#
#     yaw   = yaw_dataset_i  + cal_yaw[modality]
#     pitch = pitch_dataset_i + cal_pitch[modality]
#     r     = r_canonical (from the blend's canonical camera)
#
# Where (yaw_dataset_i, pitch_dataset_i) come from the dataset's `c2w[i]`
# camera position in spherical coords (+Z up), and (cal_yaw, cal_pitch) is a
# per-modality calibration pair that absorbs whatever rotation each modality
# applies to its imported object before render. Without calibration the
# defaults are (0, 0); with calibration each modality's `aligned_view_NN.png`
# matches the dataset's `view_NN.png` orientation.
#
# Distance r is intentionally NOT delta-applied — keep each blend's chosen
# framing distance, only the orbit position changes.
# ============================================================================


# Per-modality calibration table. (yaw_offset_deg, pitch_offset_deg) added to
# the dataset's per-view (yaw, pitch) when computing the orbit position.
# Defaults are (0, 0); we expect to fill these in via local iteration. See
# `iter_aligned_views`'s `calibration` arg, which can also override.
MODALITY_CALIBRATION_DEG = {
    "mesh_cube3d":         (0.0, 0.0),
    "sdf":                 (0.0, 0.0),
    "voxel_grid_3dvqvae":  (0.0, 0.0),
    "nerf_outputs":        (0.0, 0.0),
    "partfield":           (0.0, 0.0),
    "trellis":             (0.0, 0.0),
}


def get_modality_calibration(modality, override=None):
    """Resolve (yaw_deg, pitch_deg) calibration for `modality`. `override`
    wins if provided (a (float, float) tuple); else the table is consulted;
    missing keys default to (0, 0)."""
    if override is not None:
        return float(override[0]), float(override[1])
    return MODALITY_CALIBRATION_DEG.get(modality, (0.0, 0.0))


def load_cameras_json(path):
    """Load a `cameras.json` produced by `detokenize_any_to_any.py`.

    Returns a dict with:
      "frames": list of dicts each with "transform_matrix" (4x4 list) and
        "camera_angle_x" (float, FOV in radians).
      "convention": "nerfstudio" (the only one we currently support).

    Returns None if path is falsy or the file is missing — callers should
    short-circuit aligned-render passes when this returns None.
    """
    if not path:
        return None
    import json
    from pathlib import Path
    p = Path(path)
    if not p.is_file():
        print(f"  ! cameras.json not found at {p}; aligned-views pass disabled.")
        return None
    with open(p) as f:
        data = json.load(f)
    if not data.get("frames"):
        print(f"  ! cameras.json at {p} has no frames; aligned-views pass disabled.")
        return None
    return data


def compute_view_yaw_pitch(cameras, *, flip_pitch=False):
    """Return a list of (yaw_rad, pitch_rad) per view, computed from each
    frame's `transform_matrix[:3, 3]` in spherical coords with +Z as the up
    axis (Nerfstudio convention).

    `flip_pitch=True` negates pitch. The dataset partition this pipeline
    consumes was discovered to use a different up-axis convention than
    Blender's +Z-up canonical camera (see iter_aligned_views call sites).

    Returns [] if `cameras` has no frames. Degenerate (origin) positions
    map to (0, 0); callers should treat them as missing data.
    """
    if cameras is None:
        return []
    frames = cameras.get("frames", [])
    if not frames:
        return []

    out = []
    for f in frames:
        pos = np.array(f["transform_matrix"], dtype=np.float64)[:3, 3]
        r = np.linalg.norm(pos)
        if r < 1e-9:
            out.append((0.0, 0.0))
            continue
        yaw = np.arctan2(pos[1], pos[0])
        pitch = np.arcsin(np.clip(pos[2] / r, -1.0, 1.0))
        if flip_pitch:
            pitch = -pitch
        out.append((float(yaw), float(pitch)))
    return out


def _set_camera_orbit(cam, yaw, pitch, r, up=(0.0, 0.0, 1.0)):
    """Place `cam` at (yaw, pitch, r) on the +Z-up orbit around the world
    origin and aim it at the origin. Yaw/pitch in radians. Mutates
    `cam.matrix_world` in place; caller is expected to invalidate the
    depsgraph afterwards."""
    from mathutils import Matrix

    pos = np.array([
        r * np.cos(pitch) * np.cos(yaw),
        r * np.cos(pitch) * np.sin(yaw),
        r * np.sin(pitch),
    ], dtype=np.float64)
    target = np.zeros(3, dtype=np.float64)
    up_v = np.array(up, dtype=np.float64)

    # Blender camera looks down its -Z; build right/up/-forward.
    fwd = (target - pos)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up_v)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)

    R = np.eye(4)
    R[:3, 0] = right
    R[:3, 1] = cam_up
    R[:3, 2] = -fwd        # -forward, so the camera looks at the target
    R[:3, 3] = pos
    cam.matrix_world = Matrix([list(row) for row in R])


def iter_aligned_views(scene, cameras, *, write_callback, view_indices=None,
                       modality=None, calibration_deg=None):
    """Render one PNG per selected view, placing the camera at the dataset's
    (yaw, pitch) for that view plus the per-modality calibration offset.

    `view_indices` selects a subset of views to render (0-based); pass None
    or empty to render no aligned views.

    `write_callback(view_idx)` is called for each view; it should set
    `scene.render.filepath` and call `bpy.ops.render.render(write_still=True)`.
    Returns the number of views rendered (0 if `cameras` is None / empty /
    all selected indices are out of range).

    `modality` and `calibration_deg`: see `get_modality_calibration`. The
    calibration pair (yaw_deg, pitch_deg) is added to the dataset view's
    (yaw, pitch) before the camera is placed, absorbing whatever rotation
    the modality script applies to the imported object.

    Caller is responsible for ensuring the imported modality object sits at
    world origin (every render_*.py sets `location=(0,0,0)` before this is
    called) and that the blend's lights/world tolerate camera reorientation."""
    if not cameras:
        return 0
    if not view_indices:
        return 0

    cam = scene.camera
    if cam is None:
        print("  ! Scene has no active camera; skipping aligned views.")
        return 0

    yaw_pitch = compute_view_yaw_pitch(cameras)
    if not yaw_pitch:
        return 0

    n_frames = len(yaw_pitch)
    selected = [i for i in view_indices if 0 <= i < n_frames]
    if len(selected) != len(view_indices):
        dropped = [i for i in view_indices if not (0 <= i < n_frames)]
        print(f"  ! --extra-views: dropped {dropped} (only {n_frames} frame(s) "
              "in cameras.json).")
    if not selected:
        return 0

    # Snapshot the canonical camera world transform AND derive the canonical
    # orbit radius — both BEFORE we mute the constraints. The constrained
    # `matrix_world` is what the canonical render uses (e.g. on `voxels.blend`
    # the LIMIT_DISTANCE constraint pushes the camera out to r=2.34; the
    # un-constrained authored matrix sits at r=1.12 which is the wrong scale).
    orig_matrix = cam.matrix_world.copy()
    pos = np.array(orig_matrix.translation, dtype=np.float64)
    r_canon = float(np.linalg.norm(pos))
    if r_canon < 1e-9:
        print("  ! Canonical camera at origin; cannot derive orbit. "
              "Skipping aligned views.")
        return 0

    # Mute any camera constraints (FOLLOW_PATH / TRACK_TO / LIMIT_DISTANCE)
    # for the duration of the aligned-views loop. `voxels.blend`, `nerf_grid.
    # blend` and `partfield.blend` all carry these constraints — they snap the
    # camera back onto a Bezier circle and re-aim at the `origin` empty after
    # any matrix_world write, which would silently override our orbit math.
    # `mesh_base.blend` and `sdf.blend` have no constraints, so this is a no-op
    # for those.
    constraint_states = [(c, c.mute) for c in cam.constraints]
    if constraint_states:
        print(f"  [aligned] muting {len(constraint_states)} camera constraint(s) "
              f"({', '.join(c.type for c, _ in constraint_states)}) for orbit.")
        for c, _ in constraint_states:
            c.mute = True
        bpy.context.view_layer.update()

    cal_yaw_deg, cal_pitch_deg = get_modality_calibration(modality, calibration_deg)
    cal_yaw_rad = np.radians(cal_yaw_deg)
    cal_pitch_rad = np.radians(cal_pitch_deg)
    print(f"  [aligned] modality={modality!r} calibration "
          f"(yaw_deg, pitch_deg)=({cal_yaw_deg:+.2f}, {cal_pitch_deg:+.2f})  "
          f"r_canon={r_canon:.3f}")

    n_done = 0
    for i in selected:
        ds_yaw, ds_pitch = yaw_pitch[i]
        _set_camera_orbit(
            cam,
            yaw=ds_yaw + cal_yaw_rad,
            pitch=ds_pitch + cal_pitch_rad,
            r=r_canon,
        )
        bpy.context.view_layer.update()
        write_callback(i)
        n_done += 1

    # Restore camera matrix and constraint mute states.
    cam.matrix_world = orig_matrix
    for c, prev in constraint_states:
        c.mute = prev
    bpy.context.view_layer.update()
    return n_done


def publish_cameras_to_threejs_root(cameras, threejs_root):
    """Copy the loaded cameras dict to `<threejs_root>/cameras.json` so the
    threejs viewer / website can read the same per-view poses the aligned
    renders used. No-op if either argument is falsy."""
    if not cameras or not threejs_root:
        return None
    import json
    from pathlib import Path
    out = Path(threejs_root) / "cameras.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(cameras, f, indent=2)
    print(f"  Published cameras for viewer: {out}")
    return out
