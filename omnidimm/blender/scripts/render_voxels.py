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
"""
Usage: blender voxels.blend -b -P render_voxels.py -- <input_dir> <output_dir>

Input format
------------
The script reads point clouds named `points_*.pts.json` from
`<input_dir>/recon/`. Each file is a JSON array of rows where the first three
columns are float xyz coordinates in [-1, 1] (extra columns, e.g. colours, are
ignored). It builds the voxel grid in-memory, converts it to a quad mesh, and
renders it with the active Blender scene's camera/lighting.

Producing those files from the detokenizer
------------------------------------------
`slmm.generation.detokenizers.voxel.VoxelDetokenizer.detokenize` returns
`(log_data_global, data_cross_modal_comparison)`. For each variant
(`recon`, `gt`, `full_random`, `noised_*`, `original`),
`data_cross_modal_comparison[variant]["points"]` is a list of (N, 3) torch
tensors of voxel-occupancy points in [-1, 1] — exactly what this script wants.

To get them onto disk in the format above:

    import json, os
    for variant, payload in data_cross_modal_comparison.items():
        out_dir = os.path.join(viz_root, "voxel_grid_3dvqvae", variant)
        os.makedirs(out_dir, exist_ok=True)
        for sample_idx, pts in enumerate(payload["points"]):
            with open(os.path.join(out_dir, f"points_{sample_idx}.pts.json"), "w") as f:
                json.dump(pts.cpu().numpy().tolist(), f)

Equivalently, the same arrays are stored as `wandb.Object3D` instances under
`log_data_global[variant]["points"][sample_idx]`, which wandb persists to
`media/.../points_*.pts.json` automatically — that's where the example paths
in the usage line above come from.
"""

import bpy
import os
import sys
import math
import json
import glob

# Add post_processing/3D to path so we can import the shared threejs helper.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _threejs_export import (  # noqa: E402
    iter_aligned_views,
    load_cameras_json,
    maybe_export_threejs_glb,
    parse_render_argv,
    publish_cameras_to_threejs_root,
    should_skip_render,
)

import numpy as np


GRID_SIZE = 32  # 32^3 voxel grid, matches the voxel_grid_3dvqvae tokenizer.


def points_to_voxel_grid(points, grid_size=GRID_SIZE):
    """Bucket xyz points in [-1, 1] into a boolean (grid_size,)*3 occupancy grid."""
    if len(points) == 0:
        return np.zeros((grid_size,) * 3, dtype=bool)

    # Map [-1, 1] -> [0, grid_size - 1]; clip in case the model emitted points
    # marginally outside the unit cube.
    indices = ((points + 1.0) * (grid_size - 1) / 2.0).astype(int)
    indices = np.clip(indices, 0, grid_size - 1)

    occupancy = np.zeros((grid_size,) * 3, dtype=bool)
    occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return occupancy


def voxel_grid_to_mesh(grid, voxel_size=1.0, origin=(0.0, 0.0, 0.0)):
    """
    Convert a 3D voxel grid into a quad mesh of axis-aligned voxel faces.

    Only faces facing an empty cell (or the grid boundary) are emitted, so the
    output is a watertight surface around the occupied region.

    Parameters
    ----------
    grid : np.ndarray of shape (nx, ny, nz), bool or 0/1
    voxel_size : float, edge length of one voxel
    origin : (ox, oy, oz), world coordinate of the (0, 0, 0) voxel corner

    Returns
    -------
    vertices : (N, 3) float32 array
    faces : (M, 4) int32 array of quad faces
    """
    grid = np.asarray(grid, dtype=bool)
    nx, ny, nz = grid.shape
    ox, oy, oz = origin

    faces_def = {
        'xp': {'neighbor': ( 1,  0,  0), 'corners': [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]},
        'xm': {'neighbor': (-1,  0,  0), 'corners': [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]},
        'yp': {'neighbor': ( 0,  1,  0), 'corners': [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]},
        'ym': {'neighbor': ( 0, -1,  0), 'corners': [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]},
        'zp': {'neighbor': ( 0,  0,  1), 'corners': [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]},
        'zm': {'neighbor': ( 0,  0, -1), 'corners': [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]},
    }

    vertices = []
    faces = []
    vert_index = {}

    def add_vertex(v):
        if v in vert_index:
            return vert_index[v]
        idx = len(vertices)
        vertices.append(v)
        vert_index[v] = idx
        return idx

    filled = np.argwhere(grid)
    for i, j, k in filled:
        for info in faces_def.values():
            di, dj, dk = info['neighbor']
            ni, nj, nk = i + di, j + dj, k + dk
            if not (0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz) or not grid[ni, nj, nk]:
                face_verts = []
                for cx, cy, cz in info['corners']:
                    x = ox + (i + cx) * voxel_size
                    y = oy + (j + cy) * voxel_size
                    z = oz + (k + cz) * voxel_size
                    face_verts.append(add_vertex((float(x), float(y), float(z))))
                faces.append(face_verts)

    return np.array(vertices, dtype=np.float32), np.array(faces, dtype=np.int32)


def points_file_to_mesh(points_path, grid_size=GRID_SIZE):
    """Load a points_*.pts.json file and return ([-1, 1]-normalised) (vertices, faces)."""
    with open(points_path, 'r') as f:
        data = np.array(json.load(f), dtype=np.float32)

    if data.ndim != 2 or data.shape[0] == 0:
        return None, None

    points = data[:, :3]
    grid = points_to_voxel_grid(points, grid_size=grid_size)
    if not grid.any():
        return None, None

    vertices, faces = voxel_grid_to_mesh(grid, voxel_size=1.0, origin=(0.0, 0.0, 0.0))
    # Mesh currently spans [0, grid_size]; renormalise to [-1, 1] to match the
    # input point cloud and Blender scene scale (see the notebook recipe in
    # scripts/pose_testing/relative_pose.ipynb cell `d7c4097e`).
    vertices = (vertices / (grid_size / 2.0)) - 1.0
    return vertices, faces


def create_blender_mesh(name, vertices, faces):
    """Build a Blender mesh object from numpy vertex/face arrays without a temp .obj."""
    mesh_data = bpy.data.meshes.new(name + "_mesh")
    mesh_data.from_pydata(
        [tuple(v) for v in vertices.tolist()],
        [],
        [tuple(f) for f in faces.tolist()],
    )
    mesh_data.update()

    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.collection.objects.link(obj)
    return obj


def apply_voxel_material(obj):
    mat = bpy.data.materials.get("Material")
    if mat is None:
        print("Warning: Material 'Material' not found. Skipping material assignment.")
        return
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def hide_existing_meshes_from_render():
    """`voxels.blend` ships with sample geometry (`voxels.001`, `Object_2..16`,
    etc.) sitting at origin. Hide every mesh already in the scene before we
    start importing; the imported voxel mesh is unaffected."""
    n = 0
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and not obj.hide_render:
            obj.hide_render = True
            n += 1
    if n:
        print(f"  Hid {n} pre-existing mesh object(s) from render.")


def _get_scene_compositor_tree(scene):
    """Return the scene's compositor node tree across Blender versions."""
    tree = getattr(scene, "compositing_node_group", None)
    if tree is not None:
        return tree
    return getattr(scene, "node_tree", None)


def _bypass_alpha_over_nodes(tree):
    """Patch the compositor so Alpha Over nodes don't paint a solid background
    under the render. Same fix as in the other renderers."""
    if tree is None:
        return 0
    bypassed = 0
    for node in list(tree.nodes):
        if node.type not in {"ALPHAOVER", "ALPHA_OVER"}:
            continue

        fg_socket = None
        for link in tree.links:
            if link.to_node == node and link.to_socket.name == "Foreground":
                fg_socket = link.from_socket
                break
        if fg_socket is None:
            continue

        outgoing = [l for l in tree.links if l.from_node == node]
        targets = [l.to_socket for l in outgoing]
        for link in outgoing:
            tree.links.remove(link)
        for to_socket in targets:
            tree.links.new(fg_socket, to_socket)
        tree.nodes.remove(node)
        bypassed += 1

    return bypassed


def configure_transparent_background():
    """Render the world background as alpha-zero so the saved PNGs are
    transparent. Patches the scene compositor to remove Alpha Over nodes
    overlaying a solid background."""
    scene = bpy.context.scene
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'

    n = _bypass_alpha_over_nodes(_get_scene_compositor_tree(scene))
    if n:
        print(f"  Bypassed {n} Alpha Over node(s) in compositor for transparency.")


def process_subdir(input_subdir, output_subdir, threejs_root=None, modality=None,
                   cameras=None, view_indices=None, calibration_deg=None):
    """Render all points_*.pts.json files in input_subdir and save PNGs to output_subdir.

    When `cameras` is non-None and `view_indices` is non-empty, additionally
    renders one aligned view per selected view index with the scene camera
    rotated around the world origin to match each view's orientation."""
    if not os.path.isdir(input_subdir):
        print(f"  Warning: Input subdirectory '{input_subdir}' does not exist. Skipping.")
        return

    points_files = sorted(glob.glob(os.path.join(input_subdir, "points_*.pts.json")))
    if not points_files:
        print(f"  No points_*.pts.json files found in '{input_subdir}'. Skipping.")
        return

    os.makedirs(output_subdir, exist_ok=True)

    for points_path in points_files:
        base_name = os.path.basename(points_path).replace(".pts.json", "")
        print(f"    >>> Processing: {base_name}")

        vertices, faces = points_file_to_mesh(points_path)
        if vertices is None:
            print(f"      Empty / unusable point cloud at {points_path}, skipping.")
            continue

        # Deselect everything so the new object is the only one selected.
        bpy.ops.object.select_all(action='DESELECT')

        new_mesh = create_blender_mesh(base_name, vertices, faces)
        new_mesh.select_set(True)
        bpy.context.view_layer.objects.active = new_mesh

        # ----- Apply transformation (kept identical to the prior .obj-import path) -----
        new_mesh.location = (0.015625, 0.015625, 0.0)
        new_mesh.rotation_mode = 'XYZ'
        # Was math.radians(180) — flipped 180° around Z so the canonical
        # partfield camera sees the front of the voxel grid.
        new_mesh.rotation_euler = (0.0, 0.0, 0.0)
        new_mesh.scale = (0.5, 0.5, 0.5)

        apply_voxel_material(new_mesh)

        bpy.context.view_layer.update()

        # ----- threejs export (after SRT, before render) -----
        maybe_export_threejs_glb(new_mesh, threejs_root, modality, base_name)

        render_path = os.path.join(output_subdir, base_name + ".png")
        if should_skip_render():
            print(f"      Skipped render: {render_path}")
        else:
            bpy.context.scene.render.filepath = render_path
            bpy.ops.render.render(write_still=True)
            print(f"      Rendered: {render_path}")

        # ----- Optional aligned per-view renders -----
        if not should_skip_render() and cameras is not None and view_indices:
            def _write_aligned(view_idx, _base=base_name, _out=output_subdir):
                p = os.path.join(_out, f"{_base}_aligned_view_{view_idx:02d}.png")
                bpy.context.scene.render.filepath = p
                bpy.ops.render.render(write_still=True)
                print(f"      Rendered (aligned view {view_idx}): {p}")
            n = iter_aligned_views(bpy.context.scene, cameras,
                                   write_callback=_write_aligned,
                                   view_indices=view_indices,
                                   modality=modality,
                                   calibration_deg=calibration_deg)
            if n:
                print(f"      → {n} aligned view(s) written.")

        # Clean up: delete the imported mesh and its mesh data block.
        mesh_data = new_mesh.data
        bpy.data.objects.remove(new_mesh, do_unlink=True)
        bpy.data.meshes.remove(mesh_data, do_unlink=True)


def main():
    args = parse_render_argv()
    input_dir, output_dir = args.input_dir, args.output_dir
    if input_dir is None:
        print("Usage: blender voxels.blend -b -P render_voxels.py -- "
              "<input_dir> <output_dir> [<threejs_root> <modality>] "
              "[--cameras-json <path>]")
        return

    subdirs = ['recon']

    if not os.path.isdir(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    os.makedirs(output_dir, exist_ok=True)

    configure_transparent_background()
    hide_existing_meshes_from_render()

    cameras = load_cameras_json(args.cameras_json)
    if cameras is not None:
        n_frames = len(cameras['frames'])
        print(f"  Loaded {n_frames} camera frame(s) from {args.cameras_json}.")
        publish_cameras_to_threejs_root(cameras, args.threejs_root)
        if args.extra_views:
            print(f"  Aligned-views pass enabled — view indices "
                  f"{args.extra_views}.")
        else:
            print("  No --extra-views specified; skipping aligned renders.")

    for subdir in subdirs:
        input_subdir = os.path.join(input_dir, subdir)
        output_subdir = os.path.join(output_dir, subdir)
        print(f"\n=== Processing subdirectory: {subdir} ===")
        process_subdir(input_subdir, output_subdir,
                       threejs_root=args.threejs_root, modality=args.modality,
                       cameras=cameras, view_indices=args.extra_views,
                       calibration_deg=args.calibration_deg)

    print("\nBatch rendering complete.")


if __name__ == "__main__":
    main()
