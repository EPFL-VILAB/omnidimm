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
Usage: blender nerf_grid.blend -b -P render_nerf_outputs.py -- <input_dir> <output_dir>

Target blend file
-----------------
This script is wired up for `viz/blender/nerf_grid.blend`. It imports each
`.ply` (a regular grid of coloured points — N=H*W*D vertices, xyz + RGB), the
PLY's vertex-color attribute (which Blender 4+ names `Col`) is renamed to
`Color` so the matching `"Geometry Nodes"` modifier can read it. The geo-nodes
graph instances a small primitive (cube/icosphere) at each point, coloured
via that attribute. The hidden `cube_instance` object is referenced through
an Object Info node — we don't need to keep it visible.

Input format
------------
The script reads `.ply` files from `<input_dir>/recon/`. Each `.ply` holds a
dense regular grid of points (one per voxel of the NeRF grid the model
produced) with per-vertex RGB colours.

Producing those files from the detokenizer
------------------------------------------
`slmm.generation.detokenizers.nerf.NerfDetokenizer.detokenize` doesn't stash
the coloured-points array in `data_cross_modal_comparison`, so re-decode the
NeRF tokens after generation and rebuild the same array the detokenizer
internally builds for `wandb.Object3D` logging:

    decoded = unwrap_model(nerf_tok).decode_tokens(
        tokens=out_dict_manual["nerf_outputs"]["tensor"],
        centers=out_dict_manual["nerf_outputs"]["centers"],
    )["grid"]  # (B, 4, H, W, D) — RGBα
    rgb = decoded[sample_idx, :3]
    H, W, D = rgb.shape[1:]
    xs = torch.linspace(-1, 1, H)
    ys = torch.linspace(-1, 1, W)
    zs = torch.linspace(-1, 1, D)
    x, y, z = torch.meshgrid(xs, ys, zs, indexing="ij")
    points = torch.stack([x, y, z], dim=-1)
    rgb_uint8 = (rgb.permute(1, 2, 3, 0) * 255).clamp(0, 255).to(torch.uint8)
    coloured = torch.cat([points, rgb_uint8], dim=-1).view(-1, 6).cpu().numpy()
    # write with open3d:
    pcd = o3d.geometry.PointCloud()
    pcd.points  = o3d.utility.Vector3dVector(coloured[:, :3])
    pcd.colors  = o3d.utility.Vector3dVector(coloured[:, 3:].astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(out_dir / f"nerf_{uid}_{sample_idx}.ply", pcd)
"""

import bpy
import os
import sys
import math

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


def rename_color_attribute(obj):
    """
    Rename the default color attribute from "Col" to "Color".
    If "Col" exists, a new attribute "Color" is created and data copied,
    then the old "Col" is removed.
    """
    mesh = obj.data
    if "Col" not in mesh.color_attributes:
        print("      Warning: No color attribute named 'Col' found. Skipping rename.")
        return

    # Get the old attribute
    old_attr = mesh.color_attributes["Col"]
    domain = old_attr.domain
    data_type = old_attr.data_type  # should be 'FLOAT_COLOR'

    # Create a new attribute with the desired name
    new_attr = mesh.color_attributes.new(name="Color", domain=domain, type=data_type)

    # Copy data using foreach_get/set with a buffer
    # Each color has 4 floats (RGBA)
    buffer = [0.0] * (len(old_attr.data) * 4)
    old_attr.data.foreach_get("color", buffer)
    new_attr.data.foreach_set("color", buffer)

    # Remove the old attribute
    mesh.color_attributes.remove(old_attr)


def add_geometry_nodes_modifier(obj):
    """Add a Geometry Nodes modifier to the object and assign the node tree."""
    node_group = bpy.data.node_groups.get("Geometry Nodes")
    if node_group is None:
        print("Error: Node group 'Geometry Nodes' not found in the blend file.")
        return False

    mod = obj.modifiers.new(name="GeometryNodes", type='NODES')
    mod.node_group = node_group
    return True


def hide_existing_meshes_from_render(keep_names=("Cube",)):
    """`nerf_grid.blend` ships with example placeholders (`PointCloudObjTree`,
    `PointCloudObjHouse`, …) and a backdrop floor plane (some versions of the
    blend ship one as a CURVE / EMPTY rather than a MESH, which is why the
    older mesh-only filter let it slip through). Hide every renderable object
    already in the scene before we start importing — this includes meshes,
    curves, lattices, etc. — except those listed in `keep_names`.

    The default `keep_names=("Cube",)` keeps the small black bounding-box
    wireframe `Cube` visible (a 0.7^3 frame around the point cloud), which is
    part of the canonical look for these renders. The geo-nodes' Object Info
    node still picks up `cube_instance` regardless of its render visibility.

    Lights, cameras and light probes are never touched.
    """
    n = 0
    keep = set(keep_names)
    skip_types = {'LIGHT', 'CAMERA', 'LIGHT_PROBE'}
    for obj in bpy.data.objects:
        if obj.type in skip_types or obj.name in keep:
            continue
        if not obj.hide_render:
            obj.hide_render = True
            n += 1
    if n:
        print(f"  Hid {n} pre-existing object(s) from render "
              f"(keeping: {sorted(keep)}).")


def _get_scene_compositor_tree(scene):
    """Return the scene's compositor node tree across Blender versions."""
    tree = getattr(scene, "compositing_node_group", None)
    if tree is not None:
        return tree
    return getattr(scene, "node_tree", None)


def _bypass_alpha_over_nodes(tree):
    """Patch the compositor so Alpha Over nodes don't paint a solid background
    under the render. Same fix as in `render_triplane.py` / `render_sdf.py`."""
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
    """Process all .ply files in input_subdir.

    When `cameras` is non-None and `view_indices` is non-empty, additionally
    renders one aligned view per selected view index into
    `<output_subdir>/<base>_aligned_view_NN.png`, with the scene camera
    rotated around the world origin to match each view's orientation. The
    canonical render (`<base>.png`) is unaffected."""
    if not os.path.isdir(input_subdir):
        print(f"  Warning: Input subdirectory '{input_subdir}' does not exist. Skipping.")
        return

    ply_files = [f for f in os.listdir(input_subdir) if f.lower().endswith('.ply')]
    if not ply_files:
        print(f"  No .ply files found in '{input_subdir}'. Skipping.")
        return

    os.makedirs(output_subdir, exist_ok=True)

    for ply_file in ply_files:
        print(f"    >>> Processing: {ply_file}")
        ply_path = os.path.join(input_subdir, ply_file)

        # Deselect everything
        bpy.ops.object.select_all(action='DESELECT')

        # Import the PLY file
        bpy.ops.wm.ply_import(filepath=ply_path)
        imported_objects = [o for o in bpy.context.selected_objects if o.type == 'MESH']

        if not imported_objects:
            print(f"      No mesh found in {ply_file}, skipping.")
            continue

        new_obj = imported_objects[0]

        # ----- Rename color attribute from "Col" to "Color" -----
        rename_color_attribute(new_obj)

        # ----- Apply transform -----
        new_obj.location = (0.0, 0.0, 0.0)
        # Was math.radians(180.0) — flipped 180° around Z so the canonical
        # partfield camera sees the front of the colour grid.
        new_obj.rotation_euler = (0.0, 0.0, 0.0)
        new_obj.scale = (0.35, 0.35, 0.35)

        base_name = os.path.splitext(ply_file)[0]

        # ----- Add Geometry Nodes modifier -----
        if not add_geometry_nodes_modifier(new_obj):
            bpy.data.objects.remove(new_obj, do_unlink=True)
            continue

        # Force update of the dependency graph
        bpy.context.view_layer.update()

        # ----- Render -----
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

        # ----- threejs export (after render so we don't disturb modifiers) -----
        # The GN graph in `nerf_grid.blend` runs `Mesh to Points → Set
        # Material → Group Output`, producing a POINTCLOUD geometry that
        # Cycles renders as little spheres via the material. That POINTCLOUD
        # is invisible to glTF — `convert(target='MESH')` strips the mesh
        # back to zero verts. Bypass the GN graph entirely: build a real
        # merged cube-instance mesh from the source point cloud + per-point
        # `scale` attribute, then export that.
        maybe_export_threejs_glb(new_obj, threejs_root, modality, base_name,
                                 instance_shape='cube',
                                 instance_size_attr='scale',
                                 instance_size=0.01)

        # ----- Clean up -----
        bpy.data.objects.remove(new_obj, do_unlink=True)

def main():
    args = parse_render_argv()
    input_dir, output_dir = args.input_dir, args.output_dir
    if input_dir is None:
        print("Usage: blender nerf_grid.blend -b -P render_nerf_outputs.py -- "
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

    print("\nBatch Processing Complete.")

if __name__ == "__main__":
    main()
