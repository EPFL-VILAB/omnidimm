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
Usage: blender mesh_base.blend -b -P render_mesh_cube3d.py -- <input_dir> <output_dir>

Target blend file
-----------------
This script is wired up for `viz/blender/mesh_base.blend`, which exposes the
pastel `lambert3SG` material. Each `.obj` is imported, transformed into the
canonical pose, and rendered with that material and the locked peach texture.

Input format
------------
The script reads `.obj` files from `<input_dir>/recon/`. Each `.obj` is the
mesh produced by the Cube3D mesh decoder for one decoded variant.

Producing those files from the detokenizer
------------------------------------------
`slmm.generation.detokenizers.mesh_cube3d.MeshCube3dDetokenizer.detokenize`
already runs the Cube3D mesh decoder on every variant and returns the meshes
as trimesh objects in `data_cross_modal_comparison[variant]["mesh"]`. To feed
them into this script, just export each one:

    out_dir = render_input_root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    for sample_idx, mesh in enumerate(payload["mesh"]):
        mesh.export(out_dir / f"mesh_{uid}_{sample_idx}.obj")
"""

import bpy
import os
import sys


MESH_MATERIAL_NAME = "lambert3SG"
MESH_SRGB_COLOR = (255 / 255, 214 / 255, 165 / 255)
MESH_DIFFUSE_ROUGHNESS = 0.3


def _srgb_to_linear(value):
    """Convert one normalized sRGB channel to Blender's linear color space."""
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def configure_mesh_material(material):
    """Apply the locked peach color and diffuse roughness to the mesh material."""
    linear = tuple(_srgb_to_linear(channel) for channel in MESH_SRGB_COLOR)
    rgba = (*linear, 1.0)
    material.diffuse_color = rgba
    if material.node_tree is None:
        return
    for node in material.node_tree.nodes:
        color_input = node.inputs.get("Color") or node.inputs.get("Base Color")
        if color_input is not None:
            color_input.default_value = rgba
        if node.type == "BSDF_DIFFUSE":
            roughness_input = node.inputs.get("Roughness")
            if roughness_input is not None:
                roughness_input.default_value = MESH_DIFFUSE_ROUGHNESS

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


def assign_material(obj, material_name):
    """Assign the named material to the object."""
    mat = bpy.data.materials.get(material_name)
    if not mat:
        print(f"      Warning: Material '{material_name}' not found. Skipping assignment.")
        return False

    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return True


def _get_scene_compositor_tree(scene):
    """Return the scene's compositor node tree across Blender versions."""
    tree = getattr(scene, "compositing_node_group", None)
    if tree is not None:
        return tree
    return getattr(scene, "node_tree", None)


def _bypass_alpha_over_nodes(tree):
    """Patch a compositor tree so Alpha Over nodes don't paint a solid
    background under the render. `mesh_base.blend` (like the other repo
    blends) ends its compositing graph with an Alpha Over compositing the
    rendered image over a constant white RGB; this rewires every Alpha Over
    consumer to read directly from the Foreground source so the saved alpha
    channel survives."""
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


def hide_existing_meshes_from_render():
    """`mesh_base.blend` ships with sample geometry (`house_combined`,
    `Object_2..16`, `mesh_23_cube3d_recon`, etc.) that overlaps the imported
    mesh at the origin and renders the wrong object. Hide every mesh that's
    already in the scene before we start importing — anything we import
    afterwards is unaffected."""
    n = 0
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and not obj.hide_render:
            obj.hide_render = True
            n += 1
    if n:
        print(f"  Hid {n} pre-existing mesh object(s) from render.")


def configure_transparent_background():
    """Render the world background as alpha-zero so the saved PNGs are
    transparent. Patches the scene compositor to remove any Alpha Over nodes
    overlaying a solid background (see `_bypass_alpha_over_nodes`)."""
    scene = bpy.context.scene
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'

    n = _bypass_alpha_over_nodes(_get_scene_compositor_tree(scene))
    if n:
        print(f"  Bypassed {n} Alpha Over node(s) in compositor for transparency.")


def process_subdir(input_subdir, output_subdir, threejs_root=None, modality=None,
                   cameras=None, view_indices=None, calibration_deg=None):
    """Process all .obj files in input_subdir, render and save to output_subdir.

    When `cameras` is non-None and `view_indices` is non-empty, additionally
    renders one aligned view per selected view index with the scene camera
    rotated around the world origin to match each view's orientation."""
    if not os.path.isdir(input_subdir):
        print(f"  Warning: Input subdirectory '{input_subdir}' does not exist. Skipping.")
        return

    obj_files = [f for f in os.listdir(input_subdir) if f.lower().endswith('.obj')]
    if not obj_files:
        print(f"  No .obj files found in '{input_subdir}'. Skipping.")
        return

    os.makedirs(output_subdir, exist_ok=True)

    for obj_file in obj_files:
        print(f"    >>> Processing: {obj_file}")
        obj_path = os.path.join(input_subdir, obj_file)

        # Deselect everything
        bpy.ops.object.select_all(action='DESELECT')

        # Import .obj file
        bpy.ops.wm.obj_import(filepath=obj_path)

        # Get imported objects
        imported_objects = [o for o in bpy.context.selected_objects if o.type == 'MESH']
        if not imported_objects:
            print(f"      No mesh imported from {obj_file}, skipping.")
            continue

        mesh_obj = imported_objects[0]  # Assume first mesh is the target

        # ----- Apply transform -----
        # Identity orientation. The legacy quaternion (1, 0, 0, 1) here was a
        # +90° Z rotation that compensated for `mesh_base.blend`'s historical
        # camera at yaw≈-131°; that camera has since been realigned to the
        # canonical partfield view (yaw=135°), so no compensating rotation is
        # needed.
        mesh_obj.location = (0.0, 0.0, 0.0)
        mesh_obj.rotation_mode = 'QUATERNION'
        mesh_obj.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        mesh_obj.scale = (0.5, 0.5, 0.5)

        # ----- Assign material -----
        if not assign_material(mesh_obj, MESH_MATERIAL_NAME):
            raise RuntimeError(f"Required mesh material {MESH_MATERIAL_NAME!r} is missing")
        configure_mesh_material(bpy.data.materials[MESH_MATERIAL_NAME])

        # Force update
        bpy.context.view_layer.update()

        base_name = os.path.splitext(obj_file)[0]

        # ----- threejs export (after material assignment, before render) -----
        # The any-to-any pipeline passes a threejs_root + modality so we
        # also write a render-ready .glb with the SRT baked in. We export
        # AFTER `assign_material()` so `lambert3SG` rides along on the
        # exported mesh — glTF translates Principled BSDF + base color and
        # any image-texture node into a PBR material the threejs viewer
        # renders out of the box.
        maybe_export_threejs_glb(mesh_obj, threejs_root, modality, base_name)

        # Render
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

        # Clean up: delete the imported mesh
        bpy.data.objects.remove(mesh_obj, do_unlink=True)

def main():
    args = parse_render_argv()
    input_dir, output_dir = args.input_dir, args.output_dir
    if input_dir is None:
        print("Usage: blender mesh_base.blend -b -P render_mesh_cube3d.py -- "
              "<input_dir> <output_dir> [<threejs_root> <modality>] "
              "[--cameras-json <path>]")
        return

    # The three subdirectory names
    subdirs = ['recon']

    # Check input directory
    if not os.path.isdir(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    # Create top-level output directory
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
