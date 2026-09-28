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
Usage: blender sdf.blend -b -P render_sdf.py -- <input_dir> <output_dir>

Target blend file
-----------------
This script is wired up for `viz/blender/sdf.blend`, which contains a
`distance_plane` mesh whose Geometry Nodes modifier has an Object Info node
named `MESH_INPUT`. We import each `.obj`, point that node at the imported
mesh, and render — so the geometry-nodes graph drives the SDF visualisation
off whatever mesh we hand it.

Input format
------------
The script reads `.obj` files from `<input_dir>/recon/`. Each `.obj` is the
isosurface-extracted mesh corresponding to one decoded SDF grid.

Producing those files from the detokenizer
------------------------------------------
`slmm.generation.detokenizers.sdf.SdfDetokenizer.detokenize` already runs
marching cubes on every variant and returns the meshes as trimesh objects in
`data_cross_modal_comparison[variant]["mesh"]`. To feed them into this
script, just export each one:

    out_dir = render_input_root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    for sample_idx, mesh in enumerate(payload["mesh"]):
        mesh.export(out_dir / f"sdf_{uid}_{sample_idx}.obj")
"""

import bpy
import os
import sys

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


def update_geonode_input(target_obj, new_obj, node_name=None):
    """Assign new_obj to the Object input of an Object Info node inside any
    Geometry Nodes modifier on target_obj.

    If `node_name` is provided we try an exact-name match first; otherwise we
    fall back to the first OBJECT_INFO node we find. The blend in this repo
    ships the node as `'Object Info'`, but older versions referenced it as
    `'MESH_INPUT'` — be tolerant of both."""
    for mod in target_obj.modifiers:
        if mod.type != 'NODES' or not mod.node_group:
            continue
        candidate = None
        if node_name is not None:
            named = mod.node_group.nodes.get(node_name)
            if named and named.type == 'OBJECT_INFO':
                candidate = named
        if candidate is None:
            for node in mod.node_group.nodes:
                if node.type == 'OBJECT_INFO':
                    candidate = node
                    break
        if candidate is None:
            continue
        obj_socket = candidate.inputs.get('Object')
        if obj_socket is None:
            continue
        obj_socket.default_value = new_obj
        candidate.transform_space = 'RELATIVE'
        return True
    return False

def apply_material(obj):
    """Applies smooth shading and a clean, glossy material without use_nodes warning."""
    # 1. Apply Smooth Shading
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))

    # 2. Create or fetch the material
    mat_name = "CVPR_Clean_Mat"
    mat = bpy.data.materials.get(mat_name)

    if not mat:
        mat = bpy.data.materials.new(name=mat_name)
        if not mat.node_tree:
            mat.use_nodes = True

        nodes = mat.node_tree.nodes
        nodes.clear()

        node_principled = nodes.new(type='ShaderNodeBsdfPrincipled')
        node_output = nodes.new(type='ShaderNodeOutputMaterial')

        mat.node_tree.links.new(node_principled.outputs['BSDF'], node_output.inputs['Surface'])

        node_principled.inputs['Base Color'].default_value = (0.84, 0.78, 0.94, 1.0)
        node_principled.inputs['Roughness'].default_value = 0.40

    if not obj.data.materials:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat


def _get_scene_compositor_tree(scene):
    """Return the scene's compositor node tree across Blender versions."""
    tree = getattr(scene, "compositing_node_group", None)
    if tree is not None:
        return tree
    return getattr(scene, "node_tree", None)


def _bypass_alpha_over_nodes(tree):
    """Patch a compositor tree so Alpha Over nodes don't paint a solid
    background under the render. `sdf.blend` (like `triplane_viz_tensorrt.blend`)
    composites the rendered image over a constant white RGB at the end of its
    graph; this rewires every Alpha Over consumer to read directly from the
    Foreground source so the saved alpha channel survives."""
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


def hide_existing_meshes_from_render(keep_names=()):
    """`sdf.blend` ships with sample geometry (`house_combined`, `Object_2..16`,
    etc.) sitting at origin alongside the geo-nodes-driven `distance_plane`
    slice-plane visualisation — none of which we want in the final render
    when the goal is to show the imported SDF mesh on its own. Hide every
    mesh that's already in the scene before we start importing; pass
    `keep_names` if you ever want to preserve specific objects (e.g. the
    `distance_plane` slice viz). Anything we import afterwards is unaffected."""
    n = 0
    keep = set(keep_names)
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj.name in keep:
            continue
        if not obj.hide_render:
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
    """Process all .obj files in input_subdir, render them and save to output_subdir.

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

        # Import the new mesh
        bpy.ops.wm.obj_import(filepath=obj_path)
        imported_meshes = [o for o in bpy.context.selected_objects if o.type == 'MESH']

        if not imported_meshes:
            print(f"      No mesh found in {obj_file}, skipping.")
            continue

        new_mesh = imported_meshes[0]

        # ----- Reset transform -----
        new_mesh.location = (0.0, 0.0, 0.0)
        new_mesh.rotation_mode = 'QUATERNION'
        # Was (1, 0, 0, -20) — that pre-normalised quaternion was effectively
        # a ~180° rotation around Z (the X component is negligible at the
        # 1:20 magnitude ratio). Set to identity so the canonical partfield
        # camera sees the front of the marching-cubes mesh.
        new_mesh.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        new_mesh.scale = (0.5, 0.5, 0.5)

        # ----- Apply Better Aesthetics -----
        apply_material(new_mesh)

        base_name = os.path.splitext(obj_file)[0]

        # ----- threejs export (after SRT, before geo-nodes wiring) -----
        # Bake SRT into the mesh BEFORE we plug it into `distance_plane`'s
        # Object Info node — the geo-nodes graph reads world coords, and an
        # already-baked mesh keeps the SDF visualisation identical.
        maybe_export_threejs_glb(new_mesh, threejs_root, modality, base_name)

        # Plug the new mesh into the MESH_INPUT node
        distance_plane = bpy.data.objects.get("distance_plane")
        if not distance_plane:
            print("Error: 'distance_plane' object not found in the scene.")
            return

        if update_geonode_input(distance_plane, new_mesh, node_name="MESH_INPUT"):
            # Force update of the dependency graph
            bpy.context.view_layer.update()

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
        else:
            print(f"      Warning: Could not update Object Info node for {obj_file}")

        # Clean up: delete the imported mesh
        for obj in imported_meshes:
            bpy.data.objects.remove(obj, do_unlink=True)

def main():
    args = parse_render_argv()
    input_dir, output_dir = args.input_dir, args.output_dir
    if input_dir is None:
        print("Usage: blender sdf.blend -b -P render_sdf.py -- "
              "<input_dir> <output_dir> [<threejs_root> <modality>] "
              "[--cameras-json <path>]")
        return

    # Define the four subdirectory names
    subdirs = ['recon']

    # Check that input_dir exists
    if not os.path.isdir(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    # Create output directory (top-level)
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
