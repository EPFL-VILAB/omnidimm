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
Usage: blender partfield.blend -b -P render_partfield.py -- <input_dir> <output_dir>

Target blend file
-----------------
This script is wired up for `viz/blender/partfield.blend`. It imports each
`.ply` (a coloured point cloud — xyz + RGB per vertex) as a mesh, applies the
shared `Material.002` material, and attaches a `"Geometry Nodes"` modifier
that converts the mesh vertices into rendered points (matches the modifier
already on the hidden `partfield_feats` placeholder in the blend).

Input format
------------
The script reads `.ply` files from `<input_dir>/recon/`. Each `.ply` is a
coloured point cloud where:
  - vertex positions are sampled from the source mesh
  - per-vertex RGB encodes the part-cluster assignment

Producing those files from the detokenizer
------------------------------------------
`slmm.generation.detokenizers.partfield.PartfieldDetokenizer.detokenize`
returns the partfield triplanes; turning them into a coloured point cloud
needs the *source mesh* too (for sampling 100k surface points and computing
per-point part features). The flow:

    output_partfield, _ = gather_data_to_decode_simple(
        recon_data=out_dict_manual["partfield"], keys=[uid],
        tokenizer=partfield_tok, device=device,
        test_tok_noising=False, use_original_data=False, modality_dataset=None,
    )
    partfield_planes = output_partfield["recon"]["images"][sample_idx]
    mesh = partfield_dataset.load_mesh(mesh_path)
    points = partfield_dataset.sample_points_for_planes(mesh)
    _, point_feats = partfield_dataset.get_point_cloud_part_features(
        partfield_planes, points.to(partfield_planes)
    )
    _, clustered_pcl = partfield_dataset.cluster_features_kmeans(
        point_feats, gt=points.numpy(), n_clusters=6,
    )
    # clustered_pcl is an open3d PointCloud — write directly:
    o3d.io.write_point_cloud(out_dir / f"partfield_{uid}_{sample_idx}.ply", clustered_pcl)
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


def add_geometry_nodes_modifier(obj, modifier_name, node_group_name):
    """Add a Geometry Nodes modifier to the object with the given node group."""
    # Ensure the node group exists
    node_group = bpy.data.node_groups.get(node_group_name)
    if not node_group:
        print(f"      Error: Node group '{node_group_name}' not found. Cannot add modifier.")
        return False

    # Add the modifier
    mod = obj.modifiers.new(name=modifier_name, type='NODES')
    mod.node_group = node_group
    return True


def hide_existing_meshes_from_render():
    """`partfield.blend` ships with placeholder `partfield_feats(.001/.002)`
    objects plus a backdrop floor (sometimes a CURVE / EMPTY rather than a
    MESH, which is how the older mesh-only filter let it slip through into
    the render). Hide every renderable object already in the scene before we
    start importing — meshes, curves, lattices, etc. — keeping only lights,
    cameras and light probes. Anything we import afterwards is unaffected."""
    n = 0
    skip_types = {'LIGHT', 'CAMERA', 'LIGHT_PROBE'}
    for obj in bpy.data.objects:
        if obj.type in skip_types:
            continue
        if not obj.hide_render:
            obj.hide_render = True
            n += 1
    if n:
        print(f"  Hid {n} pre-existing object(s) from render.")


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
    """Process all .ply files in input_subdir, render and save to output_subdir.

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

        # Import PLY file (try both possible operators)
        try:
            bpy.ops.wm.ply_import(filepath=ply_path)
        except AttributeError:
            bpy.ops.import_mesh.ply(filepath=ply_path)

        # Get imported objects (should be selected)
        imported_objects = [o for o in bpy.context.selected_objects if o.type == 'MESH']
        if not imported_objects:
            print(f"      No mesh imported from {ply_file}, skipping.")
            continue

        point_cloud = imported_objects[0]  # Assume first mesh is the point cloud

        # ----- Apply required transform -----
        point_cloud.location = (0.0, 0.0, 0.0)
        point_cloud.rotation_mode = 'XYZ'
        # Was math.radians(180) — flipped 180° around Z so the canonical
        # partfield camera sees the front of the part-coloured cloud.
        point_cloud.rotation_euler = (0.0, 0.0, 0.0)
        point_cloud.scale = (0.4, 0.4, 0.4)

        # ----- Assign material "Material.002" -----
        mat = bpy.data.materials.get("Material.002")
        if mat:
            if point_cloud.data.materials:
                point_cloud.data.materials[0] = mat
            else:
                point_cloud.data.materials.append(mat)
        else:
            print("      Warning: Material 'Material.002' not found.")

        base_name = os.path.splitext(ply_file)[0]

        # ----- Add Geometry Nodes modifier -----
        if add_geometry_nodes_modifier(point_cloud, "GeometryNodes", "Geometry Nodes"):
            # Force dependency graph update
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
            # Rotate the camera around the origin to match each 2D view's
            # orientation, keeping the modality SRT and the blend's lighting.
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
            # The GN graph in `partfield.blend` runs `Mesh to Points → Set
            # Material → Group Output`, producing a POINTCLOUD geometry that
            # Cycles renders as little spheres via the material. That
            # POINTCLOUD is invisible to glTF — `convert(target='MESH')`
            # strips the mesh back to zero verts. Bypass the GN graph
            # entirely: build a real merged sphere-instance mesh from the
            # source point cloud's vertex colours, then export that.
            maybe_export_threejs_glb(point_cloud, threejs_root, modality,
                                     base_name,
                                     instance_shape='sphere',
                                     instance_size=0.005)
        else:
            print(f"      Skipping render for {ply_file} (could not add modifier).")

        # Clean up: delete the imported object
        bpy.data.objects.remove(point_cloud, do_unlink=True)

def main():
    args = parse_render_argv()
    input_dir, output_dir = args.input_dir, args.output_dir
    if input_dir is None or output_dir is None:
        print("Usage: blender partfield.blend -b -P render_partfield.py -- "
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
