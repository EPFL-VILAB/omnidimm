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
Usage: blender triplane_viz_tensorrt.blend -b -P render_triplane.py -- <input_dir> <output_dir>

Target blend file
-----------------
This script is wired up for `viz/blender/triplane_viz_tensorrt.blend`, where the
three plane objects each carry their own image-texture material:

    plane_xy → material `plane_bot`   → top view
    plane_xz → material `plane_side`  → side view
    plane_yz → material `plane_front` → front view

Each material has a single Image Texture node at the top level; we swap that
node's `.image` with the corresponding split for each composite. The other
triplane blends in `viz/blender/` (`triplane.blend`, `triplane_flat_planes.blend`)
texture different geometry and won't render correctly with this script.

Input format
------------
The script reads composite triplane PCA images from `<input_dir>/recon/`. Each
file is a single PNG of shape (H, 3*W) where the three planes are stacked
horizontally in the order **top | side | front** (matching the order
TriplaneDetokenizer's `_generate_plane_images` produces). The script splits
each composite into three plane textures in-memory, assigns them to the
`plane_xy` / `plane_xz` / `plane_yz` objects, and renders one PNG per object.

The view preparation and rendering are handled by this single script.

Producing those files from the detokenizer
------------------------------------------
`slmm.generation.detokenizers.triplane.TriplaneDetokenizer.detokenize` builds
the same horizontal-stack composite internally via
`TriplaneDataset.get_pca_plane_image` + `np.concatenate(..., axis=1)`. To get
those composites onto disk, re-run the conversion off the decoded plane
tensor (the detokenizer does not stash it) and save with PIL:

    from einops import rearrange
    from PIL import Image as PILImage
    from omnidimm.tokenizers.triplane.dataset import TriplaneDataset
    from omnidimm.utils.distributed import unwrap_model

    decoded = unwrap_model(triplane_tok).decode_tokens(
        tokens=out_dict_manual["triplane"]["tensor"],
        centers=out_dict_manual["triplane"]["centers"],
    )["plane"]  # (B, 3, C, H, W)

    for sample_idx, sample in enumerate(decoded):
        plane_imgs = [TriplaneDataset.get_pca_plane_image(p.cpu().numpy()) for p in sample]
        composite = np.concatenate(plane_imgs, axis=1)  # (H, 3*W, 3) uint8, top|side|front
        out_dir = render_input_root / "recon"
        out_dir.mkdir(parents=True, exist_ok=True)
        PILImage.fromarray(composite).save(out_dir / f"triplane_{uid}_{sample_idx}.png")
"""

import bpy
import os
import sys
from pathlib import Path

import numpy as np

# Add post_processing/3D to path so we can import the shared threejs helper.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _threejs_export import parse_render_argv, should_skip_render  # noqa: E402


# In `triplane_viz_tensorrt.blend` the three plane objects each have their own
# image-texture material wired to the right view. We index split images by
# object name and let the existing material/UV setup handle the rest.
# Order matches TriplaneDetokenizer._generate_plane_images: planes are
# concatenated as plane[0] | plane[1] | plane[2] = top | side | front =
# plane_xy | plane_xz | plane_yz.
PLANE_OBJECTS = ["plane_xy", "plane_xz", "plane_yz"]


def split_composite_to_plane_images(composite_path: Path):
    """Load a composite triplane PCA PNG and split it into three Blender Image
    data-blocks in memory (no temp files). Returns dict {plane_name: bpy.types.Image}.
    """
    src = bpy.data.images.load(str(composite_path), check_existing=False)
    W, H = src.size  # bpy reports (width, height)

    if W == 0 or H == 0:
        bpy.data.images.remove(src)
        raise ValueError(f"Could not load image data from {composite_path}.")
    if W % 3 != 0:
        bpy.data.images.remove(src)
        raise ValueError(
            f"Composite {composite_path.name} has width {W} which is not divisible by 3 — "
            "expected a horizontal stack of three plane images (top|side|front)."
        )

    # Blender's `pixels` is a flat float-RGBA buffer (H * W * 4) with row 0 at
    # the bottom. Width-axis slicing preserves the orientation on round-trip.
    pixels = np.array(src.pixels[:], dtype=np.float32).reshape(H, W, 4)
    bpy.data.images.remove(src)

    plane_w = W // 3
    out = {}
    for i, plane_name in enumerate(PLANE_OBJECTS):
        crop = pixels[:, i * plane_w:(i + 1) * plane_w, :]
        new_img = bpy.data.images.new(
            f"{composite_path.stem}_{plane_name}", plane_w, H, alpha=True,
        )
        new_img.pixels = crop.flatten().tolist()
        new_img.update()
        out[plane_name] = new_img
    return out


def _find_image_texture_node(node_tree):
    """Walk a node tree and any nested node groups, returning the first
    Image Texture node encountered. Returns (node_or_None, path_string)."""
    stack = [(node_tree, "")]
    while stack:
        tree, prefix = stack.pop()
        for node in tree.nodes:
            label = f"{prefix}{node.name}" if prefix else node.name
            if node.type == 'TEX_IMAGE':
                return node, label
            if node.type == 'GROUP' and node.node_tree is not None:
                stack.append((node.node_tree, f"{label} > "))
    return None, ""


def assign_image_to_plane(plane_name: str, image: bpy.types.Image) -> bool:
    """Swap the image on the first Image Texture node of the named plane
    object's first material. Recurses into node groups in case the texture
    node lives inside one."""
    obj = bpy.data.objects.get(plane_name)
    if obj is None:
        print(f"      Warning: Object '{plane_name}' not found.")
        return False
    if not obj.material_slots:
        print(f"      Warning: Object '{plane_name}' has no material.")
        return False
    mat = obj.material_slots[0].material
    if not mat or not mat.node_tree:
        print(f"      Warning: Material missing or has no node tree for '{plane_name}'.")
        return False
    image_node, _ = _find_image_texture_node(mat.node_tree)
    if not image_node:
        node_summary = ", ".join(sorted({n.type for n in mat.node_tree.nodes}))
        print(
            f"      Warning: No Image Texture node found in material '{mat.name}' "
            f"(top-level node types: {node_summary}). Make sure you're loading "
            "viz/blender/triplane_viz_tensorrt.blend."
        )
        return False
    image_node.image = image
    return True


def process_composite(composite_path: Path, output_path: Path,
                      *, threejs_dir: Path | None = None):
    """Split one composite, assign each plane image to its plane object,
    render to PNG, and (optionally) export the textured planes as a `.glb`
    for the threejs viewer before tearing down the per-composite images."""
    plane_images = split_composite_to_plane_images(composite_path)
    try:
        for plane_name, img in plane_images.items():
            if not assign_image_to_plane(plane_name, img):
                return False

        bpy.context.view_layer.update()
        if should_skip_render():
            print(f"    Skipped render: {output_path}")
        else:
            bpy.context.scene.render.filepath = str(output_path)
            bpy.ops.render.render(write_still=True)
            print(f"    Rendered: {output_path}")

        # Threejs export must happen WHILE the images are still bound to
        # the plane materials; the `finally` below drops them.
        if threejs_dir is not None:
            export_triplane_glb(threejs_dir, composite_path.stem)
        return True
    finally:
        # Drop the per-composite image data-blocks so memory doesn't balloon
        # across many renders.
        for img in plane_images.values():
            bpy.data.images.remove(img)


def export_triplane_glb(threejs_dir: Path, base_name: str):
    """Export the three already-textured plane objects (`plane_xy`, `plane_xz`,
    `plane_yz`) as a single `.glb` so a threejs viewer can show the same
    three textured planes the Blender render shows.

    Two GLBs are written per composite:

      `<base_name>.glb`           — planes in their blend-file positions
                                    (the "pushed back" inside-corner view
                                    used for the Blender render).
      `<base_name>_centered.glb`  — duplicates of the same three planes
                                    with `location=(0, 0, 0)`, so they
                                    intersect at the origin to form a
                                    proper orthogonal triplane.

    The plane materials reference image data-blocks held in `bpy.data.images`.
    glTF exports these as embedded PNGs (one per plane);
    `export_image_format='AUTO'` keeps the original PNG encoding without
    re-compressing.

    Note: the existing materials use Blender shader graphs that may include
    Mix nodes / fresnel / roughness — glTF is limited to Principled BSDF,
    so the gltf exporter walks the graph looking for an Image Texture node
    feeding `Base Color`. The `triplane_viz_tensorrt.blend` materials are
    structured this way (single Image Texture → Principled), so the export
    round-trip preserves the per-plane image."""
    bpy.context.view_layer.update()

    # ---- Variant 1: original blend-file positions ----
    bpy.ops.object.select_all(action='DESELECT')
    selected = []
    for plane_name in PLANE_OBJECTS:
        obj = bpy.data.objects.get(plane_name)
        if obj is None:
            print(f"      Warning: '{plane_name}' missing — skipping in GLB.")
            continue
        # Make the object renderable + temporarily un-hide it for export
        # (the planes ship with `hide_render=False` in the blend, but the
        # viewport visibility flag can also affect `use_selection=True`).
        obj.hide_set(False)
        obj.hide_render = False
        obj.select_set(True)
        selected.append(obj)
    if not selected:
        print("      No plane objects to export; skipping GLB.")
        return
    bpy.context.view_layer.objects.active = selected[0]

    out_path = threejs_dir / f"{base_name}.glb"
    # `export_apply=False` because the planes have no modifiers.
    # `export_materials='EXPORT'` packs the per-plane image textures into
    # the glb. `use_selection=True` restricts the export to just the planes.
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        use_selection=True,
        export_format='GLB',
        export_apply=False,
        export_materials='EXPORT',
        export_image_format='AUTO',
    )
    print(f"      Exported threejs GLB: {out_path}")

    # ---- Variant 2: planes centered at the origin ----
    # Duplicate each plane (keeping the material link so the textures still
    # come through), zero out its location, export, then drop the
    # duplicates so subsequent composites still bind to the originals.
    bpy.ops.object.select_all(action='DESELECT')
    centered = []
    for src in selected:
        dup = src.copy()
        if src.data is not None:
            dup.data = src.data.copy()
        dup.name = f"{src.name}_centered"
        dup.location = (0.0, 0.0, 0.0)
        # Keep the same orientation (rotation_*) and scale — only the
        # offset changes, so each duplicate's plane normal still matches
        # the original (XY / XZ / YZ).
        bpy.context.collection.objects.link(dup)
        dup.select_set(True)
        centered.append(dup)
    if not centered:
        print("      No centered duplicates produced; skipping centered GLB.")
        return
    bpy.context.view_layer.objects.active = centered[0]
    bpy.context.view_layer.update()

    centered_path = threejs_dir / f"{base_name}_centered.glb"
    try:
        bpy.ops.export_scene.gltf(
            filepath=str(centered_path),
            use_selection=True,
            export_format='GLB',
            export_apply=False,
            export_materials='EXPORT',
            export_image_format='AUTO',
        )
        print(f"      Exported threejs GLB: {centered_path}")
    finally:
        for dup in centered:
            mesh_data = dup.data
            bpy.data.objects.remove(dup, do_unlink=True)
            # The centered duplicates are the only users of these mesh
            # copies; drop them too. Skip if some other object somehow
            # ended up referencing the data block.
            if mesh_data is not None and mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)


def process_subdir(input_sub: Path, output_sub: Path,
                   threejs_root=None, modality=None):
    """Render every PNG composite in input_sub."""
    if not input_sub.is_dir():
        print(f"  Warning: Subdirectory '{input_sub}' does not exist. Skipping.")
        return

    composites = sorted(
        p for p in input_sub.iterdir() if p.is_file() and p.suffix.lower() == ".png"
    )
    if not composites:
        print(f"  No PNG composites found in '{input_sub}'.")
        return

    output_sub.mkdir(parents=True, exist_ok=True)
    threejs_dir = None
    if threejs_root and modality:
        threejs_dir = Path(threejs_root) / modality
        threejs_dir.mkdir(parents=True, exist_ok=True)

    for cpath in composites:
        out_png = output_sub / f"{cpath.stem}.png"
        print(f"    >>> Processing: {cpath.name}")
        process_composite(cpath, out_png, threejs_dir=threejs_dir)


def _get_scene_compositor_tree(scene):
    """Return the scene's compositor node tree across Blender versions.

    Blender 5.x exposes it as `scene.compositing_node_group`; older versions
    used `scene.node_tree`. Returns None if neither has a tree set.
    """
    tree = getattr(scene, "compositing_node_group", None)
    if tree is not None:
        return tree
    return getattr(scene, "node_tree", None)


def _bypass_alpha_over_nodes(tree):
    """Patch a compositor tree so Alpha Over nodes don't paint a solid
    background under the render.

    `triplane_viz_tensorrt.blend` ends its compositing graph with an Alpha
    Over compositing the rendered image over a constant white RGB. That
    discards the alpha channel in the saved PNG even when
    `render.film_transparent` is True. We rewire each Alpha Over so any
    consumer of its `Image` output reads directly from whatever feeds its
    `Foreground` input, then drop the now-orphan Alpha Over.
    """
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
            # Nothing feeding Foreground — nothing useful to reroute. Just
            # leave the node in place; Blender will treat the unconnected
            # input as the socket default.
            continue

        outgoing = [l for l in tree.links if l.from_node == node]
        targets = [(l.to_socket,) for l in outgoing]
        for link in outgoing:
            tree.links.remove(link)
        for (to_socket,) in targets:
            tree.links.new(fg_socket, to_socket)
        tree.nodes.remove(node)
        bypassed += 1

    return bypassed


def configure_transparent_background():
    """Render the world background as alpha-zero so the saved PNGs are
    transparent everywhere the planes don't cover. Works for both Cycles and
    Eevee in Blender 4+ via `render.film_transparent`. Also patches the scene
    compositor to remove any Alpha Over nodes overlaying a solid background
    (see `_bypass_alpha_over_nodes` for why)."""
    scene = bpy.context.scene
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'

    n = _bypass_alpha_over_nodes(_get_scene_compositor_tree(scene))
    if n:
        print(f"  Bypassed {n} Alpha Over node(s) in compositor for transparency.")


def main():
    input_dir, output_dir, threejs_root, modality = parse_render_argv()
    if input_dir is None or output_dir is None:
        print("Usage: blender triplane.blend -b -P render_triplane.py -- "
              "<input_dir> <output_dir> [<threejs_root> <modality>]")
        return

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    subdirs = ['recon']

    if not input_path.is_dir():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    output_path.mkdir(parents=True, exist_ok=True)

    configure_transparent_background()

    for sub in subdirs:
        print(f"\n=== Processing subdirectory: {sub} ===")
        process_subdir(input_path / sub, output_path / sub,
                       threejs_root=threejs_root, modality=modality)

    print("\nBatch rendering complete.")


if __name__ == "__main__":
    main()
