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
"""Extract an object's axis-aligned bounding box in Blender's normalized frame.

The bounds use evaluated Blender geometry, scaled to diagonal two and centered at the origin. The
text bbox modality uses the resulting six coordinates.
"""

from __future__ import annotations

import math
import os
import sys
from argparse import ArgumentParser

import bpy
from mathutils import Vector


def clear_scene() -> None:
    """Remove imported scene objects while retaining Blender's camera and lights."""
    for obj in list(bpy.data.objects):
        if obj.type not in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)


def unhide_all_objects() -> None:
    """Make imported objects participate in the evaluated bounding box."""
    for obj in bpy.context.scene.objects:
        obj.hide_set(False)
        obj.hide_viewport = False
        obj.hide_render = False


def set_all_to_object_mode() -> None:
    """Leave edit/pose mode before applying imported transforms."""
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in bpy.context.scene.objects:
        if obj.mode != "OBJECT":
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="OBJECT")


def find_armature(obj):
    """Find the armature that owns ``obj``, if any."""
    parent = obj.parent
    while parent:
        if parent.type == "ARMATURE":
            return parent
        parent = parent.parent
    return None


def reset_armature_pose(mesh_objects) -> None:
    """Clear imported pose transforms before measuring the mesh."""
    transformed = set()
    for obj in mesh_objects:
        armature = find_armature(obj)
        if armature is None or armature.name in transformed:
            continue
        bpy.context.view_layer.objects.active = armature
        if armature.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.transforms_clear()
        bpy.ops.object.mode_set(mode="OBJECT")
        transformed.add(armature.name)


def clear_animations_and_drivers(mesh_objects) -> None:
    """Remove animation and constraints that would make the measured pose non-deterministic."""
    for obj in mesh_objects:
        armature = find_armature(obj)
        if armature is not None:
            if armature.animation_data:
                armature.animation_data_clear()
            for constraint in list(armature.constraints):
                armature.constraints.remove(constraint)
            armature.scale = (1, 1, 1)
            bpy.context.view_layer.objects.active = armature
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        if obj.animation_data:
            obj.animation_data_clear()
        for constraint in list(obj.constraints):
            obj.constraints.remove(constraint)
        obj.scale = (1, 1, 1)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)


def load_object(object_path: str, forward_axis: str = "X", up_axis: str = "Z"):
    """Load a supported mesh and return all imported mesh objects."""
    lower = object_path.lower()
    if lower.endswith((".glb", ".gltf")):
        bpy.ops.import_scene.gltf(filepath=object_path, merge_vertices=True)
    elif lower.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=object_path)
    elif lower.endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=object_path, forward_axis=forward_axis, up_axis=up_axis)
    else:
        raise ValueError(f"Unsupported file type: {object_path}")
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def compute_bounding_box(mesh_objects):
    """Return the evaluated, axis-aligned world-space bounds."""
    minimum = Vector((float("inf"), float("inf"), float("inf")))
    maximum = Vector((float("-inf"), float("-inf"), float("-inf")))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    found = False

    for obj in mesh_objects:
        if not obj.visible_get() or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            for vertex in mesh.vertices:
                point = evaluated.matrix_world @ vertex.co
                minimum = Vector(tuple(min(minimum[i], point[i]) for i in range(3)))
                maximum = Vector(tuple(max(maximum[i], point[i]) for i in range(3)))
                found = True
        finally:
            evaluated.to_mesh_clear()

    if not found:
        raise RuntimeError("no visible evaluated mesh vertices to compute a bounding box")
    return minimum, maximum


def normalize_bbox(raw_min: Vector, raw_max: Vector):
    """Map raw Blender world bounds to the normalized coordinate frame."""
    center = (raw_min + raw_max) / 2.0
    size = raw_max - raw_min
    diagonal = size.length
    if not math.isfinite(diagonal) or diagonal <= 0:
        raise ValueError(f"mesh has a degenerate bounding-box diagonal: {diagonal}")
    scale = 2.0 / diagonal
    return scale * (raw_min - center), scale * (raw_max - center)


def get_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--forward_axis", default="X")
    parser.add_argument("--up_axis", default="Z")
    return parser


def main(args) -> None:
    clear_scene()
    mesh_objects = load_object(args.input, args.forward_axis, args.up_axis)
    if not mesh_objects:
        raise RuntimeError(f"no mesh objects loaded from {args.input}")

    unhide_all_objects()
    set_all_to_object_mode()

    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objects:
        armature = find_armature(obj)
        if armature is not None:
            armature.select_set(True)
        obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objects[0]

    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")
    reset_armature_pose(mesh_objects)
    clear_animations_and_drivers(mesh_objects)
    bpy.context.view_layer.update()

    raw_min, raw_max = compute_bounding_box(mesh_objects)
    norm_min, norm_max = normalize_bbox(raw_min, raw_max)
    values = [
        float(norm_min[0]),
        float(norm_min[1]),
        float(norm_min[2]),
        float(norm_max[0]),
        float(norm_max[1]),
        float(norm_max[2]),
    ]
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError(f"normalised bbox contains non-finite values: {values}")
    if any(value < -1.000001 or value > 1.000001 for value in values):
        raise ValueError(f"normalised bbox escaped [-1, 1]: {values}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(" ".join(f"{float(value):.9g}" for value in values) + "\n")
    print(f"normalised bbox: {values}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    main(get_parser().parse_args(argv))
