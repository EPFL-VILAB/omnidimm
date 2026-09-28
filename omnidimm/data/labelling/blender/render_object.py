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
import json
import math
import os
import random
from argparse import ArgumentParser

# bpy and mathutils are blender internal python modules
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

def _cosine_cdist(points, used):
    """Return pairwise cosine distances between two point sets."""
    points = np.asarray(points, dtype=np.float64)
    used = np.asarray(used, dtype=np.float64)
    points_norm = points / np.linalg.norm(points, axis=1, keepdims=True)
    used_norm = used / np.linalg.norm(used, axis=1, keepdims=True)
    return 1.0 - points_norm @ used_norm.T


def get_parser():
    parser = ArgumentParser(description="Render a 3D model using Blender.")
    parser.add_argument("--input", type=str, help="Path to the input 3D model.")
    parser.add_argument("--output", type=str, help="Path to the output renders.")
    parser.add_argument("--resolution_x", type=int, default=1024, help="Width of the output image.")
    parser.add_argument(
        "--resolution_y", type=int, default=1024, help="Height of the output image."
    )
    parser.add_argument(
        "--no_normalize_and_center",
        action="store_false",
        help="Do not normalize and center the object.",
        dest="normalize_and_center",
    )
    parser.add_argument(
        "--cam_sample_mode",
        type=str,
        choices=["random", "uniform", "important+random"],
        default="uniform",
        help="Camera mode.",
    )
    parser.add_argument(
        "--horizontal_angles", type=int, default=20, help="Number of horizontal angles."
    )
    parser.add_argument("--vertical_angles", type=int, default=9, help="Number of vertical angles.")
    parser.add_argument("--n_random_views", type=int, default=200, help="Number of random views.")
    parser.add_argument(
        "--camera_dist", type=float, default=2, help="Distance of the camera from the object."
    )
    # Optional camera perturbations; defaults preserve existing renders.
    parser.add_argument(
        "--fov_deg",
        type=float,
        default=0.0,
        help="Override the horizontal FOV in degrees. 0 = derive it from --camera_dist so the "
        "normalized unit sphere just fills the frame (the training convention, 60 deg at "
        "camera_dist 2). Pair with --frame_object to keep the framing fixed so that ONLY the "
        "perspective strength changes.",
    )
    parser.add_argument(
        "--frame_object",
        action="store_true",
        help="With --fov_deg: move the camera to distance 1/sin(fov/2) so the unit sphere still "
        "just fills the frame. Isolates FOV (perspective) from apparent size.",
    )
    parser.add_argument(
        "--cam_shift_x",
        type=float,
        default=0.0,
        help="Principal-point shift in units of the larger sensor dimension (Blender "
        "cam.data.shift_x). Moves the object OFF-CENTRE in the frame while keeping the viewing "
        "direction, i.e. reproduces the oblique-view error a real off-centre crop has. "
        "0.5 puts the object centroid on the frame edge.",
    )
    parser.add_argument("--cam_shift_y", type=float, default=0.0, help="See --cam_shift_x.")
    parser.add_argument(
        "--rgb_only", action="store_true",
        help="Render colour only, skipping the depth/normal/alpha passes. Needed on Blender 5.1+, "
             "which removed the compositor node types those passes are built from.",
    )
    parser.add_argument("--forward_axis", type=str, default="X", help="Forward axis for `.obj`.")
    parser.add_argument("--up_axis", type=str, default="Z", help="Up axis for `.obj`.")
    # Seed camera sampling when requested.
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed NumPy before sampling cameras."
    )

    return parser


def uniform_cam_sampler(args):
    for vert in range(args.vertical_angles):
        for horiz in range(args.horizontal_angles):
            # set the camera position
            theta = (horiz / args.horizontal_angles) * math.pi * 2
            phi = math.pi * (vert + 1) / (args.vertical_angles + 1)
            point = (
                args.camera_dist * math.sin(phi) * math.cos(theta),
                args.camera_dist * math.sin(phi) * math.sin(theta),
                args.camera_dist * math.cos(phi),
            )

            yield point, (0, phi, theta)


def random_cam_sampler(args):
    if getattr(args, "seed", None) is not None:
        np.random.seed(args.seed)
    used_views = []
    samples_per_step = 30
    for _ in range(args.n_random_views):
        # This function gives true uniform sampling over the sphere
        th_sample = (2 * np.pi) * np.random.random_sample(samples_per_step)
        phi_sample = np.arccos(2 * np.random.random_sample(samples_per_step) - 1)

        points_sample = np.array([
            np.sin(phi_sample) * np.cos(th_sample),
            np.sin(phi_sample) * np.sin(th_sample),
            np.cos(phi_sample),
        ]).T

        if not used_views:
            point_unscaled = points_sample[0].tolist()
            point = tuple(points_sample[0] * args.camera_dist)
            rot = (0, phi_sample[0], th_sample[0])
        else:
            # Compute distance between all points and used views
            # Cosine should be an exact proxy to measure distance between points on the sphere
            dists = _cosine_cdist(points_sample, np.array(used_views))

            # Find the point furthest from all used views
            min_idx = np.argmax(np.min(dists, axis=1))

            point_unscaled = points_sample[min_idx].tolist()
            point = tuple(points_sample[min_idx] * args.camera_dist)
            rot = (0, phi_sample[min_idx], th_sample[min_idx])

        yield point, rot

        used_views.append(point_unscaled)


def important_and_random_cam_sampler(args):
    # First yield the "important" views. These are views at important angles like (0,0,0) etc.
    # Views are defined here in (theta, phi) format in degrees.
    # Theta is the horizontal angle in [0, 360)
    # Phi is the vertical angle in [0, 180] where 0 is north pole and 180 is south pole
    important_views = []
    # Views 45 degrees apart at no elevation
    for angle in range(0, 360, 45):
        important_views.append((angle, 90))
    # Views at 30 degree elevation
    for angle in range(0, 360, 45):
        important_views.append((angle, 60))
    # Top and bottom views
    important_views.append((0, 0 + 1e-5))  # Small offset to avoid singularity
    important_views.append((0, 180 - 1e-5))

    for theta_deg, phi_deg in important_views:
        theta = math.radians(theta_deg)
        phi = math.radians(phi_deg)
        point = (
            args.camera_dist * math.sin(phi) * math.cos(theta),
            args.camera_dist * math.sin(phi) * math.sin(theta),
            args.camera_dist * math.cos(phi),
        )
        yield point, (0, phi, theta)

    # Now make up the rest of the views with random sampling
    n_important = len(important_views)
    n_random = args.n_random_views - n_important
    if n_random < 0:
        raise ValueError(
            f"Number of important views ({n_important}) exceeds total number of views ({args.n_random_views})"
        )

    for i, (point, rot) in enumerate(random_cam_sampler(args)):
        if i >= n_random:
            break
        yield point, rot


def _compositor_tree(scene):
    """Return the scene compositor node tree, creating one when needed."""
    tree = getattr(scene, "node_tree", None)
    if tree is not None:
        return tree
    group = getattr(scene, "compositing_node_group", None)
    if group is None:
        group = bpy.data.node_groups.new("Compositor", "CompositorNodeTree")
        scene.compositing_node_group = group
    return group


def _require_compositor_nodes(tree) -> None:
    """Raise if the compositor cannot create the depth/normal/alpha graph."""
    probe = None
    try:
        probe = tree.nodes.new(type="CompositorNodeMapValue")
    except RuntimeError as exc:
        raise SystemExit(
            f"this Blender cannot build the depth/normal/alpha compositor graph ({exc}). "
            f"Blender 5.1 removed the node types this script uses. Install the pinned 4.0.2 with "
            f"`python scripts/install_blender_labelling.py` and point OMNIDIMM_BLENDER_RENDER_BIN at "
            f"it, or pass --rgb_only to render colour only."
        ) from exc
    finally:
        if probe is not None:
            tree.nodes.remove(probe)


def _build_aov_graph(tree, links):
    """The RLayers -> MapValue -> OutputFile graph for depth, normals and alpha."""
    rl = tree.nodes.new("CompositorNodeRLayers")

    mapper = tree.nodes.new(type="CompositorNodeMapValue")
    mapper.size = [1]  # Scaling, by default depth should be im meters so we're fine
    links.new(rl.outputs["Depth"], mapper.inputs[0])

    depth_output = tree.nodes.new(type="CompositorNodeOutputFile")
    # The depth image should be loaded with openCV to get real values e.g.
    # Where there is no value, the max codec value is by default used (e.g. ~65k or so).
    # So, these masks should be filtered by the alpha map and max value cropping
    depth_output.format.file_format = "OPEN_EXR"  # 32 bit by default
    links.new(mapper.outputs[0], depth_output.inputs[0])

    # Save normals
    normal_output = tree.nodes.new(type="CompositorNodeOutputFile")
    normal_output.format.file_format = "OPEN_EXR"
    links.new(rl.outputs["Normal"], normal_output.inputs[0])

    # Save alpha
    alpha_output = tree.nodes.new(type="CompositorNodeOutputFile")
    alpha_output.format.file_format = "OPEN_EXR"
    links.new(rl.outputs["Alpha"], alpha_output.inputs[0])
    return rl, mapper, depth_output, normal_output, alpha_output


def main(args):
    context = bpy.context
    scene = context.scene
    render = scene.render

    scene.use_nodes = True
    tree = _compositor_tree(scene)
    links = tree.links

    # Set up the rendering environment
    # Default values are taken from objaverse blender rendering script

    # The original script was written for Blender 4.0/4.1 (BLENDER_EEVEE +
    # legacy compositor). Blender 4.2+ renamed it to BLENDER_EEVEE_NEXT and
    # rewrote the GPU compositor — the Depth/Normal/Alpha passes come out
    # malformed via Output File nodes there, so CYCLES is the safe path on
    # 4.2+. Prefer EEVEE → EEVEE_NEXT → CYCLES so 4.0/4.1 takes the fast
    # known-good path.
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"):
        try:
            render.engine = engine
            break
        except TypeError:
            continue
    if render.engine == "CYCLES":
        scene.cycles.samples = int(os.environ.get("OMNIDIMM_CYCLES_SAMPLES", "4"))
        scene.cycles.use_denoising = False
        scene.cycles.device = os.environ.get("OMNIDIMM_CYCLES_DEVICE", "CPU")
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.resolution_x = args.resolution_x
    render.resolution_y = args.resolution_y
    render.resolution_percentage = 100
    render.use_persistent_data = True
    render.use_compositing = True

    scene.eevee.taa_render_samples = 1
    scene.render.film_transparent = True

    scene.view_layers[0].use_pass_z = True
    scene.view_layers[0].use_pass_normal = True

    cam = scene.objects["Camera"]
    cam_constraint = setup_camera(cam)
    delete_lighting(first=True)
    reset_lighting()

    reset_scene()
    # load the object
    obj = load_object(
        args.input,
        forward_axis=args.forward_axis,
        up_axis=args.up_axis,
    )
    try:
        scale, offset = normalize_one_object_scene(context, scene, obj)
    except Exception as e:
        if type(e) == RuntimeError:
            # Sometimes the active object is something else e.g. a linked camera
            # In this case, check the whole scene for meshes
            meshes = get_mesh_objects(scene)
            if len(meshes) == 0:
                raise RuntimeError("No meshes in scene")
            elif len(meshes) == 1:
                scale, offset = normalize_one_object_scene(context, scene, meshes[0])
            else:
                # We expect ZeroDivisionError to sometimes happen, raise for external handling
                raise e
    else:
        scale, offset = None, None

    delete_lighting()
    reset_lighting()
    if args.fov_deg > 0 and args.frame_object:
        # Keep the object exactly framed while changing the perspective: the camera must sit
        # at the distance where the unit bounding sphere subtends the requested FOV.
        args.camera_dist = 1.0 / math.sin(math.radians(args.fov_deg) / 2)
    reset_camera(cam, args.camera_dist)
    if args.fov_deg > 0:
        # reset_camera ties the FOV to camera_dist; override the sensor to the requested FOV.
        sensor = 2.0 * cam.data.lens * math.tan(math.radians(args.fov_deg) / 2)
        cam.data.sensor_width = sensor
        cam.data.sensor_height = sensor
    if args.cam_shift_x or args.cam_shift_y:
        # Principal-point offset. The TRACK_TO constraint still aims the camera at the object,
        # so the object stays fully visible but is imaged off-axis — the oblique projection a
        # centred render never contains.
        cam.data.shift_x = args.cam_shift_x
        cam.data.shift_y = args.cam_shift_y

    depth_output = normal_output = alpha_output = None
    if args.rgb_only:
        # RGB only: the depth/normal/alpha passes are the ONLY reason this script touches the
        # compositor, and Blender 5.1 removed the node types it uses (see `_compositor_tree`).
        # Compositing OFF too: with it on and no graph, Blender renders through an empty
        # compositor and `write_still` produces no file at all (exit 0, empty output dir).
        render.use_compositing = False
        scene.use_nodes = False
        print("--rgb_only: skipping the depth/normal/alpha passes (no compositor graph)")
    else:
        _require_compositor_nodes(tree)
        rl, mapper, depth_output, normal_output, alpha_output = _build_aov_graph(tree, links)



    # create an empty object to track
    empty = bpy.data.objects.new("Empty", None)
    scene.collection.objects.link(empty)
    cam_constraint.target = empty

    # Calculate camera_angle_x, check https://github.com/yenchenlin/nerf-pytorch/issues/41
    lens = cam.data.lens
    sensor_width = cam.data.sensor_width
    sensor_height = cam.data.sensor_height
    camera_angle_x = 2 * math.atan((sensor_width / 2) / lens)

    cam_K = get_calibration_matrix_K_from_blender(cam.data)

    _keys = ["train", "val", "all"]
    cam_locs = {
        k: {
            "cam_sample_mode": args.cam_sample_mode,
            "camera_angle_x": camera_angle_x,
            "sensor_width_mm": sensor_width,
            "sensor_height_mm": sensor_height,
            "lens_mm": lens,
            "resolution_x": args.resolution_x,
            "resolution_y": args.resolution_y,
            "camera_distance": args.camera_dist,
            "camera_matrix": [list(row) for row in cam_K],
            "shift_x": cam.data.shift_x,
            "shift_y": cam.data.shift_y,
            "fov_deg_requested": args.fov_deg,
            "frames": [],
        }
        for k in _keys
    }

    if offset is not None:
        for k in _keys:
            cam_locs[k]["offset"] = offset.to_tuple()

    if scale is not None:
        for k in _keys:
            cam_locs[k]["scale"] = scale

    if args.cam_sample_mode == "random":
        cam_sampler = random_cam_sampler(args)
    elif args.cam_sample_mode == "uniform":
        cam_sampler = uniform_cam_sampler(args)
    elif args.cam_sample_mode == "important+random":
        cam_sampler = important_and_random_cam_sampler(args)
    else:
        raise ValueError(f"Unknown camera mode: {args.cam_mode}")

    # `light_cache_bake` was removed in Blender 4.2's EEVEE_NEXT (irradiance
    # volumes replace the legacy light cache); skip on newer builds.
    try:
        bpy.ops.scene.light_cache_bake()
    except (AttributeError, RuntimeError):
        pass

    for step, (point, rot) in enumerate(cam_sampler):
        cam.location = point
        cam.rotation_euler = rot

        ## compute extrinsics matrix
        mat_loc = Matrix.Translation(cam.location)
        mat_rot = Euler(cam.rotation_euler).to_matrix().to_4x4()
        mat_combined = mat_loc @ mat_rot
        cam.matrix_world = mat_combined

        # Need to rotate about z to align with nerfstudio frames
        alignment_rotation = Matrix.Rotation(math.pi / 2, 4, "Z")
        extrinsics = mat_combined @ alignment_rotation

        view_name = f"{step:04d}"
        opencv_extrinsics, _, _ = get_3x4_RT_matrix_from_blender(cam)

        # nerfstudio blender dataset requires validation set, so every 5th image (20%) is in the validation set
        split = "val" if step % 5 == 0 else "train"

        cam_locs[split]["frames"].append({
            "file_path": os.path.join(split, view_name),
            "transform_matrix": [list(row) for row in extrinsics],
            "blender_extrinsics": [list(row) for row in mat_combined],
            "opencv_extrinsics": [list(row) for row in opencv_extrinsics],
            "phi_theta": [rot[1], rot[2]],
        })

        cam_locs["all"]["frames"].append({
            "file_path": os.path.join(split, view_name),
            "transform_matrix": [list(row) for row in extrinsics],
            "blender_extrinsics": [list(row) for row in mat_combined],
            "opencv_extrinsics": [list(row) for row in opencv_extrinsics],
            "phi_theta": [rot[1], rot[2]],
        })

        # render the image
        scene.frame_current = step
        render_path = os.path.join(args.output, "rgb", split, f"{view_name}.png")
        scene.render.filepath = render_path

        for _node, _name in ((depth_output, "depth"), (normal_output, "normals"),
                             (alpha_output, "alpha")):
            if _node is None:      # --rgb_only
                continue
            _node.base_path = os.path.join(args.output, _name, split)
            _node.file_slots[0].path = "####"

        bpy.ops.render.render(write_still=True)

        step += 1

    for k in cam_locs:
        with open(os.path.join(args.output, f"transforms_{k}.json"), "w") as f:
            json.dump(cam_locs[k], f, indent=4)

    try:
        bpy.ops.scene.light_cache_free()
    except (AttributeError, RuntimeError):
        pass


def reset_scene() -> None:
    """Resets the scene to a clean state."""
    # delete everything that isn't part of a camera or a light
    for obj in bpy.data.objects:
        if obj.type not in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)
    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)
    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)
    # delete all the nodes
    _tree = _compositor_tree(bpy.context.scene)
    for n in list(_tree.nodes):
        _tree.nodes.remove(n)


def delete_lighting(first=False) -> None:
    """Adds a uniformish light to the scene."""
    # delete the default light
    for obj in bpy.data.objects:
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    for light in bpy.data.lights:
        bpy.data.lights.remove(light, do_unlink=True)


def reset_lighting() -> None:
    """Set the lighting to uniform around the object."""

    lights = [
        [(0, 0, 0), (0, 0, 3)],
        [(math.pi, 0, 0), (0, 0, -3)],
        [(math.pi / 2, 0, 0), (0, -3, 0)],
        [(-math.pi / 2, 0, 0), (0, 3, 0)],
        [(0, math.pi / 2, 0), (3, 0, 0)],
        [(0, -math.pi / 2, 0), (-3, 0, 0)],
    ]

    for i, (rot, loc) in enumerate(lights):
        bpy.ops.object.light_add(type="AREA")
        bpy.data.lights["Area"].name = f"light_{i}"
        bpy.data.objects["Area"].name = f"light_{i}"

        bpy.data.lights[f"light_{i}"].energy = 40
        bpy.data.lights[f"light_{i}"].size = 3
        bpy.data.lights[f"light_{i}"].size_y = 3

        bpy.data.objects[f"light_{i}"].location = loc
        bpy.data.objects[f"light_{i}"].rotation_euler = rot


def setup_camera(cam) -> bpy.types.Constraint:
    """Sets up the camera to track an object's center such that it is oriented correctly."""
    cam_constraint = cam.constraints.new(type="TRACK_TO")
    cam_constraint.track_axis = "TRACK_NEGATIVE_Z"
    cam_constraint.up_axis = "UP_Y"
    return cam_constraint


def reset_camera(cam, distance) -> None:
    """Resets the camera to a default state"""
    cam.data.lens = 50
    # Set so that image should just cover the normalized sphere of the object
    half_fov_angle = math.asin(1 / distance)
    sensor = cam.data.lens * math.tan(half_fov_angle) * 2
    cam.data.sensor_width = sensor
    cam.data.sensor_height = sensor
    # This is the default value, but set explicitly for clarity
    # Can use for max value cropping of depth maps
    cam.data.clip_end = 100


# From https://blender.stackexchange.com/a/38210
def get_calibration_matrix_K_from_blender(camd):
    f_in_mm = camd.lens
    scene = bpy.context.scene
    resolution_x_in_px = scene.render.resolution_x
    resolution_y_in_px = scene.render.resolution_y
    scale = scene.render.resolution_percentage / 100
    sensor_width_in_mm = camd.sensor_width
    sensor_height_in_mm = camd.sensor_height
    pixel_aspect_ratio = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y
    if camd.sensor_fit == "VERTICAL":
        # the sensor height is fixed (sensor fit is horizontal),
        # the sensor width is effectively changed with the pixel aspect ratio
        s_u = resolution_x_in_px * scale / sensor_width_in_mm / pixel_aspect_ratio
        s_v = resolution_y_in_px * scale / sensor_height_in_mm
    else:  # 'HORIZONTAL' and 'AUTO'
        # the sensor width is fixed (sensor fit is horizontal),
        # the sensor height is effectively changed with the pixel aspect ratio
        pixel_aspect_ratio = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y
        s_u = resolution_x_in_px * scale / sensor_width_in_mm
        s_v = resolution_y_in_px * scale * pixel_aspect_ratio / sensor_height_in_mm

    # Parameters of intrinsic calibration matrix K
    alpha_u = f_in_mm * s_u
    alpha_v = f_in_mm * s_v
    u_0 = resolution_x_in_px * scale / 2
    v_0 = resolution_y_in_px * scale / 2
    skew = 0  # only use rectangular pixels

    K = Matrix(((alpha_u, skew, u_0), (0, alpha_v, v_0), (0, 0, 1)))
    return K


# From https://blog.expertise.dev/2021-06-28-Transforming-coordinates-from-Blender-To-OpenCV/
# Converts blender extrinsics to OpenCV extrinsics
# OpenCV and open3d use the same coordinate system
# For our purposes, this gets our camera extrinsics into the opencv coord system
# The world transform can be dealt with elsewhere (as we're only saving cam extrinsics anyway)
def get_3x4_RT_matrix_from_blender(obj):
    isCamera = obj.type == "CAMERA"
    R_BlenderView_to_OpenCVView = np.diag([1 if isCamera else -1, -1, -1])

    location, rotation = obj.matrix_world.decompose()[:2]
    R_BlenderView = rotation.to_matrix().transposed()
    T_BlenderView = -1.0 * R_BlenderView @ location

    R_OpenCV = R_BlenderView_to_OpenCVView @ R_BlenderView
    T_OpenCV = R_BlenderView_to_OpenCVView @ T_BlenderView

    RT_OpenCV = Matrix(np.column_stack((R_OpenCV, T_OpenCV)))
    RT_OpenCV = RT_OpenCV.to_4x4()

    # Need to rotate about z by pi/2 to align with opencv properly
    alignment_rotation = Matrix.Rotation(math.pi / 2, 4, "Z")
    RT_OpenCV = alignment_rotation @ RT_OpenCV

    return RT_OpenCV, R_OpenCV, T_OpenCV


def load_object(
    object_path: str,
    forward_axis: str = "X",
    up_axis: str = "Z",
) -> None:
    """Loads a glb model into the scene."""
    if object_path.endswith(".glb"):
        bpy.ops.import_scene.gltf(filepath=object_path, merge_vertices=True)
        return bpy.context.active_object
    elif object_path.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=object_path)
        return bpy.context.active_object
    elif object_path.endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=object_path, forward_axis=forward_axis, up_axis=up_axis)
        return bpy.context.active_object
    else:
        raise ValueError(f"Unsupported file type: {object_path}")


def scene_bbox(scene, single_obj=None, ignore_matrix=False):
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    objects = (
        [single_obj] + single_obj.children_recursive
        if single_obj is not None
        else scene.objects.values()
    )
    for obj in get_meshes(objects):
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            if not ignore_matrix:
                coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def get_meshes(objects):
    meshes = []
    for obj in objects:
        if isinstance(obj.data, (bpy.types.Mesh)):
            meshes.append(obj)
    return meshes


def normalize_one_object_scene(context, scene, obj):
    """Scale a scene such that its bounding box fits a unit sphere centered at the origin."""
    bbox_min, bbox_max = scene_bbox(scene, single_obj=obj)
    # Equivalent to 1 / (np.linalg.norm(bbox_max - bbox_min, ord=2) / 2.0)
    scale = 2.0 / (bbox_max - bbox_min).length
    obj.scale = obj.scale * scale
    # Apply scale to matrix_world.
    context.view_layer.update()
    bbox_min, bbox_max = scene_bbox(scene, single_obj=obj)
    offset = -(bbox_min + bbox_max) / 2
    obj.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")

    return scale, offset


def normalize_multi_object_scene(context, scene, objects):
    """Scale a scene such that its bounding box fits a unit sphere centered at the origin."""
    bbox_min, bbox_max = scene_bbox(scene)
    # Equivalent to 1 / (np.linalg.norm(bbox_max - bbox_min, ord=2) / 2.0)
    scale = 2.0 / (bbox_max - bbox_min).length
    for obj in objects:
        obj.scale = obj.scale * scale
        # Apply scale to matrix_world.
    context.view_layer.update()
    bbox_min, bbox_max = scene_bbox(scene)
    offset = -(bbox_min + bbox_max) / 2
    for obj in objects:
        obj.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")

    return scale, offset


def get_most_senior_parent(obj):
    parent = obj
    while parent.parent is not None:
        parent = parent.parent
    return parent


def get_scene_parents(scene):
    return set(get_most_senior_parent(obj) for obj in scene.objects)


def get_mesh_objects(scene):
    return [obj for obj in get_scene_parents(scene) if get_meshes([obj] + obj.children_recursive)]


if __name__ == "__main__":
    import sys

    parser = get_parser()
    # Blender 5.x leaves the full argv intact for the script (including
    # `--background`, `--python <path>`, etc.) — strip everything before `--`
    # so argparse only sees the user-passed flags.
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    else:
        argv = sys.argv[1:]
    args = parser.parse_args(argv)

    main(args)
