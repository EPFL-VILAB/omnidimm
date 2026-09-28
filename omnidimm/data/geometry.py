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
"""Utility functions to help with geometry processing"""

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation as R


def get_mesh_norm_params(model: o3d.geometry.TriangleMesh) -> tuple[np.ndarray, float]:
    """Get the offset and scale of a mesh according to the bounding box of the mesh"""
    # Get offset
    min_bound: np.ndarray = model.get_min_bound()
    max_bound: np.ndarray = model.get_max_bound()
    offset = (min_bound + max_bound) / (-2.0)

    # Get scale
    dist = np.linalg.norm(max_bound - min_bound, ord=2)
    if dist == 0:
        raise ValueError("Bounding box has zero volume")
    scale = float(1 / (dist / 2.0))

    return offset, scale


def normalize_mesh(model: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Fit the model to a unit sphere centered at the origin.
    This is done to allow for rendering of the mesh from views sitting along a sphere.

    This is done with respect to the object's bounding box.
    The model is first centered with respect to the bounding box.
    Then, the model is scaled such that it's bounding box fits within a unit sphere.
    """
    # Normalize by centering and scaling
    offset, scale = get_mesh_norm_params(model)
    model.vertices = o3d.utility.Vector3dVector((np.asarray(model.vertices)) * scale)

    offset, scale = get_mesh_norm_params(model)
    model.vertices = o3d.utility.Vector3dVector((np.asarray(model.vertices)) + offset)

    # Both bounds should be a distance of 1 from the origin
    assert np.allclose(
        [np.linalg.norm(model.get_max_bound()), np.linalg.norm(model.get_min_bound())],
        [1, 1],
    )

    return model


def normalize_trimesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:

    # Normalize the mesh to fit in unit sphere
    # Get bounding box
    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) / 2.0

    # Center the mesh
    mesh.vertices -= center

    # Scale to unit sphere
    extent = np.linalg.norm(bounds[1] - bounds[0]) / 2.0
    if extent > 0:
        mesh.vertices /= extent
    else:
        raise ValueError("Mesh has zero extent, cannot normalize")

    # Check if the mesh is normalized
    assert np.allclose(
        [np.linalg.norm(mesh.bounds[1]), np.linalg.norm(mesh.bounds[0])],
        [1, 1],
    )

    return mesh


def get_model_bbox(
    model: o3d.visualization.rendering.TriangleMeshModel,  # type: ignore
) -> tuple[np.ndarray, np.ndarray]:
    """Get the bounding box of a model"""
    bbox_min = (np.inf,) * 3
    bbox_max = (-np.inf,) * 3
    found = False
    objects = model.meshes
    for obj in objects:
        found = True
        for coord in [obj.mesh.get_min_bound(), obj.mesh.get_max_bound()]:
            coord = tuple(coord)
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return np.array(bbox_min), np.array(bbox_max)


def normalize_model(
    model: o3d.visualization.rendering.TriangleMeshModel,  # type: ignore
) -> o3d.visualization.rendering.TriangleMeshModel:  # type: ignore
    bbox_min, bbox_max = get_model_bbox(model)
    scale = 1 / (np.linalg.norm(bbox_max - bbox_min, ord=2) / 2.0)
    for obj in model.meshes:
        obj.mesh.scale(scale, center=(0, 0, 0))

    bbox_min, bbox_max = get_model_bbox(model)
    offset = (bbox_min + bbox_max) / (-2.0)
    for obj in model.meshes:
        obj.mesh.translate(offset)

    bbox_min, bbox_max = get_model_bbox(model)
    assert np.allclose(
        [np.linalg.norm(bbox_max), np.linalg.norm(bbox_min)],
        [1, 1],
    )

    return model


def prepare_open3d_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Rotate and normalize a mesh to be used in open3d rendering pipeline.

    This ensures that blender and open3d rendering is aligned.
    """
    if mesh.has_triangle_uvs():
        triangles = np.asarray(mesh.triangles)
        degenerate_mask = (
            (triangles[:, 0] == triangles[:, 1])
            | (triangles[:, 1] == triangles[:, 2])
            | (triangles[:, 2] == triangles[:, 0])
        )
        if np.any(degenerate_mask):
            mesh.remove_triangles_by_mask(degenerate_mask)
    else:
        mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    # This rotation makes the open3d camera aligned with the blender camera.
    # What this means is that if you pass the same camera location to the blender
    # rendering pipeline or open3d, the same view will be displayed.
    # See https://github.com/isl-org/Open3D/issues/6508 for details

    # This can also be checked by comparing the bounding box axis orders from
    # both blender and open3d (they should match)

    rot_x = np.array([
        [1, 0, 0],
        [0, np.cos(np.pi / 2), -np.sin(np.pi / 2)],
        [0, np.sin(np.pi / 2), np.cos(np.pi / 2)],
    ])
    mesh.rotate(rot_x)

    # Normalize w.r.t the bounding box
    mesh = normalize_mesh(mesh)

    return mesh


def prepare_trimesh_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotate and normalize a trimesh mesh to be used in trimesh rendering pipeline."""

    rot_x = np.array([
        [1, 0, 0],
        [0, np.cos(np.pi / 2), -np.sin(np.pi / 2)],
        [0, np.sin(np.pi / 2), np.cos(np.pi / 2)],
    ])

    # Create 4x4 transformation matrix
    transform = np.eye(4)
    transform[:3, :3] = rot_x

    mesh.apply_transform(transform)

    mesh = normalize_trimesh(mesh)

    return mesh


def load_trimesh(path: str) -> trimesh.Trimesh:
    """Load a mesh from a file using trimesh."""
    loaded_geom = trimesh.load(path, force="mesh")
    if not isinstance(loaded_geom, trimesh.Trimesh):
        raise TypeError(
            f"Failed to load mesh from '{path}'. Expected a Trimesh object, but got "
            f"{type(loaded_geom)}. "
            "Ensure the file is a valid mesh file in a supported format (e.g., .glb) and try again."
        )
    return loaded_geom


def trimesh_to_open3d(tri_mesh: trimesh.Trimesh) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(tri_mesh.vertices),
        triangles=o3d.utility.Vector3iVector(tri_mesh.faces),
    )

    try:
        if hasattr(tri_mesh, "visual") and isinstance(
            tri_mesh.visual, trimesh.visual.color.ColorVisuals  # type: ignore
        ):
            mesh.vertex_colors = o3d.utility.Vector3dVector(
                tri_mesh.visual.vertex_colors[:, :3].astype(float) / 255  # type: ignore
            )
        elif hasattr(tri_mesh, "visual") and isinstance(
            tri_mesh.visual, trimesh.visual.texture.TextureVisuals  # type: ignore
        ):
            if isinstance(
                tri_mesh.visual.material, trimesh.visual.material.MultiMaterial  # type: ignore
            ):
                raise TypeError("MultiMaterial not supported")
            elif isinstance(
                tri_mesh.visual.material, trimesh.visual.material.SimpleMaterial  # type: ignore
            ):
                material = tri_mesh.visual.material  # type: ignore
            elif isinstance(
                tri_mesh.visual.material, trimesh.visual.material.PBRMaterial  # type: ignore
            ):
                material = tri_mesh.visual.material.to_simple()  # type: ignore
            else:
                raise TypeError(
                    f"Unknown material type {type(tri_mesh.visual.material)}"  # type: ignore
                )

            tri_vertices = tri_mesh.faces.flatten()
            # Each vertex should be mapped to it's uv coord
            if hasattr(tri_mesh.visual, "uv") and tri_mesh.visual.uv is not None:  # type: ignore
                tri_uvs = tri_mesh.visual.uv[tri_vertices]  # type: ignore
                mesh.triangle_uvs = o3d.utility.Vector2dVector(tri_uvs)
                # For some reason you need to flip the texture map
                # This is probably also equivalent to flipping one of the uv coordinates
                if hasattr(material, "image") and material.image is not None:
                    tex_map = np.ascontiguousarray(np.flip(np.array(material.image), 0))
                    texture = o3d.geometry.Image(tex_map)
                    # Open3d wants a list of textures, so just pass a list with one texture
                    mesh.textures = [texture]
                    mesh.triangle_material_ids = o3d.utility.IntVector(
                        np.zeros(len(tri_mesh.faces), dtype=np.int32)
                    )
        else:
            print("No color or texture found")
    except Exception as e:
        print(f"Error loading texture: {e}")

    return mesh


def load_open3d_mesh(path: str) -> o3d.geometry.TriangleMesh:
    """Load a mesh from a file using Open3D."""
    mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
    return mesh


def open3d_to_trimesh(mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    """Convert an Open3D TriangleMesh to a Trimesh object."""
    # TODO: Do we need to account for textures / uvs / normals here?
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)

    # Handle vertex colors if they exist
    vertex_colors = None
    if mesh.has_vertex_colors():
        vertex_colors = np.asarray(mesh.vertex_colors)[:, :3]
        # open3d has colors in [0, 1] range, convert to [0, 255]
        vertex_colors = (vertex_colors * 255).astype(np.uint8)

    mesh_trimesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors)

    return mesh_trimesh


def load_mesh(path: str) -> o3d.geometry.TriangleMesh:

    # Assume meshes shouldn't be empty
    mesh = o3d.geometry.TriangleMesh()

    mesh = load_open3d_mesh(path)

    if mesh.is_empty():
        # We should have a .glb file
        loaded_geom = load_trimesh(path)
        mesh = trimesh_to_open3d(loaded_geom)
    elif mesh.get_surface_area() == 0:
        mesh = o3d.io.read_triangle_mesh(path)

    if mesh.has_triangle_uvs():
        triangles = np.asarray(mesh.triangles)
        degenerate_mask = (
            (triangles[:, 0] == triangles[:, 1])
            | (triangles[:, 1] == triangles[:, 2])
            | (triangles[:, 2] == triangles[:, 0])
        )
        if np.any(degenerate_mask):
            mesh.remove_triangles_by_mask(degenerate_mask)
    else:
        mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    if mesh.is_empty():
        raise ValueError(f"Mesh at path {path} is empty after loading")

    return mesh


def xyz_to_spherical(xyz: np.ndarray) -> np.ndarray:
    """Converts xyz coordinates to spherical coordinates.

    Args:
        xyz: array of xyz coordinates of shape (3, N)

    Returns:
        Spherical coordinates in standard ISO format (r, theta, phi). Shape of (3, N)
    """

    r = np.linalg.norm(xyz, axis=0, ord=2)
    theta = np.arccos(xyz[2] / r)  # arccos(z / r)
    phi = np.arctan2(xyz[1], xyz[0])  # arctan(y / x)

    return np.array([r, theta, phi])


def get_extrinsic(xyz: np.ndarray, roll: float = 0) -> np.ndarray:
    """Computes an extrinsic rotation matrix that corresponds to a point in space.
    This is the translation that maps world coordinates to camera coordinates.
    Here we also assume that the camera is looking at the world frame origin.

    NOTES ABOUT BLENDER ALIGNMENT:

    In the blender rendering script `blender_render_one_object_cap3d.py` we convert the blender
    intrinsics to opencv frame and save these extrinsics as 'opencv_extrinsics'. If you load
    a mesh with open3d, prepare the mesh properly with `prepare_open3d_mesh`, make a visualizer
    and set the camera extrinsics to be `opencv_extrinsics`, the open3d camera will be aligned
    with the blender render camera (location-wise). The cameras should be perfectly aligned
    if you also match the intrinsics.

    Some sample code to test this (assuming everything from this file has been imported):
    ```python
    x = o3d.io.read_triangle_mesh("2a9f1c18d62b4e2ea6d1c21314ffaee4.glb")
    # This preparation is needed to align the world frames between open3d and blender I think
    x = prepare_open3d_mesh(x)

    vis = o3d.visualization.Visualizer()  # type: ignore
    vis.create_window(width=1024, height=1024, visible=False)
    vis.add_geometry(x)
    vis.get_render_option().mesh_show_back_face = True
    ctr = vis.get_view_control()
    param = ctr.convert_to_pinhole_camera_parameters()

    trans_matrix = np.array(<corresponding 'opencv_extrinsics' saved with renders>)

    # Render the mesh with the blender saved extrinsics
    param.extrinsic = trans_matrix
    ctr.convert_from_pinhole_camera_parameters(param, True)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image("blender_saved_extrinsics_render.png")

    # For the get_extrinsic function, the xyz should be taken from 'transform_matrix'
    # OR 'blender_extrinsics'
    get_extrinsics_matrix = get_extrinsic(np.array(<corresponding extrinsics saved with renders>)
    [:3, 3])

    # Render the mesh with the extrinsics
    param.extrinsic = get_extrinsics_matrix
    ctr.convert_from_pinhole_camera_parameters(param, True)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image("get_extrinsics_matrix_render.png")

    # The two renders should be identical
    # They should also be close to the render from the blender script
    # TODO: implement setting intrinsics so they are also exactly the same
    from scipy.spatial.transform import Rotation as R
    r1 = R.from_matrix(get_extrinsics_matrix[:3, :3])
    r2 = R.from_matrix(trans_matrix[:3, :3])

    # Check if the rotations are the same by inverting one with the other
    r_delta = r1.inv() * r2
    assert np.allclose(r_delta.as_matrix(), np.eye(3), atol=1e-4)
    ```

    `transform_matrix` and `blender_extrinsics` are the same up to a rotation of 90 degrees
    around the x-axis. So this makes sense as they give the same camera view. The below code
    visualizes this difference (note that the cameras seem nonsensical as they're in blender coords)

    ```python
    intrinsic = o3d.camera.PinholeCameraIntrinsic(640, 200, 525, 525, 320, 240)

    extrinsic_transform = np.array(<corresponding 'transform_matrix' saved with renders>)
    extrinsic_blender = np.array(<corresponding 'blender_extrinsics' saved with renders>)

    frustum_t = create_camera_frustum(intrinsic, extrinsic_transform, color=[1, 0, 0])
    frustum_b = create_camera_frustum(intrinsic, extrinsic_blender, color=[0, 1, 0])

    # For this X = red, Y = green, Z = blue
    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])

    o3d.visualization.draw_geometries([frustum_t, frustum_b, world_frame])
    ```

    Next thing to check is if the pose direction vectors they give is different at all.

    Args:
        xyz: point in space of shape (3,).
        roll: roll angle in radians.

    Returns:
        Extrinsic transformation matrix of shape (4, 4).
    """
    r, th, phi = xyz_to_spherical(xyz)  # radius, theta, phi

    # This defines the location of the world origin in the camera frame
    translation = np.array([0, 0, r])

    # The rotation matrix defines rotation from the world frame to the camera frame
    # This can be imagined as undoing the transformation of the camera to the world frame

    # The first rotation will be around z to "undo" rotation due to phi
    # The camera is perpendicular to the origin, so we rotate by -(90 + phi) degrees
    rot_z1 = np.array([
        [np.cos(-(np.pi / 2 + phi)), -np.sin(-(np.pi / 2 + phi)), 0],
        [np.sin(-(np.pi / 2 + phi)), np.cos(-(np.pi / 2 + phi)), 0],
        [0, 0, 1],
    ])

    # Next we make the z axis "point up" by rotating around x
    rot_x2 = np.array([
        [1, 0, 0],
        [0, np.cos(np.pi - th), -np.sin(np.pi - th)],
        [0, np.sin(np.pi - th), np.cos(np.pi - th)],
    ])

    # Finally, we can "undo" any rolling that has been done by rotating around z
    rot_z3 = np.array([
        [np.cos(-roll), -np.sin(-roll), 0],
        [np.sin(-roll), np.cos(-roll), 0],
        [0, 0, 1],
    ])

    # The final rotation is just the combination of the rotations
    rotation = rot_z3 @ rot_x2 @ rot_z1

    # Extrinsic matrix is a transformation matrix
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation
    extrinsic[:3, 3] = translation
    return extrinsic


def get_normed_view_at_vertical_angle(x, y, vertical_angle_deg: float) -> np.ndarray:
    """Get a view vector at a given vertical angle from the plane.

    - Angle is assumed to be in degrees.
    - The view vector is normalized to a distance of 1 from the origin."""
    vertical_angle_rad = np.deg2rad(vertical_angle_deg)

    alpha = np.sqrt(x**2 + y**2)
    z = alpha * np.tan(vertical_angle_rad)

    view = np.array([x, y, z])
    normed_view = view / np.linalg.norm(view)

    return normed_view


def extrinsics_opencv_to_blender(RT_OpenCV: np.ndarray) -> np.ndarray:
    """Convert OpenCV extrinsics to Blender extrinsics.

    - This is an inversion of the transforms used in the blender rendering script to get
      the 'transform_matrix'.
    - The input here can be the matrix obtained from the `get_extrinsic` function, or the
      'opencv_extrinsics' (these are the same)."""

    R_BlenderView_to_OpenCVView = np.diag([1, -1, -1])

    alignment_rotation = np.eye(4)
    alignment_rotation[:3, :3] = R.from_euler("Z", np.pi / 2).as_matrix()

    RT_OpenCV_unaligned = np.linalg.inv(alignment_rotation) @ RT_OpenCV
    R_OpenCV = RT_OpenCV_unaligned[:3, :3]
    T_OpenCV = RT_OpenCV_unaligned[:3, 3]

    R_BlenderView = np.linalg.inv(R_BlenderView_to_OpenCVView) @ R_OpenCV
    T_BlenderView = np.linalg.inv(R_BlenderView_to_OpenCVView) @ T_OpenCV

    location = np.linalg.inv(R_BlenderView) @ (-1 * T_BlenderView)

    # mat_combined is the 'blender_extrinsics' output
    mat_combined = np.eye(4)
    mat_combined[:3, :3] = R_BlenderView.T
    mat_combined[:3, 3] = location

    # Realignment rotation, gives 'transform_matrix'
    output = mat_combined @ alignment_rotation

    return output


def create_camera_frustum(intrinsic, extrinsic, scale=0.1, color=[1, 0, 0]):
    """
    Creates a camera frustum as a LineSet to visualize in Open3D.
    intrinsic: o3d.camera.PinholeCameraIntrinsic
    extrinsic: 4x4 numpy array (camera pose)
    scale: size of the frustum
    """
    w = intrinsic.width
    h = intrinsic.height
    fx = intrinsic.get_focal_length()[0]
    fy = intrinsic.get_focal_length()[1]
    cx, cy = intrinsic.get_principal_point()

    # Define corners in normalized image space
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
    # Convert to rays (scale to world space)
    rays = np.linalg.inv(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])) @ corners.T
    rays = rays.T
    rays = scale * rays / np.linalg.norm(rays, axis=1, keepdims=True)

    # Camera origin
    origin = np.zeros((1, 3))

    # Combine vertices (origin + rays)
    vertices = np.vstack((origin, rays))

    # Define frustum edges (connect rays to origin and between themselves)
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]

    # Apply camera pose (extrinsic)
    vertices_h = np.hstack([vertices, np.ones((vertices.shape[0], 1))])
    vertices_w = (extrinsic @ vertices_h.T).T[:, :3]

    # Create LineSet
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices_w)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in lines])

    return line_set
