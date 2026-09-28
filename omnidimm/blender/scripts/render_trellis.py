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
Usage:
    python render_trellis.py <input_dir> <output_dir>
        [--cameras-json <path>] [--extra-views 0,1,2,3,4]

Stand-alone renderer for Trellis Gaussian-splat `.ply` files. Unlike the other
post_processing scripts, this one does NOT use Blender — it loads the
gaussians via `slmm.tokenization.trellis.trellis.representations.Gaussian` and
renders them with the project's bundled `GaussianRenderer` (which calls into
diff_gaussian_rasterization). Requires CUDA, so run on the pod.

View
----
The render uses the "partfield-canonical" view that the other 3D-modality
blends are aligned to:

    yaw    = 3π/4     ≈ 135°
    pitch  = arcsin(1/3) ≈ 19.47°
    r      = 2.34
    fov_x  = 28.07°
    resolution = 1024

These are the spherical coordinates of the partfield Blender camera around
the origin, expressed in the trellis renderer's convention
(`yaw_pitch_r_fov_to_extrinsics_intrinsics`, `up = (0, 0, 1)`).

Aligned per-view renders
------------------------
When `--cameras-json` and `--extra-views` are passed, each view's
(Δyaw, Δpitch) is computed from the dataset's c2w matrices in spherical
coords (same convention as the Blender renderers via
`_threejs_export.compute_view_deltas`) and added to the canonical
(yaw, pitch). One PNG per selected view is saved as
`<base>_aligned_view_NN.png` next to the canonical render.

Transparent background
----------------------
GaussianRenderer doesn't expose alpha directly, so we render twice — once
over black and once over white — and recover α via the alpha-compositing
identity:

    color_b = α·fg                  (over black bg)
    color_w = α·fg + (1 - α)·1      (over white bg)
    →   α = 1 - mean(color_w - color_b)         (per pixel)
        fg = color_b / α                        (per pixel where α > 0)

PNG is saved RGBA so the background is transparent like the Blender renders.

Input format
------------
Reads `*.ply` files from `<input_dir>/recon/`. Each file should be a 3DGS
PLY in the Inria/Kerbl layout, i.e. exactly what
`slmm.tokenization.trellis.trellis.representations.Gaussian.save_ply` writes.

Producing those files from the detokenizer
------------------------------------------
After running the FM forward pass with `target_domains=["trellis"]`:

    gaussians = trellis_tok.tokens_to_gaussians(
        out_dict_manual["trellis"]["tensor"],
        out_dict_manual["trellis"]["centers"],
    )
    for i, gs in enumerate(gaussians):
        gs.save_ply(out_dir / f"trellis_{uid}_{i}.ply")
"""

import os
import sys
from pathlib import Path

import math

import numpy as np
import torch
from PIL import Image

from omnidimm.tokenizers.trellis.trellis.representations import Gaussian
from omnidimm.tokenizers.trellis.trellis.utils import render_utils

# Add post_processing/3D to path so we can import the shared cameras helper
# without making _threejs_export a sibling-import problem.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _threejs_export import (  # noqa: E402
    compute_view_yaw_pitch,
    get_modality_calibration,
    load_cameras_json,
)


# Spherical (yaw, pitch, r, fov) for the partfield camera view, computed from
# its Blender world-space camera at (1.56, -1.56, 0.78). Blender's fov is 28°
# but Gaussians visually extend beyond their bounding-box centres (the
# softness tails of each splat), so rendering at exactly 28° here makes the
# object look slightly larger than the other modalities. Default is bumped
# to 33° as a first-order correction; pass --fov-deg on the CLI to retune.
PARTFIELD_YAW = float(3 * np.pi / 4)            # 135°
PARTFIELD_PITCH = float(np.arcsin(1.0 / 3.0))   # ≈19.47°
PARTFIELD_R = 2.34
PARTFIELD_FOV_DEG = 33.0                        # bumped from 28.07 — see comment above
PARTFIELD_RESOLUTION = 1024
# Gaussian.save_ply's default transform — the Y-up frame the web viewer expects.
SAVE_PLY_YUP_TRANSFORM = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]

# Match the Gaussian aabb the SLAT decoder uses (decoder_gs.py:95).
DEFAULT_AABB = [-0.5, -0.5, -0.5, 1.0, 1.0, 1.0]


def _render_once(gs, yaw, pitch, r, fov_deg, resolution, bg_color, near=0.5, far=5.0):
    """One pass through the Gaussian renderer at fixed view + background."""
    extrinsics, intrinsics = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
        [float(yaw)], [float(pitch)], r, fov_deg,
    )
    rets = render_utils.render_frames(
        gs, extrinsics, intrinsics,
        options={
            "resolution": resolution,
            "bg_color": tuple(bg_color),
            "near": near,
            "far": far,
        },
        verbose=False,
    )
    return rets["color"][0]  # (H, W, 3) uint8


def render_with_alpha(gs, yaw, pitch, r, fov_deg, resolution):
    """Render twice (black + white bg) and recover alpha. Returns (H, W, 4) uint8."""
    rgb_black = _render_once(gs, yaw, pitch, r, fov_deg, resolution, (0, 0, 0)).astype(np.float32)
    rgb_white = _render_once(gs, yaw, pitch, r, fov_deg, resolution, (1, 1, 1)).astype(np.float32)

    # diff in [0, 255] (per channel) is (1 - α) * 255 — average across channels
    # to suppress single-channel noise.
    diff = (rgb_white - rgb_black).mean(axis=2)
    alpha = np.clip(1.0 - diff / 255.0, 0.0, 1.0)  # (H, W) in [0, 1]

    # Recover un-premultiplied foreground colour. Where α≈0, use 0 so the
    # output is well-defined.
    eps = 1e-3
    safe_alpha = np.maximum(alpha, eps)[..., None]
    rgb_fg = np.clip(rgb_black / safe_alpha, 0.0, 255.0)
    rgb_fg = np.where(alpha[..., None] > eps, rgb_fg, 0.0)

    rgba = np.concatenate([rgb_fg, (alpha * 255.0)[..., None]], axis=2)
    return rgba.astype(np.uint8)


def process_subdir(input_subdir: Path, output_subdir: Path, fov_deg: float, r: float,
                   threejs_root=None, modality=None,
                   cameras=None, view_indices=None, calibration_deg=None,
                   ply_transform=None, yaw_offset_deg=0.0,
                   pitch_deg: float | None = None):
    if not input_subdir.is_dir():
        print(f"  Warning: '{input_subdir}' does not exist. Skipping.")
        return
    plys = sorted(p for p in input_subdir.iterdir() if p.suffix.lower() == ".ply")
    if not plys:
        print(f"  No .ply files found in '{input_subdir}'.")
        return
    output_subdir.mkdir(parents=True, exist_ok=True)
    threejs_dir = None
    if threejs_root and modality:
        threejs_dir = Path(threejs_root) / modality
        threejs_dir.mkdir(parents=True, exist_ok=True)

    # Get per-view (yaw, pitch) from the dataset — same convention as the
    # Blender renderers (compute_view_yaw_pitch). We then apply the
    # per-modality calibration offset and use the result directly with
    # render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics. No constraint
    # muting needed — trellis uses a CUDA renderer, not a Blender camera.
    yaw_pitch = compute_view_yaw_pitch(cameras) if cameras is not None else []
    if cameras is not None and view_indices and not yaw_pitch:
        print("  ! aligned views requested but cameras.json yielded no poses.")
    cal_yaw_deg, cal_pitch_deg = get_modality_calibration(modality, calibration_deg)
    cal_yaw_rad = np.radians(cal_yaw_deg)
    cal_pitch_rad = np.radians(cal_pitch_deg)
    if yaw_pitch and view_indices:
        print(f"  [aligned] modality={modality!r} calibration "
              f"(yaw_deg, pitch_deg)=({cal_yaw_deg:+.2f}, {cal_pitch_deg:+.2f})")

    for ply_path in plys:
        print(f"    >>> Processing: {ply_path.name}")
        gs = Gaussian(aabb=DEFAULT_AABB)
        # `transform=None` (the default here) assumes the .ply was ALSO written with
        # `save_ply(transform=None)`, keeping the gaussians in the renderer's native frame.
        # A .ply written for a viewer instead carries save_ply's default Y-up conversion
        # [[1,0,0],[0,0,-1],[0,1,0]], and loading that with transform=None leaves the object
        # rotated 90° about X — it renders fine, just lying on its side, which is easy to
        # mistake for a bad generation. Pass --ply-transform yup for those; load_ply applies
        # the exact inverse.
        gs.load_ply(str(ply_path), transform=ply_transform)

        # Spinning the object about the vertical axis is the same as moving the camera the
        # other way, so a positive object rotation is a NEGATIVE yaw offset here. This keeps
        # the splat column agreeing with the Blender columns, which rotate the object itself.
        rgba = render_with_alpha(
            gs,
            yaw=PARTFIELD_YAW - math.radians(yaw_offset_deg),
            pitch=(PARTFIELD_PITCH if pitch_deg is None else math.radians(pitch_deg)),
            r=r,
            fov_deg=fov_deg,
            resolution=PARTFIELD_RESOLUTION,
        )
        out_path = output_subdir / (ply_path.stem + ".png")
        Image.fromarray(rgba, mode="RGBA").save(out_path)
        print(f"      Rendered: {out_path}")

        # Aligned per-view renders: convert dataset (yaw, pitch) into the
        # trellis renderer's convention, then add the per-modality
        # calibration offset.
        #
        # Convention mismatch (see render_utils.yaw_pitch_r_fov_to_extrinsics_
        # intrinsics):
        #   trellis:  x = sin(yaw)·cos(pitch),  y = cos(yaw)·cos(pitch)
        #   dataset:  x = cos(yaw)·cos(pitch),  y = sin(yaw)·cos(pitch)
        # → yaw_trellis = π/2 − yaw_dataset; pitch unchanged. The canonical
        # render already hardcodes PARTFIELD_YAW = 3π/4 in trellis convention,
        # so this only needs applying on the aligned-views path.
        if yaw_pitch and view_indices:
            n_frames = len(yaw_pitch)
            for v in view_indices:
                if v < 0 or v >= n_frames:
                    print(f"      ! aligned view {v} out of range "
                          f"(0..{n_frames-1}); skipping.")
                    continue
                ds_yaw, ds_pitch = yaw_pitch[v]
                yaw_trellis = (np.pi / 2.0) - ds_yaw
                rgba_v = render_with_alpha(
                    gs,
                    yaw=yaw_trellis + cal_yaw_rad,
                    pitch=ds_pitch + cal_pitch_rad,
                    r=r,
                    fov_deg=fov_deg,
                    resolution=PARTFIELD_RESOLUTION,
                )
                p = output_subdir / f"{ply_path.stem}_aligned_view_{v:02d}.png"
                Image.fromarray(rgba_v, mode="RGBA").save(p)
                print(f"      Rendered (aligned view {v}): {p}")

        # The threejs payload for trellis is the Gaussian PLY itself —
        # `mkkellogg/GaussianSplats3D` reads exactly the same Inria/Kerbl
        # 3DGS layout. Re-save with the default Y-up transform (instead of
        # the `transform=None` we used for the load round-trip) so the
        # viewer's default world frame matches partfield/sdf/etc.
        if threejs_dir is not None:
            gs_out = threejs_dir / ply_path.name
            gs.save_ply(str(gs_out))   # default transform: [[1,0,0],[0,0,-1],[0,1,0]]
            print(f"      Exported threejs 3DGS: {gs_out}")

        del gs
        torch.cuda.empty_cache()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--fov-deg", type=float, default=PARTFIELD_FOV_DEG,
                        help=f"Camera horizontal FOV in degrees (default {PARTFIELD_FOV_DEG}). "
                             "Bump up to make the rendered object smaller, down to make it bigger.")
    parser.add_argument("--r", type=float, default=PARTFIELD_R,
                        help=f"Camera distance from origin (default {PARTFIELD_R}).")
    parser.add_argument("--pitch-deg", type=float, default=None,
                        help="Elevation above the horizon for the canonical render, "
                             "overriding PARTFIELD_PITCH (~19.47deg). Set this when the "
                             "still has to match a web viewer's camera rather than the "
                             "partfield-canonical view; createSplatViewer uses 30.")
    parser.add_argument("--threejs-root", type=Path, default=None,
                        help="Optional directory under which to also write a Y-up "
                             "3DGS PLY for the GaussianSplats3D viewer "
                             "(<threejs_root>/<modality>/<input>.ply).")
    parser.add_argument("--yaw-offset-deg", type=float, default=0.0,
                        help="Rotate the object about the VERTICAL axis by this many degrees "
                             "in the canonical render (implemented as an equal and opposite "
                             "camera yaw). Use to face an object front-on.")
    parser.add_argument("--ply-transform", choices=["none", "yup"], default="none",
                        help="Frame the input .ply was saved in. 'none' = save_ply(transform="
                             "None) (this script's own output). 'yup' = save_ply's default "
                             "Y-up transform, i.e. anything written for the web viewer, such "
                             "as the OMNIDIMM_TRELLIS_PLY_ONLY exports.")
    parser.add_argument("--modality", type=str, default="trellis",
                        help="Sub-directory name under --threejs-root (default 'trellis').")
    parser.add_argument("--cameras-json", type=Path, default=None,
                        help="Path to a `cameras.json` (Nerfstudio convention) "
                             "from `detokenize_any_to_any.py --dump-cameras`. "
                             "When set with `--extra-views`, additional aligned "
                             "renders are written next to the canonical render.")
    parser.add_argument("--extra-views", type=str, default=None,
                        help="Comma-separated 0-based view indices to also "
                             "render aligned to the dataset's per-view poses "
                             "(e.g. '0,1,2,3,4'). Requires --cameras-json. "
                             "Without this flag only the canonical render is "
                             "produced.")
    parser.add_argument("--calibration", type=str, default=None,
                        help="Override the per-modality calibration offset "
                             "(yaw_deg,pitch_deg) added to dataset (yaw, "
                             "pitch). Useful for one-off calibration sweeps.")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"Error: Input directory '{args.input_dir}' does not exist.")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  fov_deg = {args.fov_deg}°  r = {args.r}"
          + (f"  pitch = {args.pitch_deg}°" if args.pitch_deg is not None else ""))

    cameras = load_cameras_json(args.cameras_json) if args.cameras_json else None
    view_indices = None
    if args.extra_views:
        try:
            view_indices = [int(x) for x in args.extra_views.split(",") if x.strip()]
        except ValueError:
            print(f"  ! --extra-views: failed to parse {args.extra_views!r}; "
                  "ignoring.")
            view_indices = None
    calibration_deg = None
    if args.calibration:
        try:
            parts = [float(x) for x in args.calibration.split(",") if x.strip()]
            if len(parts) == 2:
                calibration_deg = (parts[0], parts[1])
            else:
                print(f"  ! --calibration: expected 'yaw_deg,pitch_deg', "
                      f"got {args.calibration!r}; ignoring.")
        except ValueError:
            print(f"  ! --calibration: failed to parse {args.calibration!r}; ignoring.")
    if cameras is not None and view_indices:
        print(f"  Aligned-views pass enabled — view indices {view_indices}.")

    ply_transform = None if args.ply_transform == "none" else SAVE_PLY_YUP_TRANSFORM
    for subdir in ["recon"]:
        print(f"\n=== Processing subdirectory: {subdir} ===")
        process_subdir(args.input_dir / subdir, args.output_dir / subdir,
                       fov_deg=args.fov_deg, r=args.r,
                       threejs_root=args.threejs_root, modality=args.modality,
                       cameras=cameras, view_indices=view_indices,
                       ply_transform=ply_transform,
                       yaw_offset_deg=args.yaw_offset_deg,
                       pitch_deg=args.pitch_deg,
                       calibration_deg=calibration_deg)

    print("\nBatch rendering complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
