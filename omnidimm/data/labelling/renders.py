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
"""Render a mesh with Blender and read the passes back as model inputs."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from ...blender import discover
from . import sources

#: What Blender writes, and the modality each pass feeds. `rgb` is a PNG, the rest are 32-bit EXR.
PASSES: Tuple[str, ...] = ("rgb", "depth", "normals", "alpha")

#: Which pass each modality is built from.
MODALITY_PASS: Dict[str, str] = {
    "image_cosmos": "rgb",
    "image_cosmos_448": "rgb",
    "unposed_image_cosmos": "rgb",
    "raw_rgb": "rgb",
    "raw_rgb_448": "rgb",
    "DINOv2-B14-224": "rgb",
    "DINOv2-B14-global": "rgb",
    "CLIP-B16-224": "rgb",
    "canny_edges": "rgb",
    "depth_cosmos": "depth",
    "depth_cosmos_224_8": "depth",
    "normals_v2": "normals",
    "normals_v2@224": "normals",
    "mask": "alpha",
}

#: The subset that comes straight out of a pass.
FROM_PASS: Tuple[str, ...] = (
    "image_cosmos", "image_cosmos_448", "depth_cosmos", "normals_v2@224", "mask",
)

#: The size edge detection runs at — `canny_edges`' own `image_size`. Resize before detecting.
CANNY_IMAGE_SIZE = 224


def source_render_size() -> int:
    """Return the source render resolution used by the ray crop."""
    from ...generation.conditioning.rays import COSMOS_SOURCE_RENDER_SIZE

    return int(COSMOS_SOURCE_RENDER_SIZE)


def depth_range_default() -> Tuple[float, float]:
    """Return the training depth normalization range."""
    from ...tokenizers.depth.data import ObjaverseDepthDataset

    params = inspect.signature(ObjaverseDepthDataset.__init__).parameters
    return float(params["depth_minimum"].default), float(params["depth_maximum"].default)


def canny_thresholds() -> Tuple[float, float]:
    """The Canny hysteresis window, read off `ObjaverseCannyEdgesDataset.__init__`'s defaults."""
    from ...tokenizers.canny_edges.data import ObjaverseCannyEdgesDataset

    params = inspect.signature(ObjaverseCannyEdgesDataset.__init__).parameters
    return float(params["low_threshold"].default), float(params["high_threshold"].default)


#: Kept as a legacy alias so existing callers continue to work; `depth_range` is the public name.
_depth_range = depth_range_default


@dataclass(frozen=True)
class RenderedView:
    """One rendered view: the camera Blender used, and wherever each pass landed."""

    view: int
    file_path: str
    transform_matrix: np.ndarray
    rgb: Optional[Path] = None
    depth: Optional[Path] = None
    normals: Optional[Path] = None
    alpha: Optional[Path] = None

    def path(self, pass_name: str) -> Optional[Path]:
        return getattr(self, pass_name)


@dataclass(frozen=True)
class RenderSet:
    """A finished render directory, indexed by view."""

    root: Path
    camera_angle_x: float
    views: Tuple[RenderedView, ...]
    meta: Mapping[str, Any]

    @property
    def poses(self) -> Dict[int, np.ndarray]:
        """`{view: 4x4}` — Blender's own `transform_matrix`, for `camera.GTPose`."""
        return {v.view: v.transform_matrix for v in self.views}

    def view(self, index: int) -> RenderedView:
        for candidate in self.views:
            if candidate.view == index:
                return candidate
        raise KeyError(f"no view {index} in {self.root} (have {[v.view for v in self.views]})")

    @property
    def has_passes(self) -> bool:
        """Whether depth/normals/alpha are present — false for an `--rgb_only` or crashed render."""
        if not self.views:
            return False
        return all(v.depth and v.normals and v.alpha for v in self.views)

    def images(
        self,
        index: int,
        modalities: Optional[Iterable[str]] = None,
        depth_range: Optional[Tuple[float, float]] = None,
        allow_size_mismatch: bool = False,
    ) -> Dict[str, Any]:
        """One view's passes as PIL images, each already in its modality's input convention."""
        from PIL import Image

        got = self.view(index)
        wanted = list(modalities) if modalities is not None else list(FROM_PASS)
        unknown = [m for m in wanted if m not in MODALITY_PASS]
        if unknown:
            raise KeyError(
                f"{unknown} are not built from a Blender pass. Known: {sorted(MODALITY_PASS)}"
            )

        out: Dict[str, Any] = {}
        for modality in wanted:
            pass_name = MODALITY_PASS[modality]
            path = got.path(pass_name)
            if path is None:
                continue
            if pass_name == "rgb":
                out[modality] = (
                    _canny_edges(path) if modality == "canny_edges"
                    else Image.open(path).convert("RGB")
                )
            elif pass_name == "depth":
                out[modality] = Image.fromarray(
                    _depth_normalised(path, depth_range or depth_range_default())
                )
            elif pass_name == "normals":
                out[modality] = Image.fromarray(
                    _normals_view_space(path, got.transform_matrix)
                )
            elif pass_name == "alpha":
                out[modality] = Image.fromarray(_mask_from_alpha(path))

        if not allow_size_mismatch:
            self._check_source_size(out, wanted)
        return out

    def _check_source_size(self, produced: Mapping[str, Any], wanted: Sequence[str]) -> None:
        """Refuse to hand back a cosmos input rendered at the wrong resolution."""
        from ...generation.conditioning.rays import COSMOS_PIPELINE_MODALITIES

        cosmos = [m for m in wanted if m in COSMOS_PIPELINE_MODALITIES and m in produced]
        if not cosmos:
            return
        expected = source_render_size()
        for modality in cosmos:
            width, height = produced[modality].size
            if width == expected and height == expected:
                continue
            raise ValueError(
                f"{modality} was rendered at {width}x{height}, but the cosmos ray crop is built as "
                f"2 * {expected} / short_size — it assumes a {expected}px square source. At "
                f"{width}px the rays span {(expected / width):.2f}x the true angular extent, which "
                f"comes out as a recognisable object that is squished, with no error. Re-render at "
                f"{expected} (the default), or pass allow_size_mismatch=True if the crop is being "
                f"handled some other way."
            )


def _read_exr(path: Path) -> np.ndarray:
    """First channel of a 32-bit EXR, exactly as the datasets read theirs."""
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2

    arr = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if arr is None:
        raise ValueError(f"could not read {path} as an EXR (is OPENCV_IO_ENABLE_OPENEXR set?)")
    return arr


def _depth_normalised(path: Path, depth_range: Tuple[float, float]) -> np.ndarray:
    """Metres -> [0, 1], mirroring `ObjaverseDepthDataset.normalize_depth`."""
    minimum, maximum = depth_range
    depth = _read_exr(path)[:, :, 0].astype(np.float32)
    scaled = (np.clip(depth, minimum, maximum) - minimum) / (maximum - minimum)
    return (scaled * 255.0).round().astype(np.uint8)


def _normals_view_space(path: Path, transform_matrix: np.ndarray) -> np.ndarray:
    """World-space normals -> the view-space [0, 1] encoding `normals_v2` was trained on."""
    normals = _read_exr(path)[:, :, :3].astype(np.float32)
    if np.isnan(normals).any():
        # Replace invalid normal values before transforming them.
        normals = np.nan_to_num(normals, nan=0.0)

    world_to_camera = np.linalg.inv(np.asarray(transform_matrix, dtype=np.float32))
    view = normals @ world_to_camera[:3, :3].T
    view = (view + 1.0) / 2.0
    return (np.clip(view, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _canny_edges(path: Path, image_size: int = CANNY_IMAGE_SIZE) -> Any:
    """RGB -> white edges on black, mirroring `ObjaverseCannyEdgesDataset.obtain_edges`."""
    import cv2
    from PIL import Image

    low, high = canny_thresholds()
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None:
        raise ValueError(f"could not read {path} as an image")
    array = cv2.cvtColor(
        array, cv2.COLOR_BGRA2RGBA if array.shape[-1] == 4 else cv2.COLOR_BGR2RGB
    )
    if array.shape[0] != image_size or array.shape[1] != image_size:
        array = cv2.resize(array, (image_size, image_size))
    return Image.fromarray(cv2.Canny(array, low, high))


def _mask_from_alpha(path: Path) -> np.ndarray:
    """Alpha -> the `mask` convention: white is the object, thresholded at 0.5."""
    alpha = _read_exr(path)[:, :, 0].astype(np.float32)
    return ((alpha > 0.5) * 255).astype(np.uint8)


def _resolve_binary(binary: Optional[str], rgb_only: bool) -> str:
    if binary:
        return binary
    found = discover.find_render_binary()
    if found:
        return found
    if rgb_only:
        fallback = discover.find_binary()
        if fallback:
            return fallback
    raise RuntimeError(
        "no Blender that can run blender/render_object.py. It needs "
        f"{discover.REQUIRED_VERSIONS['data labelling / rendering']} — the depth/normal/alpha "
        "passes are built from compositor node types Blender 5.1 removed, so the newest install "
        "cannot substitute. Set OMNIDIMM_BLENDER_RENDER_BIN, or run "
        "`python scripts/install_blender_labelling.py`. Pass rgb_only=True to accept colour only "
        "on whatever Blender is present."
    )


def render_views(
    source: Any,
    out_dir: Path | str,
    n_views: int = 4,
    resolution: Optional[int] = None,
    camera_dist: float = 2.0,
    elevations: int = 1,
    rgb_only: bool = False,
    binary: Optional[str] = None,
    timeout_s: int = 1800,
    extra_args: Sequence[str] = (),
    clean: bool = True,
    cam_sample_mode: str = "random",
    seed: Optional[int] = 0,
) -> RenderSet:
    """Render `source` and index the result."""
    resolution = source_render_size() if resolution is None else int(resolution)
    out_dir = Path(out_dir)
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh_path = _as_path(source, out_dir)
    script = Path(__file__).resolve().parent / "blender" / "render_object.py"
    if not script.is_file():
        raise FileNotFoundError(f"render script missing at {script}")

    command = [
        _resolve_binary(binary, rgb_only), "--background", "--python", str(script), "--",
        "--input", str(mesh_path), "--output", str(out_dir),
        "--resolution_x", str(resolution), "--resolution_y", str(resolution),
        "--cam_sample_mode", cam_sample_mode,
        "--camera_dist", str(camera_dist),
    ]
    if cam_sample_mode == "uniform":
        # A lat/long grid: `n_views` is the azimuth count, `elevations` the number of bands.
        command += ["--vertical_angles", str(elevations), "--horizontal_angles", str(n_views)]
    else:
        command += ["--n_random_views", str(n_views)]
        if seed is not None:
            command += ["--seed", str(seed)]
    command += list(extra_args)
    if rgb_only:
        command.append("--rgb_only")

    # Preserve subprocess diagnostics even when Blender emits non-UTF-8 bytes.
    done = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    result = read_render_set(out_dir)
    if not result.views:
        tail = (done.stdout or "")[-2000:] + (done.stderr or "")[-2000:]
        raise RuntimeError(
            f"render produced no views in {out_dir} (blender exit {done.returncode}, which means "
            f"nothing — it exits 0 on an uncaught Python exception). Tail:\n{tail}"
        )
    return result


def _as_path(source: Any, out_dir: Path) -> Path:
    """A filesystem path for the renderer, exporting an in-memory mesh if that is what we got."""
    if isinstance(source, (str, Path)):
        return Path(source)
    staged = out_dir / "input_mesh.glb"
    exported = sources._as_trimesh(source, prepare=False)
    exported.export(staged)
    return staged


def read_render_set(root: Path | str, split: str = "all") -> RenderSet:
    """Index an existing render directory through its `transforms_<split>.json`."""
    root = Path(root)
    transforms = root / f"transforms_{split}.json"
    if not transforms.is_file():
        return RenderSet(root=root, camera_angle_x=float("nan"), views=(), meta={})

    meta = json.loads(transforms.read_text(encoding="utf-8"))
    views = []
    for index, frame in enumerate(meta.get("frames", [])):
        relative = frame["file_path"]
        found = {}
        for pass_name in PASSES:
            suffix = ".png" if pass_name == "rgb" else ".exr"
            candidate = root / pass_name / f"{relative}{suffix}"
            found[pass_name] = candidate if candidate.is_file() else None
        if found["rgb"] is None:
            continue
        views.append(
            RenderedView(
                view=index,
                file_path=relative,
                transform_matrix=np.asarray(frame["transform_matrix"], dtype=np.float32),
                **found,
            )
        )
    return RenderSet(
        root=root,
        camera_angle_x=float(meta["camera_angle_x"]),
        views=tuple(views),
        meta=meta,
    )
