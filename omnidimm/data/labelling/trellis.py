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
"""Build TRELLIS SLAT inputs from geometry, views, and DINOv2 features."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from ...utils.paths import repo_root
from .runner import TRELLIS_GRID, MeshLabeller, labels
from .sources import MESH_SUFFIXES, _maybe_npz, _unwrap

#: Upstream's split: uniform views for coverage, random ones to break the lattice's symmetry.
N_UNIFORM, N_RANDOM = 50, 50
#: The feature pass resizes to 518, so rendering smaller throws resolution away.
RESOLUTION = 512
#: `SLatEncoder` and upstream's voxelizer are both fixed at 64^3.
GRID = 64
FEATURE_MODEL = "dinov2_vitl14_reg"
#: Generous: a timeout here wastes the whole render.
RENDER_TIMEOUT_S = 3600.0
FEATURE_TIMEOUT_S = 1800.0

# Path to the bundled TRELLIS render script, relative to the checkout root.
RENDER_SCRIPT = "omnidimm/data/labelling/blender/render_trellis.py"


class TrellisDataError(RuntimeError):
    """A stage produced nothing usable."""


# --------------------------------------------------------------------------- upstream discovery

def upstream_toolkit() -> Optional[Path]:
    """The installed `dataset_toolkits` directory, or None. Upstream's scripts must be run from it."""
    try:
        import dataset_toolkits
    except Exception:  # noqa: BLE001
        return None
    return Path(dataset_toolkits.__file__).parent


def upstream_version() -> Optional[str]:
    """The pinned upstream commit, for the provenance record."""
    try:
        from importlib.metadata import version

        return version("trellis-upstream")
    except Exception:  # noqa: BLE001
        return None


def require_upstream() -> Path:
    toolkit = upstream_toolkit()
    if toolkit is None:
        raise TrellisDataError(
            "TRELLIS' dataset toolkit is not installed. Run "
            "`bash scripts/install_trellis_upstream.sh` on the node: it clones a pinned "
            "commit and installs with --no-deps, so nothing in this environment changes. "
            "(OMNIDIMM_TRELLIS_PREPROCESS=port uses this repo's port of the same two steps instead.)"
        )
    return toolkit


def use_port() -> bool:
    """True when the caller asked for this repo's port of the middle two stages, not upstream's."""
    return os.environ.get("OMNIDIMM_TRELLIS_PREPROCESS", "upstream").strip().lower() == "port"


# --------------------------------------------------------------------------- stage 1: render

def render_views(
    mesh: Any,
    destination: Any,
    *,
    n_uniform: int = N_UNIFORM,
    n_random: int = N_RANDOM,
    resolution: int = RESOLUTION,
    engine: str = "CYCLES",
    timeout_s: float = RENDER_TIMEOUT_S,
    rotate_x_deg: float = 0.0,
) -> Path:
    """Render `mesh` into a TRELLIS render set at `destination`. Returns the directory."""
    from ...blender import discover as blender

    binary = blender.find_binary()
    if binary is None:
        raise TrellisDataError(
            "no Blender binary found; the render pass needs one. "
            + blender.status(configure=True).explain()
        )
    script = _repo_root() / RENDER_SCRIPT
    if not script.is_file():
        raise TrellisDataError(f"the render script is missing: {script}")

    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    source = _rotated_copy(mesh, out, rotate_x_deg) if rotate_x_deg else Path(str(mesh))
    command = [
        binary, "--background", "--python", str(script), "--",
        "--object", str(source),
        "--output_folder", str(out),
        "--resolution", str(resolution),
        "--num_uniform_views", str(n_uniform),
        "--num_random_views", str(n_random),
        "--engine", engine,
        "--save_mesh",
    ]
    logger.info(f"[trellis] rendering {n_uniform}+{n_random} views of {Path(str(mesh)).name} -> {out}")
    started = time.time()
    try:
        completed = subprocess.run(command, check=False, capture_output=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise TrellisDataError(
            f"the render pass timed out after {timeout_s:.0f}s. On CPU this is expected: Cycles at "
            f"{resolution}px x {n_uniform + n_random} views needs a GPU."
        ) from None
    elapsed = time.time() - started
    if completed.returncode != 0:
        tail = completed.stderr.decode(errors="replace")[-600:]
        raise TrellisDataError(f"blender exited {completed.returncode} after {elapsed:.0f}s: {tail}")

    try:
        verify_render_set(out, expected_views=n_uniform + n_random)
    except TrellisDataError as exc:
        # Include the render log when validation fails.
        log = Path("blender_render.log")
        raise TrellisDataError(
            f"{exc}\n-- blender stdout tail --\n"
            f"{completed.stdout.decode(errors='replace')[-1500:]}\n"
            f"-- blender stderr tail --\n{completed.stderr.decode(errors='replace')[-1500:]}\n"
            f"-- {log} tail --\n"
            f"{log.read_text(errors='replace')[-800:] if log.is_file() else '(absent)'}"
        ) from None
    logger.info(f"[trellis] rendered in {elapsed:.0f}s")
    return out


def _rotated_copy(mesh: Any, out: Path, degrees: float) -> Path:
    """`mesh` rotated about X, written beside the renders and kept as the geometry the SLAT describes."""
    import trimesh

    loaded = trimesh.load(str(mesh), force="mesh")
    loaded.apply_transform(
        trimesh.transformations.rotation_matrix(np.deg2rad(degrees), [1, 0, 0])
    )
    path = out / f"{Path(str(mesh)).stem}_rotx{int(degrees)}.glb"
    loaded.export(str(path))
    logger.info(f"[trellis] rotated {degrees:+.0f} deg about X -> {path}")
    return path


def verify_render_set(render_dir: Any, expected_views: Optional[int] = None) -> Dict[str, Any]:
    """`transforms.json` + one PNG per frame + `mesh.ply`, or raise saying which is missing."""
    directory = Path(render_dir)
    transforms = directory / "transforms.json"
    if not transforms.is_file():
        raise TrellisDataError(f"{directory} has no transforms.json; the render pass did not finish")
    frames = json.loads(transforms.read_text())["frames"]
    missing = [f["file_path"] for f in frames if not (directory / f["file_path"]).is_file()]
    if missing:
        raise TrellisDataError(
            f"{len(missing)} of {len(frames)} frames in transforms.json have no image "
            f"(first: {missing[0]})"
        )
    if expected_views is not None and len(frames) != expected_views:
        raise TrellisDataError(
            f"{directory} holds {len(frames)} views, not {expected_views}. A short render set encodes "
            f"to a valid SLAT built from less evidence than the training data."
        )
    if not (directory / "mesh.ply").is_file():
        raise TrellisDataError(
            f"{directory} has no mesh.ply — render with --save_mesh. Voxelizing the original file "
            f"instead would use a different frame from the cameras."
        )
    return {"views": len(frames), "mesh": str(directory / "mesh.ply")}


# --------------------------------------------------------------------------- stages 2+3

def stage_upstream_layout(render_dir: Any, work: Any, uid: str) -> Path:
    """Lay out one object the way upstream's scripts expect, symlinking rather than copying renders."""
    root = Path(work)
    (root / "renders").mkdir(parents=True, exist_ok=True)
    (root / "voxels").mkdir(parents=True, exist_ok=True)
    link = root / "renders" / uid
    if link.is_symlink() or link.exists():
        if link.is_symlink():
            link.unlink()
    if not link.exists():
        link.symlink_to(Path(render_dir).resolve(), target_is_directory=True)
    # Mark the record ready for upstream feature extraction.
    (root / "metadata.csv").write_text(
        "sha256,rendered,voxelized\n" f"{uid},True,True\n", encoding="utf-8"
    )
    return root


def voxelize(render_dir: Any, work: Any, uid: str) -> int:
    """Occupied voxel centres -> `<work>/voxels/<uid>.ply`, via upstream's `_voxelize`. Returns the count."""
    root = Path(work)
    if use_port():
        return _voxelize_with_port(render_dir, root, uid)
    require_upstream()
    from dataset_toolkits.voxelize import _voxelize

    record = _voxelize(None, uid, str(root))
    count = int(record.get("num_voxels", 0))
    if count == 0:
        raise TrellisDataError(f"voxelizing {uid} produced no occupied voxels")
    logger.info(f"[trellis] {count:,} voxels (upstream)")
    return count


def _voxelize_with_port(render_dir: Any, work: Path, uid: str) -> int:
    """This repo's port, writing upstream's file so the rest of the pipeline is identical."""
    import numpy as np
    import utils3d

    centres = voxelize_mesh_geometry(Path(render_dir) / "mesh.ply", grid_size=GRID)
    if centres is None or len(centres) == 0:
        raise TrellisDataError(f"voxelizing {uid} produced no occupied voxels (port)")
    utils3d.io.write_ply(str(work / "voxels" / f"{uid}.ply"), np.asarray(centres))
    logger.info(f"[trellis] {len(centres):,} voxels (port)")
    return len(centres)


def extract_features(work: Any, uid: str, *, timeout_s: float = FEATURE_TIMEOUT_S) -> Path:
    """Per-voxel DINOv2 features -> `<work>/features/<model>/<uid>.npz`. Returns the path."""
    root = Path(work)
    if use_port():
        return _extract_features_with_port(root, uid)
    toolkit = require_upstream()
    out = root / "features" / FEATURE_MODEL / f"{uid}.npz"
    command = [
        _python(), str(toolkit / "extract_feature.py"),
        "--output_dir", str(root),
        "--model", FEATURE_MODEL,
    ]
    logger.info(f"[trellis] extracting {FEATURE_MODEL} features (upstream) for {uid}")
    started = time.time()
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, timeout=timeout_s, cwd=str(toolkit),
        )
    except subprocess.TimeoutExpired:
        raise TrellisDataError(f"the feature pass timed out after {timeout_s:.0f}s") from None
    if completed.returncode != 0:
        tail = completed.stderr.decode(errors="replace")[-600:]
        raise TrellisDataError(f"extract_feature.py exited {completed.returncode}: {tail}")
    if not out.is_file():
        # Require the expected output file, not only a successful exit code.
        tail = completed.stdout.decode(errors="replace")[-600:]
        raise TrellisDataError(
            f"extract_feature.py exited 0 but wrote no {out.name}. Its filter drops any row whose "
            f"renders/voxels are missing, so it can process nothing and succeed. Output: {tail}"
        )
    logger.info(f"[trellis] features in {time.time() - started:.0f}s -> {out}")
    return out


def _extract_features_with_port(work: Path, uid: str) -> Path:
    """This repo's port, writing upstream's `.npz` keys so the two are interchangeable."""
    import numpy as np
    import utils3d

    centres = utils3d.io.read_ply(str(work / "voxels" / f"{uid}.ply"))[0]
    feats = port_features(work / "renders" / uid, np.asarray(centres))
    if feats is None:
        raise TrellisDataError(f"the port produced no features for {uid}")
    indices = np.clip(np.floor((np.asarray(centres) + 0.5) * GRID).astype(np.int32), 0, GRID - 1)
    out = work / "features" / FEATURE_MODEL / f"{uid}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, patchtokens=feats.astype(np.float16), indices=indices)
    logger.info(f"[trellis] features (port) -> {out}")
    return out


# --------------------------------------------------------------------------- stage 4 + the driver

def slat_from_features(features: Any, device: Any) -> Dict[str, Any]:
    """`features/<model>/<uid>.npz` -> `{coords, feats}`, through the SLAT encoder."""
    import numpy as np
    import torch

    payload = np.load(str(features))
    coords = np.asarray(payload["indices"], dtype=np.int32)
    feats = np.asarray(payload["patchtokens"], dtype=np.float32)
    if len(coords) != len(feats):
        raise TrellisDataError(
            f"{features} holds {len(coords)} voxels and {len(feats)} feature rows; upstream writes "
            f"one row per occupied voxel, so this file is not what it claims"
        )
    encoder, sparse = _slat_encoder(device)
    batched = torch.cat(
        [torch.zeros(len(coords), 1, dtype=torch.int32), torch.as_tensor(coords, dtype=torch.int32)],
        dim=1,
    ).to(device)
    with torch.no_grad():
        latent = encoder(
            sparse.SparseTensor(feats=torch.as_tensor(feats).to(device), coords=batched),
            sample_posterior=False,
        )
    return {
        "coords": latent.coords[:, 1:].cpu().numpy().astype(np.int32),
        "feats": latent.feats.cpu().numpy().astype(np.float32),
    }


def from_mesh(
    mesh: Any,
    work: Any,
    *,
    uid: Optional[str] = None,
    device: Any = None,
    n_uniform: int = N_UNIFORM,
    n_random: int = N_RANDOM,
    resolution: int = RESOLUTION,
    render_dir: Optional[Any] = None,
    rotate_x_deg: float = 0.0,
) -> Tuple[Path, Dict[str, Any]]:
    """Build the TRELLIS ``.npz`` input from a mesh and return its provenance."""
    import numpy as np
    import torch

    uid = uid or Path(str(mesh)).stem
    root = Path(work)
    root.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    renders = Path(render_dir) if render_dir else render_views(
        mesh, root / "renders_raw" / uid,
        n_uniform=n_uniform, n_random=n_random, resolution=resolution,
        rotate_x_deg=rotate_x_deg,
    )
    stats = verify_render_set(renders, expected_views=None if render_dir else n_uniform + n_random)

    stage_upstream_layout(renders, root, uid)
    n_voxels = voxelize(renders, root, uid)
    features = extract_features(root, uid)
    sparse = slat_from_features(features, device)

    out = root / f"{uid}_slat.npz"
    np.savez_compressed(out, coords=sparse["coords"], feats=sparse["feats"])
    provenance = {
        "uid": uid,
        "mesh": str(mesh),
        "views": stats["views"],
        "voxels": n_voxels,
        "latents": int(len(sparse["coords"])),
        "renderer": RENDER_SCRIPT,
        "rotate_x_deg": rotate_x_deg,
        "preprocess": "port" if use_port() else "upstream",
        "trellis_upstream": upstream_version(),
        "npz": str(out),
    }
    logger.info(f"[trellis] {json.dumps(provenance)}")
    return out, provenance


# --------------------------------------------------------------------------- helpers

def _repo_root() -> Path:
    """The checkout root, so the render script is found without an env var."""
    return repo_root()


def _python() -> str:
    import sys

    return sys.executable or "python"


# --------------------------------------------------------------------------- the labeller

@labels("trellis")
def _prepare_trellis(source: Any, ctx: MeshLabeller, modality: str) -> Dict[str, torch.Tensor]:
    """Prepare a dense SLAT grid from sparse data, renders, or a mesh file."""
    from omnidimm.tokenizers.trellis.data import TrellisDataset

    sparse = _maybe_npz(source, keys=("coords",), whole=True)
    if sparse is None:
        path = Path(source) if isinstance(source, (str, Path)) else None
        if path is not None and path.is_dir():
            sparse = _encode_slat(path, ctx.device)
        elif path is not None and path.suffix.lower() in MESH_SUFFIXES:
            sparse = _slat_from_mesh(path, ctx)
        else:
            raise NotImplementedError(
                "trellis needs a {coords, feats} .npz, a directory of TRELLIS-format renders (50+50 "
                "views with transforms.json, as `omnidimm.data.labelling.blender.render_trellis` "
                f"writes), or a mesh file ({', '.join(sorted(MESH_SUFFIXES))}) to render into one. A "
                "mesh is accepted now, but it is a render pass rather than a shortcut: SLAT is "
                "encoded from multi-view DINOv2 features, so there is no mesh->SLAT arithmetic to do "
                "instead."
            )
    grid = TrellisDataset._rasterise_sparse_to_dense_fast(
        None,
        {"coords": np.asarray(sparse["coords"]), "feats": np.asarray(sparse["feats"], dtype=np.float32)},
        grid_size=TRELLIS_GRID,
    )
    return {"grid": grid.unsqueeze(0).to(ctx.device)}


def cache_root(ctx: MeshLabeller) -> Path:
    """Return the SLAT cache directory, using ``OMNIDIMM_TRELLIS_CACHE`` when set."""
    override = os.environ.get("OMNIDIMM_TRELLIS_CACHE")
    return Path(override) if override else Path(ctx.pool.temp_folder) / "trellis_data"


def _slat_from_mesh(mesh: Path, ctx: MeshLabeller) -> Dict[str, np.ndarray]:
    """Render + preprocess + encode, and reuse the result if it is already on disk."""
    import numpy as np

    work = cache_root(ctx) / mesh.stem
    cached = work / f"{mesh.stem}_slat.npz"
    if cached.is_file():
        logger.info(f"[trellis] reusing {cached}")
        payload = np.load(str(cached))
        return {"coords": payload["coords"], "feats": payload["feats"]}
    path, provenance = from_mesh(mesh, work, device=ctx.device)
    logger.info(f"[trellis] labelled {mesh.name}: {provenance}")
    payload = np.load(str(path))
    return {"coords": payload["coords"], "feats": payload["feats"]}


def _slat_encoder(device: torch.device) -> tuple:
    """`(SLatEncoder, sparse module)` — Microsoft's SLAT encoder, on `device`."""
    import json

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from omnidimm.tokenizers.trellis.trellis.models.structured_latent_vae.encoder import SLatEncoder
    from omnidimm.tokenizers.trellis.trellis.modules import sparse as sp

    local = os.environ.get("OMNIDIMM_TOKENIZER_CKPT_ROOT")
    where = {"local_dir": os.path.join(local, "trellis_microsoft")} if local else {}
    config_path = hf_hub_download(
        "microsoft/TRELLIS-image-large", "ckpts/slat_enc_swin8_B_64l8_fp16.json", **where,
    )
    weights_path = hf_hub_download(
        "microsoft/TRELLIS-image-large", "ckpts/slat_enc_swin8_B_64l8_fp16.safetensors", **where,
    )
    with open(config_path) as handle:
        args = json.load(handle)["args"]
    encoder = SLatEncoder(**args).to(device).eval()
    encoder.load_state_dict(load_file(weights_path), strict=False)
    return encoder, sp


def _encode_slat(render_dir: Path, device: torch.device) -> Dict[str, np.ndarray]:
    """TRELLIS-format renders -> `{coords, feats}`, using this repo's voxelizer rather than upstream's."""
    if not any(render_dir.glob("transforms*.json")):
        raise FileNotFoundError(
            f"{render_dir} holds no transforms*.json — it is not a TRELLIS render set. Produce one "
            f"with `omnidimm.data.labelling.blender.render_trellis` (50+50 views, Cycles), or call "
            f"`trellis_data.render_views`."
        )
    voxelized = voxelize_views(render_dir, grid_size=TRELLIS_GRID, device=device)
    if voxelized is None:
        raise RuntimeError(f"voxelizing {render_dir} produced nothing")
    coords, feats = voxelized

    encoder, sp = _slat_encoder(device)
    batched = torch.cat(
        [torch.zeros(len(coords), 1, dtype=torch.int32),
         torch.as_tensor(np.asarray(coords), dtype=torch.int32)],
        dim=1,
    ).to(device)
    features = torch.as_tensor(np.asarray(feats), dtype=torch.float32).to(device)
    with torch.no_grad():
        latent = encoder(sp.SparseTensor(feats=features, coords=batched), sample_posterior=False)
    return {
        "coords": latent.coords[:, 1:].cpu().numpy().astype(np.int32),
        "feats": latent.feats.cpu().numpy().astype(np.float32),
    }


# Ported TRELLIS preprocessing: voxelize, sample DINOv2 features, and encode SLAT.
# Camera transforms and alpha compositing follow upstream.


_PATCH_SIDE = 37  # 518 / 14 (DINOv2-L patch size)


# ---------------------------------------------------------------------------- step 1: mesh → voxels

def voxelize_mesh_geometry(
    mesh_path: Path,
    grid_size: int = 64,
    obj_bounds: float = 0.5,
) -> Optional["np.ndarray"]:  # noqa: F821
    """Return per-voxel centre positions in world coords ``[-obj_bounds, obj_bounds]³``."""
    try:
        import open3d as o3d
    except ImportError as exc:
        print(f"[trellis] open3d missing: {exc}", file=sys.stderr)
        return None
    if not mesh_path.is_file():
        print(f"[trellis] voxelize: mesh missing {mesh_path}", file=sys.stderr)
        return None
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh.vertices) == 0:
        print(f"[trellis] voxelize: empty mesh {mesh_path}", file=sys.stderr)
        return None
    # Clip vertices to the normalized TRELLIS bounds before voxelization.
    verts = np.clip(np.asarray(mesh.vertices), -obj_bounds + 1e-6, obj_bounds - 1e-6)
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh,
        voxel_size=(2 * obj_bounds) / grid_size,
        min_bound=(-obj_bounds, -obj_bounds, -obj_bounds),
        max_bound=(obj_bounds, obj_bounds, obj_bounds),
    )
    indices = np.array([v.grid_index for v in vg.get_voxels()], dtype=np.int64)
    if len(indices) == 0:
        print(f"[trellis] voxelize: no voxels for {mesh_path}", file=sys.stderr)
        return None
    # Convert integer indices back to world-space centres (matches upstream).
    centres = (indices + 0.5) / grid_size - obj_bounds
    return centres.astype(np.float32)


# ---------------------------------------------------------------------------- step 2: views → per-voxel features

def _load_dinov2(model_name: str = "dinov2_vitl14_reg", device=None):
    import torch
    model = torch.hub.load("facebookresearch/dinov2", model_name, trust_repo=True)
    model.eval().to(device if device is not None else "cuda")
    return model


def _load_views(renders_dir: Path):
    """Read transforms.json + each frame's RGBA into the shape upstream uses."""
    import torch
    import utils3d
    from PIL import Image

    tf_path = renders_dir / "transforms.json"
    if not tf_path.is_file():
        # Accept the filename variants written by the TRELLIS and EEVEE renderers.
        cands = list(renders_dir.glob("transforms*.json"))
        if not cands:
            print(f"[trellis] no transforms.json under {renders_dir}", file=sys.stderr)
            return []
        tf_path = cands[0]
    meta = json.loads(tf_path.read_text())
    frames = meta.get("frames", [])

    out = []
    for frame in frames:
        rel = frame.get("file_path", "")
        cands = [
            renders_dir / rel,
            renders_dir / (Path(rel).name if not str(rel).endswith(".png") else rel),
            (renders_dir / rel).with_suffix(".png"),
            renders_dir / f"{Path(rel).stem}.png",
        ]
        rgb_path = next((c for c in cands if c.is_file()), None)
        if rgb_path is None:
            continue
        img = Image.open(rgb_path).convert("RGBA")
        img = img.resize((518, 518), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.shape[-1] != 4:
            # No alpha channel — fall back to opaque.
            alpha = np.ones_like(arr[..., :1])
            arr = np.concatenate([arr, alpha], axis=-1)
        # Pre-multiply alpha — upstream zeros out background pixels.
        rgb = arr[..., :3] * arr[..., 3:4]
        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float()  # (3, 518, 518)

        c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
        # Blender → OpenCV axis flip (negate Y & Z of the rotation columns).
        c2w[:3, 1:3] *= -1
        ext = torch.inverse(c2w)
        fov = float(frame.get("camera_angle_x", 0.7))
        intr = utils3d.torch.intrinsics_from_fov_xy(
            torch.tensor(fov), torch.tensor(fov),
        )
        out.append({"image": rgb_t, "extrinsics": ext, "intrinsics": intr})
    return out


def port_features(
    renders_dir: Path,
    voxel_centres: "np.ndarray",  # noqa: F821
    *,
    device=None,
    batch_size: int = 8,
    model_name: str = "dinov2_vitl14_reg",
) -> Optional["np.ndarray"]:  # noqa: F821
    """Average DINOv2 patch features sampled at each voxel centre across views."""
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    import utils3d

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    views = _load_views(renders_dir)
    if not views:
        return None

    model = _load_dinov2(model_name, device=device)
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    n_register = getattr(model, "num_register_tokens", 0)
    n_patch = _PATCH_SIDE

    positions = torch.from_numpy(voxel_centres).float().to(device)  # (N, 3)
    n_views = len(views)

    # Accumulate feature batches to limit GPU memory use.
    feat_sum = torch.zeros(positions.shape[0], 1024, device=device)
    feat_count = 0
    with torch.no_grad():
        for i in range(0, n_views, batch_size):
            chunk = views[i:i + batch_size]
            imgs = torch.stack([norm(v["image"]) for v in chunk]).to(device)
            exts = torch.stack([v["extrinsics"] for v in chunk]).to(device)
            intrs = torch.stack([v["intrinsics"] for v in chunk]).to(device)
            feats_d = model(imgs, is_training=True)
            tokens = feats_d["x_prenorm"][:, n_register + 1:].permute(0, 2, 1)
            tokens = tokens.reshape(len(chunk), -1, n_patch, n_patch)
            uv = utils3d.torch.project_cv(positions, exts, intrs)[0] * 2 - 1
            sampled = F.grid_sample(
                tokens, uv.unsqueeze(1),
                mode="bilinear", align_corners=False,
            )  # (B, D, 1, N)
            sampled = sampled.squeeze(2).permute(0, 2, 1)  # (B, N, D)
            feat_sum += sampled.sum(dim=0)
            feat_count += len(chunk)
            # Free per-batch tensors before the next iteration.
            del imgs, exts, intrs, feats_d, tokens, uv, sampled
            torch.cuda.empty_cache()
    pooled = (feat_sum / max(1, feat_count)).cpu().numpy().astype(np.float16)
    return pooled


# ---------------------------------------------------------------------------- public entry

def voxelize_views(
    renders_dir: Path,
    *,
    grid_size: int = 64,
    device=None,
    **kwargs,
) -> Optional[Tuple["torch.Tensor", "torch.Tensor"]]:  # noqa: F821
    """Canonical Trellis preprocessing: mesh→voxels→per-voxel DINOv2 features."""
    import torch

    centres = voxelize_mesh_geometry(renders_dir / "mesh.ply", grid_size=grid_size)
    if centres is None or len(centres) == 0:
        return None
    feats_np = port_features(renders_dir, centres, device=device)
    if feats_np is None:
        return None
    # World centres → integer voxel indices.
    indices = np.floor((centres + 0.5) * grid_size).astype(np.int32)
    indices = np.clip(indices, 0, grid_size - 1)
    return (
        torch.from_numpy(indices),
        torch.from_numpy(feats_np),
    )
