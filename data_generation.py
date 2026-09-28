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
"""Generate reusable raw inputs for one object and record their provenance."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

from omnidimm.data.raw_shards import RAW_MODALITIES


def parser() -> argparse.ArgumentParser:
    """Create the raw-data generation command-line parser."""
    command = argparse.ArgumentParser(
        description=(
            "Generate the raw inputs used by OmniDiMM's standalone modality codecs. "
            "The output manifest can be passed to tokenization.py."
        )
    )
    command.add_argument("--mesh", type=Path, required=True, help="input mesh, normally a .glb")
    command.add_argument("--out", type=Path, required=True, help="empty raw-data directory")
    command.add_argument("--uid", default=None, help="object UID (default: mesh stem)")
    command.add_argument("--folder", default="local", help="object-key folder")
    command.add_argument("--caption", default="", help="caption kept in the raw-data manifest")
    command.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="JSON object containing optional MARVEL and metadata fields",
    )
    command.add_argument("--n-views", type=int, default=20, help="number of rendered views")
    command.add_argument(
        "--lrm-views", type=int, default=12, help="number of rendered views retained for LRM inputs"
    )
    command.add_argument("--resolution", type=int, default=None, help="square render resolution")
    command.add_argument(
        "--cam-sample-mode",
        choices=("random", "uniform"),
        default="random",
        help="camera sampler used by Blender",
    )
    command.add_argument("--seed", type=int, default=0, help="camera seed for random sampling")
    command.add_argument(
        "--rgb-only",
        action="store_true",
        help="write only RGB passes; useful when preparing image-only inputs",
    )
    command.add_argument(
        "--blender-render",
        default=None,
        help="Blender 4 binary; defaults to OMNIDIMM_BLENDER_RENDER_BIN or discovery",
    )
    command.add_argument(
        "--blender",
        default=os.environ.get("OMNIDIMM_BLENDER_BIN"),
        help="Blender 5 binary for palette and bbox labelling",
    )
    command.add_argument(
        "--modalities",
        nargs="+",
        choices=RAW_MODALITIES,
        default=None,
        help="raw modalities to generate in addition to the shared renders",
    )
    command.add_argument(
        "--all-modalities",
        action="store_true",
        help="generate every raw modality, including the external feature and LRM inputs",
    )
    command.add_argument(
        "--device",
        default=None,
        help="device for external feature, field, and text encoders (default: CUDA when available)",
    )
    command.add_argument("--t5-model-name", default=os.environ.get("OMNIDIMM_T5_MODEL_NAME"))
    command.add_argument("--t5-dtype", default=os.environ.get("OMNIDIMM_T5_DTYPE"))
    command.add_argument("--t5-max-length", type=int, default=256)
    command.add_argument(
        "--manifest-name",
        default="raw_data.json",
        help="name of the manifest written below --out",
    )
    command.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the input and print the planned render without starting Blender",
    )
    return command


def _relative(path: Path, root: Path) -> str | None:
    """Return a root-relative path, or ``None`` for a missing optional pass."""
    if not path.is_file():
        return None
    return path.relative_to(root).as_posix()


def _manifest(
    rendered: Any,
    args: argparse.Namespace,
    mesh: Path,
    out: Path,
    raw_modalities: dict[str, Any],
    metadata: dict[str, str],
) -> dict[str, Any]:
    """Convert a ``RenderSet`` into a portable manifest for the next pipeline stage."""
    return {
        "format": "omnidimm-raw-data-v1",
        "uid": args.uid or mesh.stem,
        "folder": args.folder,
        "key": f"{args.folder}/{args.uid or mesh.stem}",
        "mesh": str(mesh),
        "caption": args.caption,
        "metadata": metadata,
        "render_root": ".",
        "raw_modalities": raw_modalities,
        "camera_angle_x": rendered.camera_angle_x,
        "views": [
            {
                "view": view.view,
                "transform_matrix": view.transform_matrix.tolist(),
                "rgb": _relative(view.rgb, out) if view.rgb else None,
                "depth": _relative(view.depth, out) if view.depth else None,
                "normals": _relative(view.normals, out) if view.normals else None,
                "alpha": _relative(view.alpha, out) if view.alpha else None,
            }
            for view in rendered.views
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Generate one raw object bundle and write ``raw_data.json``."""
    args = parser().parse_args(argv)
    if args.modalities and args.all_modalities:
        raise ValueError("use either --modalities or --all-modalities, not both")
    modalities = list(RAW_MODALITIES if args.all_modalities else (args.modalities or ()))
    if args.lrm_views < 1:
        raise ValueError("--lrm-views must be positive")
    if "t5_embedding" in modalities and not args.caption.strip():
        raise ValueError("--caption is required when generating t5_embedding")
    mesh = args.mesh.expanduser().resolve()
    if not mesh.is_file():
        raise FileNotFoundError(f"mesh does not exist: {mesh}")
    if args.n_views < 1:
        raise ValueError("--n-views must be positive")
    if args.folder.strip() == "" or "/" in args.folder:
        raise ValueError("--folder must be a single non-empty path component")

    metadata = _metadata(args.metadata_file)

    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mesh": str(mesh),
                    "out": str(out),
                    "n_views": args.n_views,
                    "resolution": args.resolution,
                    "cam_sample_mode": args.cam_sample_mode,
                    "rgb_only": args.rgb_only,
                    "modalities": modalities,
                },
                indent=2,
            )
        )
        return 0

    from omnidimm.data.labelling import renders
    import torch

    rendered = renders.render_views(
        mesh,
        out,
        n_views=args.n_views,
        resolution=args.resolution,
        rgb_only=args.rgb_only,
        binary=args.blender_render,
        cam_sample_mode=args.cam_sample_mode,
        seed=args.seed,
    )
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    from omnidimm.data.raw_modalities import generate_raw_modalities

    raw_modalities = (
        generate_raw_modalities(
            mesh,
            out,
            rendered,
            uid=args.uid or mesh.stem,
            folder=args.folder,
            caption=args.caption,
            metadata=metadata,
            modalities=modalities,
            device=device,
            blender=args.blender,
            lrm_views=args.lrm_views,
            t5_model_name=args.t5_model_name,
            t5_dtype=args.t5_dtype,
            t5_max_length=args.t5_max_length,
        )
        if modalities
        else {}
    )
    manifest = _manifest(rendered, args, mesh, out, raw_modalities, metadata)
    manifest_path = out / args.manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(rendered.views)} views and {manifest_path}")
    return 0


def _metadata(path: Path | None) -> dict[str, str]:
    """Read optional annotation fields used by the text modalities."""
    if path is None:
        return {}
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"metadata file must contain a JSON object: {path}")
    fields = payload.get("marvel_fields", payload)
    if not isinstance(fields, dict):
        raise ValueError("metadata.marvel_fields must be a JSON object")
    return {str(key): str(value) for key, value in fields.items()}


if __name__ == "__main__":
    raise SystemExit(main())
