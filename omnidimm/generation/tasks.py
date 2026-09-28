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
"""Run generation tasks and export their results."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence

from . import export as export_mod
from . import presets
from ..core.address import Addr
from .spec import ChainSpec

# Annotation only: importing `Condition` pulls numpy, and the registry itself needs neither.
if TYPE_CHECKING:  # pragma: no cover
    from .conditioning.build import Condition

#: What `produce` writes its record to.
RECORD = "run.json"


@dataclass
class Product:
    """A generation result, its exported files, and any output limitations."""

    name: str
    out_dir: str
    spec: ChainSpec
    result: Any
    export: Any
    decomposition: Any = None
    record: Dict[str, Any] = field(default_factory=dict)

    @property
    def problems(self) -> List[Any]:
        return list(self.export.problems) if self.export is not None else []

    def describe(self) -> str:
        lines = [f"task {self.name!r} -> {self.out_dir}", self.result.plan.describe(self.spec)]
        if self.result.condition.entries:
            lines.append(self.result.condition.describe())
        if self.export is not None:
            lines.append(self.export.describe())
        if self.decomposition is not None:
            lines.append(f"parts: k={sorted(self.decomposition.parts)}")
        return "\n".join(lines)


def produce(
    name: str,
    spec: ChainSpec,
    suite: Any,
    condition: "Condition",
    out_dir: str,
    *,
    kinds: Sequence[str] = export_mod.DEFAULT_KINDS,
    seed: Optional[int] = None,
    cameras: Any = None,
    parts: bool = False,
    part_ks: Sequence[int] = (),
    strict: bool = False,
    log: Callable[[str], None] = print,
    **run_kwargs: Any,
) -> Product:
    """Run `spec`, export it, and write `run.json`. The whole task in one call."""
    from .chain import run as run_mod

    unavailable, status = export_mod.check(kinds)
    if unavailable:
        message = f"{list(unavailable)} cannot be produced at full quality:\n{status.explain()}"
        if strict:
            raise RuntimeError(f"strict: {message}")
        log(f"! {message}")

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)

    result = run_mod.run(
        spec, suite, condition, cameras,
        seed=seed,
        detokenize=True,
        strict=strict,
        log=log,
        **run_kwargs,
    )
    exported = export_mod.export(
        result, out_dir, kinds, key=name, strict=strict, log=log,
        # `inputs` needs the previewer too, not just the `preview` kind.
        preview=previewer(suite) if {"preview", "inputs"} & set(kinds) else None,
    )

    decomposition = None
    if parts:
        decomposition = _decompose(result, out_dir, part_ks, log=log)

    product = Product(
        name=name, out_dir=out_dir, spec=spec, result=result, export=exported,
        decomposition=decomposition,
    )
    product.record = _record(product, spec, seed, kinds)
    (directory / RECORD).write_text(
        json.dumps(product.record, indent=2, default=str), encoding="utf-8",
    )
    log(f"wrote {directory / RECORD}")
    return product


def _decompose(result: Any, out_dir: str, part_ks: Sequence[int], log: Callable[[str], None]) -> Any:
    from . import parts as parts_mod

    planes = parts_mod.planes_from(result)
    mesh = parts_mod.mesh_from(result)
    if planes is None or mesh is None:
        missing = "partfield" if planes is None else "a geometry target (mesh_cube3d / sdf_64 / ...)"
        raise ValueError(
            f"parts=True but this chain produced no {missing}. Part decomposition projects the "
            f"partfield feature field onto a mesh, so it needs both in the same chain."
        )
    log("clustering partfield features into parts...")
    decomposition = parts_mod.decompose(
        planes, mesh, ks=tuple(part_ks) if part_ks else parts_mod.DEFAULT_KS,
    )
    decomposition.write(out_dir)
    return decomposition


def previewer(suite: Any) -> Callable[[str, Any], Any]:
    """Create a callback that previews a conditioning entry as an image or text."""
    from .export import preview as preview_mod
    from ..core.address import Addr
    from .decode import decode as decode_one

    def build(key: str, entry: Any) -> Any:
        addr = Addr.parse(key)
        if not isinstance(entry, dict) or "tensor" not in entry:
            return None
        views = entry.get("view_num")
        ctx = suite.pool.decode_context(
            addr.base, n_views=int(views.shape[-1]) if views is not None else 1,
        )
        decoded = decode_one(addr.base, entry, ctx)
        picture = preview_mod.thumbnail(decoded)
        if picture is not None:
            return picture
        # No picture, but a caption or a palette still has a viewable form — the text it decodes to.
        texts = [text.strip() for text in (decoded.texts or ()) if text.strip()]
        if texts:
            return "\n".join(texts)
        colours = list(decoded.colours or ())
        if colours:
            return " ".join("#%02X%02X%02X" % tuple(c) for c in colours[0])
        boxes = list(decoded.boxes or ())
        if boxes:
            return " ".join(f"{v:.3f}" for v in boxes[0])
        return None

    return build

def _record(product: Product, spec: ChainSpec, seed: Optional[int], kinds: Sequence[str]) -> Dict[str, Any]:
    """Everything needed to reproduce this, and nothing that needs a tensor to read."""
    result = product.result
    return {
        "task": product.name,
        "seed": seed,
        "kinds": list(kinds),
        "spec": [
            {
                "targets": [str(a) for a in step.targets],
                "model": step.model,
                "params": dict(step.params) if step.params else None,
                "drop": [str(a) for a in step.drop.resolve(spec.targets())] if step.drop else None,
                "guidance": str(step.guidance) if step.guidance else None,
            }
            for step in spec.steps
        ],
        "runs": [
            {
                "model": r.model,
                "steps": list(r.steps),
                # Record explicit drops separately from outputs removed after a model run.
                "evict_before": [str(a) for a in r.evict_before],
                "evict_after": [str(a) for a in r.evict_after],
            }
            for r in result.plan.runs
        ],
        "notes": list(result.plan.notes),
        "conditioning": dict(result.condition.provenance),
        "cameras": sorted(result.cameras.poses),
        "artifacts": [
            {"kind": a.kind, "addr": str(a.addr), "path": a.path,
             "degraded": a.degraded, "reason": a.reason}
            for a in product.export.artifacts
        ],
        "parts": sorted(product.decomposition.parts) if product.decomposition else None,
        "warnings": [str(a) for a in product.problems],
    }


# --------------------------------------------------------------------------- the CLI

#: Name -> the spec selected by the parsed CLI arguments.
def _tasks() -> Dict[str, Callable[[Any], ChainSpec]]:
    return {
        "any_to_any": lambda a: presets.any_to_any(
            [Addr.parse(m) for m in a.outputs], views=a.views,
        ),
        "novel_views": lambda a: presets.novel_views(
            Addr(a.row or "image_cosmos"), n_novel=a.n_novel,
        ),
        "gen_from_2d": lambda a: presets.gen_from_2d(
            row=Addr(a.row or "depth_cosmos"), n_novel=a.n_novel,
        ),
        "gen_from_3d": lambda a: presets.gen_from_3d(n_views=a.n_novel),
        "texturing": lambda a: presets.texturing(n_views=len(a.views)),
        "caption": lambda a: presets.caption(level=a.level),
        "retrieve": lambda a: presets.retrieve(a.retrieve_with, view=a.views[0]),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("task", choices=sorted(_tasks()))
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--model-pth", required=True, help="the a2a checkpoint")
    parser.add_argument("--sr-pth", default=None, help="the SR checkpoint; needed for --super-resolution")
    parser.add_argument(
        "--root",
        default=os.environ.get("OMNIDIMM_ROOT", "./data"),
        help="tokenizer/asset root",
    )
    parser.add_argument("--run-dir", default=None, help="hydra run dir (default: <out>/run)")
    parser.add_argument("--image", default=None, help="conditioning image")
    parser.add_argument("--image-into", default="image_cosmos",
                        help="which modality --image conditions (see modalities."
                             "RAW_IMAGE_CONVENTIONS for what each expects the picture to look like)")
    parser.add_argument("--text", default=None, help="conditioning caption")
    parser.add_argument(
        "--text-into",
        choices=("marvel_text", "t5_embedding"),
        default="marvel_text",
        help="caption conditioning route; t5_embedding uses the input-only T5 encoder",
    )
    parser.add_argument("--bbox", type=float, nargs=6, default=None,
                        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                        help="conditioning 3D box, six floats in [-1, 1]. Goes through "
                             "`from_bbox`, which discretises it the way the model trained; passing "
                             "the raw floats as --text would condition on nothing.")
    parser.add_argument("--mesh", default=None, help="conditioning 3D asset (.glb / .npz)")
    parser.add_argument("--mesh-into", default="mesh_cube3d",
                        help="which modality --mesh is labelled into")
    parser.add_argument("--outputs", nargs="+", default=["image_cosmos", "trellis"],
                        help="any_to_any targets")
    parser.add_argument("--row", default=None, help="gen_from_2d row / novel_views modality")
    parser.add_argument("--views", type=int, nargs="+", default=[0],
                        help="which view indices the conditioning and SR apply to")
    parser.add_argument("--n-novel", type=int, default=3,
                        help="how many views the multi-view tasks generate")
    parser.add_argument("--level", type=int, default=0, help="text level for caption")
    parser.add_argument("--retrieve-with", default="ulip", choices=("ulip", "DINOv2-B14-global"),
                        help="which feature the `retrieve` task searches with")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kinds", nargs="+", default=list(export_mod.DEFAULT_KINDS))
    parser.add_argument("--parts", action="store_true", help="also run part decomposition")
    parser.add_argument("--strict", action="store_true",
                        help="refuse to run if any requested kind would be degraded")
    parser.add_argument("--super-resolution", action="store_true")
    args = parser.parse_args(argv)

    if not (args.image or args.text or args.mesh or args.bbox):
        parser.error("give at least one of --image / --text / --mesh / --bbox")
    if args.super_resolution and not args.sr_pth:
        parser.error("--super-resolution needs --sr-pth")

    from .suite import ModelSuite

    checkpoints = {"a2a": args.model_pth}
    if args.sr_pth:
        checkpoints["sr"] = args.sr_pth
    suite = ModelSuite.load(
        checkpoints,
        default="a2a",
        run_dir=args.run_dir or str(Path(args.out) / "run"),
        root=args.root,
    )

    spec = _tasks()[args.task](args)
    if args.super_resolution:
        spec = presets.with_super_resolution(spec, views=args.views)

    cameras = _cameras(args)
    product = produce(
        args.task, spec, suite, _condition(args, suite, cameras), args.out,
        cameras=cameras,
        kinds=args.kinds, seed=args.seed, parts=args.parts, strict=args.strict,
    )
    print(product.describe())
    return 1 if product.problems and args.strict else 0


def _cameras(args: Any) -> Any:
    """A ring covering every view the chain will touch."""
    from .camera import Rig

    return Rig(n_views=max(max(args.views) + 1, args.n_novel + 1))


def _condition(args: Any, suite: Any, cameras: Any) -> "Condition":
    """Build conditioning from the CLI flags. Several may be combined; overlapping ones raise."""
    from ..data import labelling as labellers

    builder = suite.conditions
    labellers.register_all(builder)

    built: List[Any] = []
    if args.image:
        built.append(builder.from_image(
            args.image, Addr(args.image_into, args.views[0]), cameras=cameras, source=args.image,
        ))
    if args.mesh:
        built.append(builder.from_raw(args.mesh, Addr(args.mesh_into), cameras=cameras))
    if args.text:
        if args.text_into == "t5_embedding":
            built.append(builder.from_text(Addr("t5_embedding"), args.text))
        else:
            built.append(builder.from_text(Addr.of("marvel_text", level=args.level), args.text))
    if args.bbox:
        built.append(builder.from_bbox(args.bbox))

    condition = built[0]
    for extra in built[1:]:
        condition = condition.merge(extra)
    return condition


if __name__ == "__main__":
    raise SystemExit(main())
