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
"""Load modality tokenizers and check their required assets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Repository containing tokenizer checkpoints and supporting assets.
SUITE_REPO = "EPFL-VILAB/OmniDiMM-tokenizers"

#: Env var holding an HF token, checked in this order before an anonymous request is attempted.
TOKEN_ENVS = ("OMNIDIMM_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


@dataclass(frozen=True)
class Asset:
    """An asset needed to load a modality tokenizer."""

    what: str
    #: `public-hub` (downloaded on first use), `suite` (our repo), `third-party`, `manual`, `none`.
    kind: str
    repo_id: Optional[str] = None
    #: Where it must end up, relative to `root`. `None` when the loader never touches a path.
    local: Optional[str] = None
    #: Env var that overrides the location, when there is one.
    env: Optional[str] = None
    #: What a user does when it is missing.
    how: str = ""
    #: True when the tokenizer still loads without it, at reduced quality or ability.
    optional: bool = False

    @property
    def automatic(self) -> bool:
        return self.kind in ("public-hub", "suite", "third-party", "none")


def _suite(what: str, local: str, optional: bool = False) -> Asset:
    return Asset(what, "suite", SUITE_REPO, local, "OMNIDIMM_TOKENIZERS_DIR",
                 f"needs {SUITE_REPO}; set one of {TOKEN_ENVS[0]}/HF_TOKEN to a token with access, "
                 f"or point OMNIDIMM_ROOT at a copy", optional)


def _public(what: str, repo_id: str) -> Asset:
    return Asset(what, "public-hub", repo_id, how="downloaded on first use; no token needed")


#: Nothing to fetch: these tokenize with the text tokenizer, which `ModelSuite` already loads.
_TEXT_ONLY = (Asset("the LLaMA text tokenizer", "none",
                    local="text_tokenizer_llama.json", env="OMNIDIMM_TEXT_TOKENIZER_PATH",
                    how="ships with the model checkpoints"),)

# Required assets for each modality.
REQUIREMENTS: Dict[str, Tuple[Asset, ...]] = {
    # --- public HF, downloaded by the tokenizer itself on first use ---------------------------
    "mask": (_public("the 4M mask VQVAE", "EPFL-VILAB/4M_tokenizers_sam-instance_1k_64"),
             _suite("our mask finetune; without it the public base is used",
                    "tokenizer_checkpoints/mask/checkpoint/last.pth", optional=True)),
    "canny_edges": (_public("the 4M edge DiVAE", "EPFL-VILAB/4M_tokenizers_edge_8k_224-512"),),
    "normals_v2@224": (
        _public("the 4M normal DiVAE", "EPFL-VILAB/4M_tokenizers_normal_8k_224-448"),
        _suite("our normals finetune; without it the public base is used",
               "tokenizer_checkpoints/normals_v2/checkpoints/last.pth", optional=True)),
    "CLIP-B16-224": (_public("the 4M CLIP feature codec",
                             "EPFL-VILAB/4M_tokenizers_CLIP-B16_8k_224-448"),),
    "DINOv2-B14-224": (_public("the 4M DINOv2 feature codec",
                               "EPFL-VILAB/4M_tokenizers_DINOv2-B14_8k_224-448"),),
    "DINOv2-B14-global": (_public("the 4M global DINOv2 codec",
                                  "EPFL-VILAB/4M_tokenizers_DINOv2-B14-global_8k_16_224"),
                          _suite("the FAISS retrieval index, which is how a feature is viewed",
                                 "tokenizer_checkpoints/retrieval", optional=True)),

    # --- third-party, self-downloading -------------------------------------------------------
    "image_cosmos": (_public("NVIDIA's Cosmos image tokenizer", "nvidia/Cosmos-Tokenizer-DI16x16"),),
    "image_cosmos_448": (_public("NVIDIA's Cosmos image tokenizer",
                                 "nvidia/Cosmos-Tokenizer-DI16x16"),),
    "depth_cosmos": (_public("NVIDIA's Cosmos image tokenizer",
                             "nvidia/Cosmos-Tokenizer-DI16x16"),),

    # --- our suite ---------------------------------------------------------------------------
    "sdf_64": (_suite("the SDF VQVAE", "tokenizer_checkpoints/sdf_64/checkpoint/model.safetensors"),),
    "voxel_grid_3dvqvae": (_suite("the voxel VQVAE",
                                  "tokenizer_checkpoints/voxel_grid/checkpoint/model.safetensors"),),
    "nerf_outputs": (_suite("the NeRF-grid VQVAE",
                            "tokenizer_checkpoints/nerf_outputs/checkpoint/model.safetensors"),),
    "mesh_cube3d": (_suite("the Cube3D shape tokenizer",
                           "tokenizer_checkpoints/mesh_cube3d/checkpoint/shape_tokenizer.safetensors"),),
    "partfield": (_suite("the PartField DiVAE",
                         "tokenizer_checkpoints/partfield/checkpoint/last.pth"),),
    "ulip": (_suite("our ULIP quantizer", "tokenizer_checkpoints/ulip/checkpoint/model.safetensors"),
             _suite("the FAISS retrieval index, which is how a feature is viewed",
                    "tokenizer_checkpoints/retrieval", optional=True),
             Asset("the ULIP-2 PointBERT backbone", "third-party",
                   local="ulip_checkpoints/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-"
                         "objaverse_shapenet-pretrained.pt",
                   env="OMNIDIMM_ULIP_CHECKPOINT",
                   how="fetched by `hf_assets.ensure_ulip_backbone`; without it only the quantizer "
                       "loads, which is enough to decode tokens but not to encode a point cloud",
                   optional=True)),
    "triplane": (_suite("the triplane VQVAE",
                        "tokenizer_checkpoints/triplane/checkpoint/model.safetensors"),
                 _suite("the LRM regressor, for images -> triplane; OMNIDIMM_TRIPLANE_IMAGE_ONLY=1 "
                        "skips it and decodes tokens with the VQVAE alone",
                        "tokenizer_checkpoints/lrm_model/checkpoint/model.safetensors",
                        optional=True)),
    "trellis": (_suite("our TRELLIS quantizer",
                       "tokenizer_checkpoints/trellis/trellis_tok_model_4k_cdbk16384.safetensors"),
                Asset("Microsoft's Gaussian-splat decoder", "third-party",
                      repo_id="microsoft/TRELLIS-image-large",
                      local="tokenizer_checkpoints/trellis/"
                            "slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors",
                      how="copied out of microsoft/TRELLIS-image-large into our layout by "
                          "`ensure_tokenizer_checkpoints`; public, no token needed"),
                _suite("the token-conditioned diffusion decoder, only with use_diffusion_decoder",
                       "tokenizer_checkpoints/trellis/diffusion", optional=True)),

    # --- no weights of their own --------------------------------------------------------------
    "marvel_text": _TEXT_ONLY,
    "bbox": _TEXT_ONLY,
    "palette": _TEXT_ONLY,
    "raw_rgb_448": (Asset("nothing — a patch layout, not a learned codec", "none"),),
}


class MissingTokenizerAsset(RuntimeError):
    """A required tokenizer asset is unavailable."""


def modalities() -> Tuple[str, ...]:
    """Every modality this loader knows how to load."""
    return tuple(sorted(REQUIREMENTS))


def requirements(modality: str) -> Tuple[Asset, ...]:
    """What `modality` needs before its tokenizer can load."""
    try:
        return REQUIREMENTS[modality]
    except KeyError:
        raise KeyError(
            f"{modality!r} has no tokenizer. Known: {', '.join(modalities())}"
        ) from None


def token(explicit: Optional[str] = None) -> Optional[str]:
    """An HF token from the argument or the environment, or `None` for an anonymous request."""
    if explicit:
        return explicit
    for name in TOKEN_ENVS:
        value = os.environ.get(name)
        if value:
            return value
    return None


def missing(modality: str, root: Optional[Path | str] = None) -> List[Asset]:
    """List required local assets missing under root without downloading."""
    base = Path(root or os.environ.get("OMNIDIMM_ROOT", "."))
    out = []
    for asset in requirements(modality):
        if asset.kind in ("public-hub", "none") or asset.local is None:
            continue
        if asset.env and os.environ.get(asset.env):
            continue
        if not (base / asset.local).exists():
            out.append(asset)
    return out


def _fetch(modality: str, root: Path, hf_token: Optional[str]) -> None:
    """Download suite checkpoints and any required ULIP backbone."""
    from . import hf_assets

    kinds = {a.kind for a in requirements(modality)}
    if "suite" in kinds:
        try:
            hf_assets.ensure_tokenizer_checkpoints(
                target_dir=root / "tokenizer_checkpoints", token=hf_token,
            )
        except Exception as exc:  # noqa: BLE001 — report at the point of use, with the instruction
            raise MissingTokenizerAsset(
                f"could not fetch {SUITE_REPO} for {modality!r}: {type(exc).__name__}: {exc}\n"
                + "\n".join(f"  - {a.what}: {a.how}" for a in requirements(modality)
                            if a.kind == "suite")
            ) from None
    if modality == "ulip":
        hf_assets.ensure_ulip_backbone(root=root)


def load_modality_tokenizer(
    modality: str,
    *,
    device: Any = None,
    root: Optional[Path | str] = None,
    run_dir: Optional[Path | str] = None,
    hf_token: Optional[str] = None,
    overrides: Sequence[str] = (),
    text_tokenizer: Any = None,
) -> Any:
    """Load a tokenizer and its assets, using text_tokenizer for text modalities."""
    assets = requirements(modality)
    if all(a.kind == "none" for a in assets):
        if text_tokenizer is None and modality != "raw_rgb_448":
            raise MissingTokenizerAsset(
                f"{modality!r} tokenizes with the LLaMA text tokenizer — pass text_tokenizer=..."
            )
        return text_tokenizer

    base = Path(root or os.environ.get("OMNIDIMM_ROOT", "."))
    _fetch(modality, base, token(hf_token))

    blocking = [a for a in missing(modality, base) if a.kind == "manual"]
    if blocking:
        raise MissingTokenizerAsset(
            f"{modality!r} cannot load:\n"
            + "\n".join(f"  - {a.what}: {a.how}" for a in blocking)
        )

    from . import hub
    cfg = compose_config(modality, root=base, run_dir=run_dir, overrides=overrides)
    return hub.load_from_config(cfg, device, modality)


def compose_config(
    modality: str,
    root: Optional[Path | str] = None,
    run_dir: Optional[Path | str] = None,
    overrides: Sequence[str] = (),
) -> Any:
    """Compose the packaged tokenizer config with the supplied paths and overrides."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    from ..utils.hydra import register_custom_resolvers

    register_custom_resolvers()
    conf_dir = str((Path(__file__).resolve().parents[1] / "conf"))
    generation = OmegaConf.load(os.path.join(conf_dir, "generation.yaml"))
    tok = generation.mod_toks.get(modality)
    if tok is None:
        raise KeyError(f"{modality!r} has no entry in generation.yaml's mod_toks")

    base = Path(root or os.environ.get("OMNIDIMM_ROOT", "."))
    args = [f"tokenization={tok}", f"root={base}", f"trellis_root={base}",
            f"run_dir={run_dir or base / 'run'}"]
    if generation.mod_models.get(modality) is not None:
        args.append(f"model={generation.mod_models[modality]}")
    args += list(overrides)

    if GlobalHydra.instance().is_initialized():
        return compose(config_name="save_tokens_config", overrides=args)
    with initialize_config_dir(config_dir=conf_dir, version_base=None):
        return compose(config_name="save_tokens_config", overrides=args)


def report(root: Optional[Path | str] = None) -> str:
    """A per-modality table of what is needed and what is already here."""
    base = Path(root or os.environ.get("OMNIDIMM_ROOT", "."))
    lines = [f"root={base}", ""]
    for modality in modalities():
        gaps = missing(modality, base)
        needed = [g for g in gaps if not g.optional]
        state = ("BLOCKED" if any(g.kind == "manual" for g in needed)
                 else "will download" if needed else "ready")
        lines.append(f"{modality:22s} {state}")
        for asset in requirements(modality):
            mark = "!" if asset in needed else ("?" if asset in gaps else "-")
            lines.append(f"    {mark} [{asset.kind}] {asset.what}")
            if asset in gaps and asset.how:
                lines.append(f"        {asset.how}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
