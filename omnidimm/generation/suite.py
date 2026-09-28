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
"""Load generation models and share their tokenizers."""

from __future__ import annotations

import os
import socket
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple, Union

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from ..utils.distributed import init_distributed_mode
from ..utils.hydra import register_custom_resolvers

from ..model.checkpoint import load_fm_checkpoint
from ..model.sampler import GenerationSampler
from .conditioning.build import Builder
from .plan import Capability
from .tokenizers import TokenizerPool

#: Where `generation.yaml` and the training configs live.
CONF_DIR = Path(os.environ.get("OMNIDIMM_CONF_DIR") or Path(__file__).resolve().parents[1] / "conf")

#: What each configured finetune emits, and whether it may be chained through.
SHIPPED: Dict[str, Dict[str, Any]] = {
    "a2a": {"finetuned_for": None, "feed_back": True},
    "sr": {
        "finetuned_for": frozenset({"image_cosmos_448"}),
        # Never chain through the SR head; it would move the geometry it is meant to upsample.
        "feed_back": False,
    },
}


# --------------------------------------------------------------------------- environment

def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def configure_single_process_env(master_port: Optional[Union[int, str]] = None) -> None:
    """Set the env vars `torch.distributed` and the Hydra interpolations expect."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = str(master_port if master_port is not None else _free_port())
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    # Several save_tokens configs interpolate ${oc.env:SCRATCH}.
    os.environ.setdefault("SCRATCH", os.environ.get("OMNIDIMM_SCRATCH", "./data/scratch"))
    # The protobuf C++ runtime intermittently fails to load on the pod image.
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_grad_enabled(False)


def compose_cfg(
    config_name: str = "generation",
    overrides: Iterable[str] = (),
    config_dir: Optional[Union[str, Path]] = None,
) -> DictConfig:
    """Compose a generation config with the custom Hydra resolvers."""
    register_custom_resolvers()
    GlobalHydra.instance().clear()
    initialize_config_dir(version_base=None, config_dir=str(config_dir or CONF_DIR))
    return compose(config_name=config_name, overrides=list(overrides))


def build_overrides(
    run_dir: Optional[Union[str, Path]] = None,
    model_pth: Optional[str] = None,
    dataset_root: Optional[str] = None,
    device: Optional[str] = None,
    training_config: Optional[str] = None,
    root: Optional[str] = None,
    extras: Iterable[str] = (),
) -> List[str]:
    """Build generation overrides for asset paths and runtime settings."""
    out: List[str] = []
    if training_config is not None:
        out.append(f"training_config={training_config}")
    if run_dir is not None:
        out.append(f"run_dir={run_dir}")
    if device is not None:
        out.append(f"device={device}")
    if dataset_root is not None:
        out.append(f"multimodal_dataset.multimodal_dataset_root={dataset_root}")
    if model_pth is not None:
        out.append(f"model_pth={model_pth}")
    if root is not None:
        out.append(f"root={root}")
        out.append(f"trellis_root={root}")
    out.extend(extras)
    return out


def load_model(cfg: DictConfig, device: Optional[Union[str, torch.device]] = None) -> Tuple[Any, torch.nn.Module, torch.device]:
    """`(text_tokenizer, model, device)` from a composed cfg, checkpoint loaded."""
    init_distributed_mode(cfg.distributed)
    device = torch.device(device or cfg.device)

    logger.info("Instantiating text tokenizer...")
    text_tokenizer = instantiate(cfg.fourm_text_tokenizer)

    logger.info(f"Instantiating model on {device}...")
    model = instantiate(cfg.model).eval().to(device)

    path = Path(str(cfg.model_pth))
    if not path.is_file():
        raise FileNotFoundError(f"model checkpoint does not exist: {path}")
    logger.info(f"Loading checkpoint {path}...")
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    failed = load_fm_checkpoint(model, ckpt)
    logger.success(f"model loaded ({path})")
    if failed.missing_keys:
        logger.warning(f"  missing keys: {len(failed.missing_keys)} (first 5: {failed.missing_keys[:5]})")
    if failed.unexpected_keys:
        logger.warning(f"  unexpected keys: {len(failed.unexpected_keys)} (first 5: {failed.unexpected_keys[:5]})")
    del ckpt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return text_tokenizer, model, device


# --------------------------------------------------------------------------- the suite

@dataclass
class Model:
    """One loaded checkpoint, its sampler, and what it may be asked for."""

    name: str
    model: torch.nn.Module
    sampler: GenerationSampler
    cfg: DictConfig
    #: Where this model's detokenizers write artifacts.
    temp_folder: str
    finetuned_for: Optional[FrozenSet[str]] = None
    feed_back: bool = True

    def capability(self) -> Capability:
        return Capability(
            name=self.name,
            out_domains=frozenset(str(d) for d in self.cfg.out_domains),
            finetuned_for=self.finetuned_for,
            feed_back=self.feed_back,
        )


class ModelSuite:
    """Named models over one shared tokenizer pool, plus the fallback for unrouted steps."""

    def __init__(
        self,
        models: Mapping[str, Model],
        default: str,
        cfg: DictConfig,
        pool: TokenizerPool,
        text_tokenizer: Any,
        device: torch.device,
    ) -> None:
        if default not in models:
            raise KeyError(f"default {default!r} is not one of {sorted(models)}")
        self.models: Dict[str, Model] = dict(models)
        self.default = default
        self.cfg = cfg
        self.pool = pool
        self.text_tokenizer = text_tokenizer
        self.device = device
        self.conditions = Builder(cfg, pool, device, text_tokenizer.eos_id)
        # Registered here rather than left to the caller.
        from ..data.labelling import register_all

        register_all(self.conditions)

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(
        cls,
        checkpoints: Mapping[str, Union[str, Path]],
        *,
        default: Optional[str] = None,
        run_dir: Union[str, Path],
        root: str,
        training_config: str = "a2a_1B",
        dataset_root: Optional[str] = None,
        device: Optional[str] = None,
        overrides: Iterable[str] = (),
        catalogue: Mapping[str, Mapping[str, Any]] = SHIPPED,
        config_name: str = "generation",
        master_port: Optional[Union[int, str]] = None,
    ) -> "ModelSuite":
        """Load every named checkpoint into one suite."""
        unknown = sorted(set(checkpoints) - set(catalogue))
        if unknown:
            raise KeyError(
                f"no capability entry for {unknown}; known: {sorted(catalogue)}. Add one to "
                f"`SHIPPED` (and say whether it may be chained through)."
            )
        if not checkpoints:
            raise ValueError("no checkpoints given")
        for name, path in checkpoints.items():
            if not Path(path).is_file():
                raise FileNotFoundError(f"checkpoint for {name!r} not found: {path}")

        default = default or next(iter(checkpoints))
        configure_single_process_env(master_port)
        cfg = compose_cfg(
            config_name=config_name,
            overrides=build_overrides(
                run_dir=run_dir,
                model_pth=str(checkpoints[default]),
                dataset_root=dataset_root,
                device=device,
                training_config=training_config,
                root=root,
                extras=overrides,
            ),
        )
        text_tokenizer, first_model, resolved_device = load_model(cfg)

        models: Dict[str, Model] = {}
        for name, path in checkpoints.items():
            temp_folder = str(run_dir) if name == default else f"{run_dir}_{name}"
            os.makedirs(temp_folder, exist_ok=True)
            if name == default:
                model = first_model
            else:
                # Reuse the composed cfg but load these weights.
                model = instantiate(cfg.model).eval().to(resolved_device)
                ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
                failed = load_fm_checkpoint(model, ckpt)
                logger.success(f"model {name!r} loaded ({path})")
                if failed.missing_keys:
                    logger.warning(f"  {name}: missing keys {len(failed.missing_keys)}")
                del ckpt
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            entry = catalogue[name]
            models[name] = Model(
                name=name,
                model=model,
                sampler=GenerationSampler(model),
                cfg=cfg,
                temp_folder=temp_folder,
                finetuned_for=entry["finetuned_for"],
                feed_back=entry["feed_back"],
            )

        pool = TokenizerPool(
            cfg=cfg,
            device=resolved_device,
            temp_folder=str(run_dir),
            text_tokenizer=text_tokenizer,
        )
        return cls(models, default, cfg, pool, text_tokenizer, resolved_device)

    # ------------------------------------------------------------------ access

    def __getitem__(self, name: str) -> Model:
        return self.models[name]

    def __contains__(self, name: str) -> bool:
        return name in self.models

    def names(self) -> Tuple[str, ...]:
        return tuple(sorted(self.models))

    def capabilities(self) -> Dict[str, Capability]:
        return {name: model.capability() for name, model in self.models.items()}

    @property
    def modality_info(self) -> Mapping[str, Any]:
        return self.cfg.modality_info
