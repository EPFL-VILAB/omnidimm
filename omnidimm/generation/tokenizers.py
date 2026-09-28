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
"""Per-modality tokenizers, detokenizers and datasets, built on first use and evictable."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional

import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from ..utils.env import env_flag
from ..core.modalities import COSMOS_DATASETS, cosmos_dataset_class, ray_dataset_class
from ..tokenizers import hub

#: Modalities whose tokenizer is a bare quantizer that must report `is_loaded`.
_QUANTIZER_MODALITIES = frozenset({"ulip", "trellis"})



class LazyDict:
    """Dict-like proxy that builds each entry on first access, keeping at most `max_resident`."""

    def __init__(
        self,
        factory: Callable[[str], Any],
        name: str = "lazy",
        max_resident: Optional[int] = None,
        on_evict: Optional[Callable[[List[str]], None]] = None,
    ) -> None:
        self._factory = factory
        self._cache: Dict[str, Any] = {}
        self._name = name
        #: Settable later, e.g. `pool.tokenizers.max_resident = 2`.
        self.max_resident = max_resident
        #: Called on automatic eviction only, not on an explicit `__delitem__`.
        self._on_evict = on_evict

    def __getitem__(self, key: str) -> Any:
        if key in self._cache:
            self._touch(key)
            return self._cache[key]
        logger.info(f"[{self._name}] building {key!r}")
        # Cache only on success, so a failed build leaves nothing half-loaded behind.
        value = self._factory(key)
        self._cache[key] = value
        self._evict_to_fit()
        return value

    def __delitem__(self, key: str) -> bool:
        """Release a cached entry and return whether it was present."""
        if key not in self._cache:
            return False
        logger.info(f"[{self._name}] releasing {key!r}")
        # Not bound to a local: that would keep a multi-GB tokenizer alive for the rest of the frame.
        self._cache.pop(key)
        return True

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except Exception:  # noqa: BLE001 — "is there one?" must not raise
            return default

    def __contains__(self, key: str) -> bool:
        return key in self._cache

    def loaded(self) -> List[str]:
        return sorted(self._cache)

    # ------------------------------------------------------------------ recency and eviction

    def _touch(self, key: str) -> None:
        """Move `key` to the recent end; insertion order is the LRU order."""
        self._cache[key] = self._cache.pop(key)

    def _evict_to_fit(self) -> List[str]:
        """Drop least-recently-used entries until the cache fits `max_resident`."""
        if self.max_resident is None:
            return []
        evicted: List[str] = []
        while len(self._cache) > max(self.max_resident, 0):
            oldest = next(iter(self._cache))
            self.__delitem__(oldest)
            evicted.append(oldest)
        if evicted and self._on_evict is not None:
            self._on_evict(evicted)
        return evicted


class TokenizerPool:
    """Per-modality tokenizers, detokenizers and source datasets for one generation config."""

    def __init__(
        self,
        cfg: DictConfig,
        device: torch.device,
        temp_folder: str,
        text_tokenizer: Any,
        progress: Optional[Callable[[str], None]] = None,
        max_resident: Optional[int] = None,
    ) -> None:
        # Fetch the checkpoints the tokenizer configs point at, before anything reads those paths.
        from ..tokenizers.hf_assets import maybe_fetch_tokenizer_suite
        maybe_fetch_tokenizer_suite(cfg.get("root") or os.environ.get("OMNIDIMM_ROOT", "./data"))

        self.cfg = cfg
        self.device = device
        self.temp_folder = temp_folder
        self.text_tokenizer = text_tokenizer
        self._progress = progress

        #: Whether trellis decodes through the diffusion decoder rather than the plain one.
        self.use_diffusion_decoder = bool(cfg.get("use_diffusion_decoder", False))

        self.tokenizers = LazyDict(
            self._build_tokenizer,
            name="tokenizers",
            max_resident=max_resident,
            on_evict=self._reclaim_after_evict,
        )
        self.datasets = LazyDict(
            self._build_dataset,
            name="datasets",
            max_resident=max_resident,
            on_evict=self._reclaim_after_evict,
        )

    # ------------------------------------------------------------------ lifecycle

    def resident(self) -> Dict[str, List[str]]:
        """What is loaded right now, per cache."""
        return {"tokenizers": self.tokenizers.loaded(), "datasets": self.datasets.loaded()}

    def release(self, modality: str) -> List[str]:
        """Drop a modality from both caches; returns the caches it was actually in."""
        released = [
            name
            for name, cache in (("tokenizers", self.tokenizers), ("datasets", self.datasets))
            if cache.__delitem__(modality)
        ]
        self._reclaim()
        return released

    @contextmanager
    def borrow(self, modality: str) -> Iterator[Any]:
        """The modality's tokenizer, released afterwards only if this borrow is what loaded it."""
        had_tokenizer = modality in self.tokenizers
        had_dataset = modality in self.datasets
        try:
            yield self.tokenizers[modality]
        finally:
            dropped = False
            if not had_tokenizer:
                dropped = self.tokenizers.__delitem__(modality) or dropped
            if not had_dataset:
                dropped = self.datasets.__delitem__(modality) or dropped
            if dropped:
                self._reclaim()

    def _reclaim(self) -> None:
        """Collect unused objects and release cached GPU memory."""
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _reclaim_after_evict(self, evicted: List[str]) -> None:
        logger.info(f"[pool] evicted {evicted} to stay within max_resident")
        self._reclaim()

    # ------------------------------------------------------------------ progress

    def emit(self, message: str) -> None:
        if self._progress is None:
            return
        try:
            self._progress(message)
        except Exception:  # noqa: BLE001 — never let a status callback break inference
            pass

    # ------------------------------------------------------------------ config composition

    def modality_cfg(self, modality: str) -> DictConfig:
        """Compose `save_tokens_config` for one modality. Hydra must already be initialised."""
        from hydra import compose

        extra: List[str] = []
        if modality == "triplane":
            # The VQVAE alone decodes to the plane image; only video and meshes need LRM.
            if not env_flag("OMNIDIMM_TRIPLANE_IMAGE_ONLY"):
                extra = ["model.force_load_lrm=true"]
        elif modality == "mask":
            extra = [f"pretrained_model_path={self.cfg.root}/tokenizer_checkpoints/mask/checkpoint/last.pth"]
        elif modality in ("normals_v2@224", "normals_v2"):
            # One checkpoint covers both resolutions.
            extra = [f"pretrained_model_path={self.cfg.root}/tokenizer_checkpoints/normals_v2/checkpoints/last.pth"]
        elif modality == "trellis":
            if self.use_diffusion_decoder:
                extra = ["model.load_diffusion_decoder=true"]
        elif modality == "ulip":
            # Serve cached features, so only callers tokenizing a raw point cloud need the encoder.
            extra = [
                "train_dataset.return_ulip_features=true",
                "test_dataset.return_ulip_features=true",
            ]
            if not env_flag("OMNIDIMM_ULIP_LOAD_ENCODER", default="1"):
                extra.append("model.load_ulip_model=false")

        overrides = [
            f"tokenization={self.cfg.mod_toks[modality]}",
            f"root={self.cfg.root}",
            f"trellis_root={self.cfg.get('trellis_root', self.cfg.root)}",
            f"run_dir={self.cfg.run_dir}",
        ]
        if hasattr(self.cfg, "mod_models") and self.cfg.mod_models.get(modality) is not None:
            overrides.append(f"model={self.cfg.mod_models[modality]}")
        return compose(config_name="save_tokens_config", overrides=overrides + extra)

    # ------------------------------------------------------------------ tokenizers

    def _build_tokenizer(self, modality: str) -> Any:
        self.emit(f"Loading tokenizer for {modality}...")
        if self.cfg.modality_info[modality].type in ("seq_text", "pose"):
            return self.text_tokenizer
        if self.cfg.mod_toks.get(modality) is None:
            logger.warning(f"No tokenizer config for {modality}")
            return None

        modality_cfg = self.modality_cfg(modality)

        if modality in _QUANTIZER_MODALITIES:
            return hub.load_from_config(modality_cfg, self.device, modality)

        if modality in COSMOS_DATASETS:
            tokenizer = instantiate(modality_cfg.model)
            # The inner VQVAE/DiVAE codebooks need moving; the Cosmos JIT models self-manage.
            tokenizer = hub.to_device(tokenizer, self.device, modality)
            # These classes load a hub checkpoint in `__init__`, so a finetune has to go on top.
            pretrained = getattr(modality_cfg, "pretrained_model_path", None)
            if pretrained and os.path.isfile(str(pretrained)):
                self._apply_overlay(tokenizer, str(pretrained), modality)
            return tokenizer.eval() if hasattr(tokenizer, "eval") else tokenizer

        return hub.load_from_config(modality_cfg, self.device, modality)

    def _apply_overlay(self, tokenizer: Any, ckpt_path: str, modality: str) -> None:
        """Load a finetuned checkpoint, trying both nesting levels and keeping the better fit."""
        if not os.path.isfile(ckpt_path):
            self.emit(f"[overlay/{modality}] SKIP — file not found: {ckpt_path}")
            return
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001
            self.emit(f"[overlay/{modality}] LOAD-FAIL {type(exc).__name__}: {exc}")
            return
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        if not isinstance(state, dict):
            self.emit(f"[overlay/{modality}] BAD-LAYOUT type={type(state).__name__}")
            return
        state = {k.removeprefix("module."): v for k, v in state.items()}

        candidates: List[tuple] = []
        if hasattr(tokenizer, "load_state_dict"):
            candidates.append(("<outer>", tokenizer, state))
        for attr in ("vqvae_model", "divae_model"):
            inner = getattr(tokenizer, attr, None)
            if inner is not None and hasattr(inner, "load_state_dict"):
                stripped = {
                    k[len(attr) + 1:]: v for k, v in state.items() if k.startswith(attr + ".")
                }
                candidates.append((attr, inner, stripped or state))
        if not candidates:
            self.emit(f"[overlay/{modality}] NO-TARGET")
            return

        def mismatch(module: Any, candidate_state: dict) -> tuple:
            target_keys = set(module.state_dict())
            state_keys = set(candidate_state)
            return len(target_keys - state_keys), len(state_keys - target_keys), len(target_keys)

        best_label, best_module, best_state, best_score = None, None, None, None
        for label, module, candidate_state in candidates:
            missing, unexpected, n_target = mismatch(module, candidate_state)
            score = missing + unexpected
            if best_score is None or score < best_score:
                best_label, best_module, best_state, best_score = label, module, candidate_state, score
                best_counts = (missing, unexpected, n_target)

        try:
            best_module.load_state_dict(best_state, strict=False)
        except Exception as exc:  # noqa: BLE001
            self.emit(f"[overlay/{modality}] LOAD_STATE_DICT-FAIL {type(exc).__name__}: {str(exc)[:200]}")
            return
        missing, unexpected, n_target = best_counts
        self.emit(
            f"[overlay/{modality}] OK target={best_label} state_keys={len(best_state)} "
            f"target_keys={n_target} missing={missing} unexpected={unexpected}"
        )

    # ------------------------------------------------------------------ source datasets

    def _build_dataset(self, modality: str) -> Any:
        """The modality's test-split dataset instance. Reads the object subset, so avoid if possible."""
        modality_cfg = self.modality_cfg(modality)
        if modality == "triplane":
            OmegaConf.set_struct(modality_cfg, False)
            sub = modality_cfg.triplane if modality_cfg.from_triplanes else modality_cfg.images
            modality_cfg.test_dataset = OmegaConf.merge(modality_cfg.test_dataset, sub.test_dataset)
        return instantiate(modality_cfg.test_dataset, cfg=modality_cfg.test_dataset)

    def decode_context(self, modality: str, n_views: int = 1, use_diffusion_decoder: Optional[bool] = None):
        """The `decode.Context` for one modality."""
        from .decode import Context

        return Context(
            tokenizer=self.tokenizers[modality],
            device=self.device,
            temp_folder=self.temp_folder,
            modality_info=self.cfg.modality_info,
            n_views=n_views,
            image_dataset=cosmos_dataset_class(modality),
            text_tokenizer=self.text_tokenizer,
            use_diffusion_decoder=(
                self.use_diffusion_decoder if use_diffusion_decoder is None else use_diffusion_decoder
            ),
        )

    def dataset_for_rays(self, modality: str) -> Any:
        """Get the dataset class or instance that computes rays for this modality."""
        # Use the dataset class to compute rays without loading a dataset instance.
        if modality in ("raw_rgb", "raw_rgb_448"):
            from ..tokenizers.image.raw_rgb_data import RawRGBDataset

            return RawRGBDataset
        static = ray_dataset_class(modality)
        if static is not None:
            return static
        return self.datasets[modality]
