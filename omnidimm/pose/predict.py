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
"""Align an unposed object image and estimate its camera for generation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
from loguru import logger

from . import flow, nets, warp

# DINOv2 backbone and pooled feature-grid settings.
DINO_MODEL = "facebook/dinov2-base"
DINO_INPUT_SIZE = 448
DINO_GRID = 8

# Default flow sampler settings.
FLOW_STEPS = 50
ROLL_SAMPLES = 16


def rgb_on_white(rgba: np.ndarray) -> np.ndarray:
    """Composite an RGBA image onto a white background."""
    rgb = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    return (rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)


def _load_checkpoint(path: str, device: str) -> dict:
    checkpoint = torch.load(path, map_location=str(device), weights_only=False)
    if "n_bins" in (checkpoint.get("cfg") or {}):
        raise ValueError(
            f"{path} is a categorical-density un-roll checkpoint, i.e. pipeline FINAL's stage 2. "
            f"This package ships pipeline A only — see README_GENERATION.md."
        )
    return checkpoint


def _load_weights(model: torch.nn.Module, checkpoint: dict, path: str) -> None:
    """Load checkpoint weights and validate the model shapes."""
    stored = {key.removeprefix("module."): value for key, value in checkpoint["model"].items()}
    live = model.state_dict()
    mismatched = {k: (tuple(v.shape), tuple(live[k].shape)) for k, v in stored.items()
                  if k in live and tuple(v.shape) != tuple(live[k].shape)}
    if mismatched:
        name, (stored_shape, live_shape) = next(iter(mismatched.items()))
        raise RuntimeError(
            f"{path}: {len(mismatched)} tensors are the wrong shape, e.g. {name} {stored_shape} in "
            f"the checkpoint against {live_shape} in the model. A feature-dim mismatch means the "
            f"wrong backbone — pipeline A is {DINO_MODEL} at grid {DINO_GRID}."
        )
    missing = sorted(key for key in live if key not in stored)
    if missing:
        raise RuntimeError(
            f"{path}: {len(missing)} weights are absent from the checkpoint, e.g. {missing[:3]}. "
            f"This checkpoint was trained with a different architecture than pipeline A's."
        )
    model.load_state_dict(stored, strict=False)              # buffers include whitening stats
    if checkpoint.get("ema"):
        model.load_state_dict(checkpoint["ema"], strict=False)   # use EMA weights when present
    model.eval()


def _medoid(degs: torch.Tensor, tol: float = 15.0):
    """Return the angle medoid and the fraction of samples within tol."""
    distance = flow.circular_error_deg(degs[:, None], degs[None, :]).abs()
    i = int(distance.sum(dim=1).argmin())
    return float(degs[i]), float((distance[i] < tol).float().mean())


class _FlowStage:
    """Load and sample one flow stage."""

    def __init__(self, ckpt_path: str, encoder: nets.DinoEncoder, target_kind: str, *,
                 device: str, steps: int, num_samples: int) -> None:
        checkpoint = _load_checkpoint(ckpt_path, device)
        cfg = checkpoint["cfg"]
        if cfg.get("input_kind") != "dino" or cfg.get("target_kind") != target_kind:
            raise ValueError(
                f"{ckpt_path} is a {cfg.get('input_kind')}->{cfg.get('target_kind')} model; this "
                f"stage needs dino->{target_kind}"
            )
        self.dim = flow.target_dim(target_kind)
        self.model = nets.PoseFlowModel(
            self.dim, encoder.feat_dim, encoder.grid_len,
            d_model=cfg["model"]["d_model"], cond_depth=cfg["model"]["cond_depth"],
            net_depth=cfg["model"]["net_depth"], nheads=cfg["model"]["nheads"],
        ).to(device)
        _load_weights(self.model, checkpoint, ckpt_path)
        self.encoder, self.device = encoder, str(device)
        self.steps, self.num_samples = steps, num_samples

    def _samples(self, images_uint8: np.ndarray, seed: int) -> torch.Tensor:
        images = torch.from_numpy(np.ascontiguousarray(images_uint8)).to(torch.uint8)
        cls, grid = self.encoder(images)
        batch = {"dino_cls": cls.to(self.device), "dino_grid": grid.to(self.device)}
        torch.manual_seed(seed)                              # deterministic initial noise
        return flow.sample(self.model, batch, self.dim, steps=self.steps,
                           num_samples=self.num_samples)


class PosePredictor(_FlowStage):
    """Predict camera directions from upright images."""

    def __init__(self, ckpt_path: str, encoder: nets.DinoEncoder, *, device: str = "cuda",
                 steps: int = FLOW_STEPS) -> None:
        super().__init__(ckpt_path, encoder, "position", device=device, steps=steps, num_samples=1)

    def direction(self, images_uint8: np.ndarray, seed: int = 0) -> np.ndarray:
        """`(N,H,W,3)` uint8 RGB on white -> `(N,3)` unit directions to the camera."""
        return flow.decode_direction(self._samples(images_uint8, seed)[:, 0]).float().cpu().numpy()


class RollPredictor(_FlowStage):
    """Predict the rotation that makes an object image upright."""

    def __init__(self, ckpt_path: str, encoder: nets.DinoEncoder, *, device: str = "cuda",
                 steps: int = FLOW_STEPS, num_samples: int = ROLL_SAMPLES) -> None:
        super().__init__(ckpt_path, encoder, "roll", device=device, steps=steps,
                         num_samples=num_samples)

    def roll(self, images_uint8: np.ndarray, seed: int = 0):
        """Return the medoid roll, mode fraction, and sampled angles."""
        degs = flow.decode_roll_deg(self._samples(images_uint8, seed)).float().cpu()
        rolls = np.empty(degs.shape[0], np.float32)
        fracs = np.empty(degs.shape[0], np.float32)
        for i in range(degs.shape[0]):
            rolls[i], fracs[i] = _medoid(degs[i])
        return rolls, fracs, degs.numpy()


class UnNormPredictor:
    """Predict scale and translation back to the render frame."""

    def __init__(self, ckpt_path: str, encoder: nets.DinoEncoder, *,
                 device: str = "cuda") -> None:
        checkpoint = _load_checkpoint(ckpt_path, device)
        cfg = checkpoint["cfg"]
        if cfg.get("input_kind") != "dino":
            raise ValueError(f"{ckpt_path} reads {cfg.get('input_kind')!r}, not dino features")
        for flag in ("use_pose", "dense_head"):
            if cfg["model"].get(flag):
                raise ValueError(
                    f"{ckpt_path} was trained with model.{flag}=true. That is a different head "
                    f"module than pipeline A's, so it would load nothing at all."
                )
        self.model = nets.UnNormRegressor(
            encoder.feat_dim, encoder.grid_len, d_model=cfg["model"]["d_model"],
            cond_depth=cfg["model"]["cond_depth"], nheads=cfg["model"]["nheads"],
            head_hidden=cfg["model"].get("head_hidden", 512), cols=cfg.get("target_cols"),
        ).to(device)
        _load_weights(self.model, checkpoint, ckpt_path)
        self.encoder, self.device = encoder, str(device)
        logger.info(f"UnNormPredictor: predicts "
                    f"{[nets.UNNORM_COLS[i] for i in self.model.cols]}")

    @torch.no_grad()
    def params(self, images_uint8: np.ndarray) -> np.ndarray:
        """`(N,H,W,3)` uint8 upright RGB on white -> `(N,4)` `[rot_deg, log_inv_scale, dx, dy]`."""
        images = torch.from_numpy(np.ascontiguousarray(images_uint8)).to(torch.uint8)
        cls, grid = self.encoder(images)
        batch = {"dino_cls": cls.to(self.device), "dino_grid": grid.to(self.device)}
        return self.model.predict(batch).float().cpu().numpy()


@dataclass(frozen=True)
class Prediction:
    """Aligned render, camera direction, and image alignment parameters."""

    # Recovered RGB render for downstream tokenization.
    render: np.ndarray
    # Unit direction from the object to the camera.
    direction: np.ndarray
    # RGBA image after roll normalization.
    upright: np.ndarray
    roll_deg: float
    roll_mode_frac: float
    # [rot_deg, log_inv_scale, dx, dy].
    unnorm_params: np.ndarray
    affine: dict
    # Pixels covered by the affine warp, before background compositing.
    coverage: Optional[np.ndarray] = None
    # Roll predicted by stage 2 before an optional override.
    roll_predicted_deg: Optional[float] = None

    @property
    def other_mode_roll_deg(self) -> float:
        """Return the half-turn alternative to the selected roll."""
        flipped = (self.roll_deg - 180.0) % 360.0
        return flipped - 360.0 if flipped > 180.0 else flipped

    def conditioning(self, side: Optional[int] = None) -> np.ndarray:
        """Return the recovered render at the size expected by the image tokenizer."""
        from PIL import Image

        if side is None:
            from ..generation.conditioning.rays import COSMOS_SOURCE_RENDER_SIZE

            side = int(COSMOS_SOURCE_RENDER_SIZE)
        side = int(side)
        picture = np.asarray(
            Image.fromarray(self.render).resize((side, side), Image.LANCZOS)
        ).copy()
        if self.coverage is None:
            return picture
        empty = np.asarray(Image.fromarray((self.coverage * 255).astype(np.uint8)).resize(
            (side, side), Image.NEAREST)) == 0
        picture[empty] = warp.render_background(side, side)[empty]
        return picture

    def cameras(self, n_views: int = 4):
        """Return the anchored camera rig for novel-view generation."""
        from ..generation.camera import Anchored

        return Anchored(centre=self.direction, n_views=n_views)


class ArbitraryImage:
    """Align object images and predict their camera poses."""

    def __init__(self, roll_ckpt: str, unnorm_ckpt: str, pose_ckpt: str, *,
                 device: str = "cuda") -> None:
        self.encoder = nets.DinoEncoder(DINO_MODEL, DINO_GRID, device, DINO_INPUT_SIZE)
        self.roll = RollPredictor(roll_ckpt, self.encoder, device=device)
        self.unnorm = UnNormPredictor(unnorm_ckpt, self.encoder, device=device)
        self.pose = PosePredictor(pose_ckpt, self.encoder, device=device)
        self._cache: Dict[tuple, Prediction] = {}

    @classmethod
    def load(cls, cache: Optional[str] = None, *, device: str = "cuda") -> "ArbitraryImage":
        """Load the three pinned pipeline-A checkpoints."""
        from .. import assets

        paths = assets.pose_checkpoints(cache)
        return cls(paths["roll"], paths["unnorm"], paths["pose"], device=device)

    def run(self, image_rgba: np.ndarray, seed: int = 0,
            roll_deg: Optional[float] = None) -> Prediction:
        """Align a normalized (H, W, 4) uint8 image and estimate its camera pose."""
        key = self._key(image_rgba, seed, roll_deg)
        if key not in self._cache:
            self._cache[key] = self._run(image_rgba, seed, roll_deg)
        return self._cache[key]

    def camera(self, image_rgba: np.ndarray, view: int = 0, seed: int = 0,
               roll_deg: Optional[float] = None):
        """Return a lazily resolved camera spec for this image."""
        from ..generation.camera import Predicted

        return Predicted(predict=lambda image: self.run(image, seed, roll_deg).direction,
                         image=image_rgba, view=view)

    @staticmethod
    def _key(image_rgba: np.ndarray, seed: int, roll_deg: Optional[float] = None) -> tuple:
        """Build a cache key from image content and seed."""
        digest = hashlib.blake2b(np.ascontiguousarray(image_rgba).tobytes(), digest_size=16)
        return image_rgba.shape, digest.digest(), seed, roll_deg

    def _run(self, image_rgba: np.ndarray, seed: int,
             roll_deg: Optional[float] = None) -> Prediction:
        if image_rgba.ndim != 3 or image_rgba.shape[-1] != 4:
            raise ValueError(f"expected an (H,W,4) uint8 RGBA input, got {image_rgba.shape}")
        height, width = image_rgba.shape[:2]

        rolls, fracs, _samples = self.roll.roll(rgb_on_white(image_rgba)[None], seed=seed)
        predicted_deg = float(rolls[0])
        used_deg = predicted_deg if roll_deg is None else float(roll_deg)
        upright, fwd = warp.unroll_renormalize(image_rgba, used_deg)
        params = self.unnorm.params(rgb_on_white(upright)[None])[0]

        # Compose stages 2 and 3 into one warp of the original image.
        affine = warp.compose_affine(fwd, warp.unnorm_params_to_affine(params, width, height))
        render, coverage = warp.apply_affine(
            image_rgba, affine, bg="render", return_coverage=True
        )

        # The pose model expects the upright view.
        direction = self.pose.direction(rgb_on_white(upright)[None], seed=seed)[0]
        return Prediction(render=render, direction=direction, upright=upright, roll_deg=used_deg,
                          roll_mode_frac=float(fracs[0]), unnorm_params=params, affine=affine,
                          coverage=coverage, roll_predicted_deg=predicted_deg)
