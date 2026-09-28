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
"""Convert samples, images, text, and raw assets into generation conditions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
from loguru import logger

from ...core.address import Addr
from ...core.modalities import (
    COSMOS_DATASETS,
    RAW_IMAGE_CONVENTIONS,
    can_be_pose_free,
    is_text_modality,
    is_view_dependent,
)
from ...data.t5_embedding import CaptionT5Encoder, DEFAULT_T5_MAX_LENGTH
from ...utils.images import read_image as _to_pil
from ...utils.tensors import to_device as _to_device
from ...utils.tensors import unwrap as _unwrap
from ..camera import Cameras, CameraSpec, camera_from_plucker
from ..camera import resolve as resolve_cameras
from . import entries, rays
from . import text as text_mod

# Feature modalities whose raw path is `image_to_feature_tensor`, not `image_to_tensor`.
_FEATURE_PREFIXES = ("DINOv2", "CLIP")


def _camera_from_rays(centers: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    """The camera an entry was rendered from, recovered from the entry's own rays."""
    if centers is None:
        return None
    return camera_from_plucker(centers[0].detach().cpu().numpy())


@dataclass
class Condition:
    """The chain's starting state, and a record of where it came from."""

    entries: Dict[str, Any] = field(default_factory=dict)
    cameras: Cameras = field(default_factory=lambda: Cameras(poses={}))
    # What produced each entry, in words.
    provenance: Dict[str, str] = field(default_factory=dict)
    # Original input for each entry.
    sources: Dict[str, Any] = field(default_factory=dict)

    def addrs(self) -> Tuple[Addr, ...]:
        """Get the entries as addresses"""
        return tuple(Addr.parse(key) for key in self.entries)

    def merge(self, other: "Condition") -> "Condition":
        """Combine two conditions."""
        # Make sure addresses are unique
        clash = sorted(set(self.entries) & set(other.entries))
        if clash:
            raise ValueError(f"conditions both provide {clash}: drop one")

        return Condition(
            entries={**self.entries, **other.entries},
            # Two inputs claiming one view index must agree about its camera.
            cameras=self.cameras.union(other.cameras),
            provenance={**self.provenance, **other.provenance},
            sources={**self.sources, **other.sources},
        )

    def describe(self) -> str:
        """String description of the condition"""
        lines = [f"condition: {len(self.entries)} entr{'y' if len(self.entries) == 1 else 'ies'}"]
        for key in sorted(self.entries):
            lines.append(f"  {key:28s} {self.provenance.get(key, '(no provenance recorded)')}")
        if self.cameras.poses:
            pose_free = sorted(self.cameras.poseless_views)
            lines.append(
                f"  cameras: {list(self.cameras.views())}"
                + (f"  POSE-FREE at {pose_free}" if pose_free else "")
            )
        return "\n".join(lines)


class Labeller(Protocol):
    """Convert a raw asset into tokens for one modality."""

    def label(self, source: Any, modality: str) -> Dict[str, Any]:
        """`source` (a path, mesh, point cloud, ...) -> a modality entry with `tensor` (+ `centers`)."""
        ...


class Builder:
    """Converts user-supplied inputs into a `Condition` for the model."""

    def __init__(self, cfg: Any, pool: Any, device: torch.device, eos_id: int) -> None:
        self.cfg = cfg
        self.pool = pool  # Collection of tokenizers and datasets, one per modality
        self.device = device
        self.eos_id = eos_id
        self.labellers: Dict[str, Labeller] = {}
        # Load T5 only when a caption embedding is requested.
        self._t5_encoder: Optional[CaptionT5Encoder] = None

    @property
    def modality_info(self) -> Mapping[str, Any]:
        return self.cfg.modality_info

    def register_labeller(self, modality: str, labeller: Labeller) -> None:
        self.labellers[modality] = labeller

    def set_t5_encoder(self, encoder: CaptionT5Encoder) -> None:
        """Install a shared caption encoder, normally from a raw-shard build."""
        self._t5_encoder = encoder

    def _caption_t5_encoder(self) -> CaptionT5Encoder:
        """Load the caption encoder on first use."""
        if self._t5_encoder is None:
            section = self.cfg.get("t5_encoder", {})
            self._t5_encoder = CaptionT5Encoder(
                self.device,
                model_name=section.get("model_name"),
                dtype=section.get("dtype"),
                max_length=int(
                    section.get(
                        "max_length",
                        self.modality_info["t5_embedding"].get(
                            "max_tokens", DEFAULT_T5_MAX_LENGTH
                        ),
                    )
                ),
                cache_dir=section.get("cache_dir"),
            )
        return self._t5_encoder

    def _key(self, addr: Addr) -> str:
        """The address 'token'"""
        addr.check_known(self.modality_info)
        view_dependent = is_view_dependent(addr.base, self.modality_info)

        if view_dependent and addr.view is None:
            raise ValueError(f"{addr.base} is view-dependent — give the address a view")

        if not view_dependent and addr.view is not None:
            raise ValueError(
                f"{addr.base} is a whole-object modality; it has no view {addr.view}. "
                f"Use Addr('{addr.base}')."
            )

        return addr.token()

    def _centers_for(self, modality: str, matrix: np.ndarray, camera_angle_x=None) -> torch.Tensor:
        """Get the rays for a view-dpendent modality"""
        if modality == "DINOv2-B14-global":
            # Global features have different rays, as they have no patches
            return rays.dino_global_centers(
                matrix,
                int(self.modality_info[modality].max_tokens),
                self.device,
            )
        return rays.make_rays(
            modality,
            matrix,
            self.modality_info,
            self.pool.dataset_for_rays(modality),
            self.device,
            camera_angle_x=camera_angle_x,
            flat=True,
        )

    ################ Inputs from different sources ################

    def from_sample(
        self,
        sample: Mapping[str, Any],
        addrs: Iterable[Addr],
        sources: Optional[Mapping[int, int]] = None,
    ) -> Condition:
        """Build the condition from a real shard sample, at as many views as you ask for."""

        out: Dict[str, Any] = {}
        provenance: Dict[str, str] = {}
        # The input cameras, recovered per slot from the entries' own rays as they are built.
        cameras = Cameras(poses={})
        addrs = list(addrs)
        sources = dict(sources or {})

        slots = {a.view for a in addrs if a.view is not None}

        # Warn if there are sources that do not correspond to any requested view
        # This is a common error for is users get the key/value mixed up
        unknown = sorted(set(sources) - slots)
        if unknown:
            logger.warning(
                f"from_sample: sources remaps view(s) {unknown}, which no address asks for and "
                f"which will be ignored. `sources` is keyed by the CHAIN view an address names "
                f"({sorted(slots)} here), not by the shard's render index. sources={{0: 3}} means "
                f"'render 3 becomes view 0'."
            )

        for addr in addrs:
            key = self._key(addr)
            # Missing modality check
            if addr.base not in sample:
                raise KeyError(
                    f"{addr.base!r} is not in the sample. Add it to the staged modality list and "
                    f"reload — note raw_rgb_448 costs ~16.7 GB per shard."
                )
            entry = sample[addr.base]

            # Pack T5 hidden states and an optional attention mask.
            if addr.base == "t5_embedding":
                tensor = entry["tensor"]
                if tensor.ndim == 2:
                    tensor = tensor.unsqueeze(0)
                valid = entry.get("mask_valid")
                if valid is None:
                    valid = torch.ones(
                        tensor.shape[:2], dtype=torch.bool, device=tensor.device
                    )
                if valid.ndim == 1:
                    valid = valid.unsqueeze(0)
                out[key] = {
                    "tensor": tensor,
                    "mask_valid": valid,
                    "input_mask": ~valid,
                    "target_mask": torch.ones_like(valid),
                    "decoder_attention_mask": torch.zeros_like(valid),
                    "_generation_role": "condition",
                }
                provenance[key] = "shard sample, T5 hidden states used as a full condition"
                continue

            # Properly pack up text modalities to act as conditoning
            if is_text_modality(addr.base, self.modality_info):
                out[key] = text_mod.pack_ids(
                    addr.base,
                    [int(t) for t in entry["tensor"][0].tolist()],
                    self.pool.tokenizers[addr.base],
                    self.modality_info,
                    self.eos_id,
                    self.device,
                )
                provenance[key] = f"shard sample, {addr.base} ids repacked as a full condition"
                continue

            # For whole-object modalities, we can just take the pre-existing centers and tensor
            if not is_view_dependent(addr.base, self.modality_info):
                payload: Dict[str, Any] = {"tensor": entry["tensor"]}
                if entry.get("centers") is not None:
                    payload["centers"] = entry["centers"]
                out[key] = _to_device(payload, self.device)
                provenance[key] = f"shard sample, whole-object {addr.base} tokens"
                continue

            # get only the correct view from the shard sample, and remap it if requested
            slot = int(addr.view)  # type: ignore[arg-type]
            source = sources.get(slot, slot)
            sliced = entries.extract_view(
                entry,
                addr.base,
                source,
                self.modality_info,
                self.device,
                as_view=slot,
            )
            out[key] = _to_device(sliced, self.device)
            provenance[key] = f"shard sample render {source}, tokenizer round-trip" + (
                f" (as view {slot})" if source != slot else ""
            )

            # Record the camera this entry was actually rendered from, recovered from its own rays.
            measured = _camera_from_rays(sliced.get("centers"))
            if measured is not None:
                cameras = cameras.union(Cameras(poses={slot: measured}))

        return Condition(entries=out, cameras=cameras, provenance=provenance)

    def from_image(
        self,
        image: Any,
        addr: Addr,
        cameras: Optional[CameraSpec] = None,
        camera_angle_x: Optional[float] = None,
        source: str = "raw image",
    ) -> Condition:
        """A user-supplied picture, through this modality's own training transform."""
        key = self._key(addr)
        modality = addr.base
        resolved = resolve_cameras(cameras)
        matrix = _matrix_for(resolved, addr, modality)

        if modality in ("raw_rgb", "raw_rgb_448"):
            poseless = resolved.is_poseless(addr.view)
            # Make sure that pose-free use is valid for this modality
            if poseless and not can_be_pose_free(modality, self.modality_info):
                raise ValueError(
                    f"{modality} view {addr.view} was given PoseFree, but this checkpoint's "
                    f"{modality} encoder was not trained to mask its centres (no "
                    f"always_mask_centers / mask_centers_prob), so it cannot run pose-free. "
                    f"Give it a real camera, or use a checkpoint that was."
                )
            entry = self._raw_rgb_entry(image, modality, matrix, poseless)
            note = "raw pixels, ImageNet-normalised"
            if poseless:
                note += "; pose-free (centers discarded by always_mask_centers)"

        # For feature modality "inputs", we apply the feature extractor to a raw rgb image
        elif modality.startswith(_FEATURE_PREFIXES):
            entry = self._tokenize_features(image, modality, matrix, camera_angle_x)
            note = f"raw image -> {modality} features -> tokenizer"
        # For all other 2D modalities, we just directly tokenize
        elif modality in COSMOS_DATASETS:
            entry = self._tokenize_image(image, modality, matrix, camera_angle_x)
            note = f"raw image -> {modality} tokenizer"
            convention = RAW_IMAGE_CONVENTIONS.get(modality)
            if convention:
                note += f" [{convention.split('.')[0]}]"
        else:
            raise NotImplementedError(
                f"{modality} does not take a raw image. If it is a 3D modality, use `from_raw` "
                f"with a labeller registered for it."
            )

        return Condition(
            entries={key: entry},
            cameras=resolved.only([addr.view]),
            provenance={key: f"{source}: {note}"},
            sources={key: image},
        )

    def _raw_rgb_entry(self, image, modality, matrix, poseless: bool) -> Dict[str, Any]:
        """`raw_rgb` / `raw_rgb_448`: normalised pixels, no tokenizer."""
        from ...data.transforms import RGBTransform

        info = self.modality_info[modality]
        # To accept raw images, we need to pass them manually through the procedding pipeline the model uses
        transform = RGBTransform(
            imagenet_default_mean_and_std=True, image_size=int(info.image_size)
        )
        pixels = transform.postprocess(transform.preprocess(_to_pil(image)))
        tensor = pixels.unsqueeze(0).unsqueeze(0).to(self.device)
        n_tok = int(info.max_tokens)

        if poseless:
            centers_dim = int(info.encoder_embedding.centers_dim)
            centers = torch.zeros(1, n_tok, centers_dim, dtype=torch.float32, device=self.device)
        else:
            centers = self._centers_for(modality, matrix)
        return {
            "tensor": tensor,
            "centers": centers,
            "view_num": entries.view_num([0], self.device),
            "input_mask": torch.zeros(1, n_tok, dtype=torch.bool, device=self.device),
            "target_mask": torch.ones(1, n_tok, dtype=torch.bool, device=self.device),
            "poseless": bool(poseless),
        }

    def _tokenize_image(self, image, modality, matrix, camera_angle_x) -> Dict[str, Any]:
        """Tokenize an image modality for use as conditioning"""
        from ...tokenizers.image.data import PosedImage

        # Make the data a tensor
        dataset = self.pool.dataset_for_rays(modality)
        short_size = _short_size(modality, self.modality_info)
        pixels, alphas = dataset.image_to_tensor(np.asarray(_to_pil(image)), short_size=short_size)

        # Get the rays for this view
        grid = rays.make_rays(
            modality,
            matrix,
            self.modality_info,
            dataset,
            self.device,
            camera_angle_x=camera_angle_x,
            flat=False,
        )

        # Tokenize the image
        posed = PosedImage(
            images=pixels.unsqueeze(0).to(self.device),
            rays=grid,
            path="",
            alphas=alphas.unsqueeze(0).to(self.device),
        )
        tokens, centers = _unwrap(self.pool.tokenizers[modality]).tokenize(posed)

        return self._tokenized_entry(tokens, centers)

    def _tokenize_features(self, image, modality, matrix, camera_angle_x) -> Dict[str, Any]:
        """Use a raw image or saved feature map as conditioning."""
        from ...tokenizers.image.data import PosedImage

        dataset = self.pool.dataset_for_rays(modality)
        # Data generation can persist the feature map, so repeated tokenization does not run the
        # external DINOv2/CLIP encoder again.
        if isinstance(image, Mapping) and "features" in image:
            features = torch.as_tensor(image["features"], dtype=torch.float32)
            if features.dim() == 4 and features.shape[0] == 1:
                features = features[0]
            if features.dim() != 3:
                raise ValueError(
                    f"precomputed {modality} features must be (channels, height, width), "
                    f"got {tuple(features.shape)}"
                )
        else:
            extractor = "DINOv2-B14" if modality.startswith("DINOv2") else "CLIP-B16"
            features = dataset.image_to_feature_tensor(
                _to_pil(image),
                feature_extractor=extractor,
                image_size=224,
            )
        grid = rays.make_rays(
            modality,
            matrix,
            self.modality_info,
            dataset,
            self.device,
            camera_angle_x=camera_angle_x,
            flat=False,
        )

        tokenizer = _unwrap(self.pool.tokenizers[modality])
        if isinstance(image, Mapping) and "features" in image:
            tokenize_features = getattr(tokenizer, "tokenize_features", None)
            if tokenize_features is None:
                raise TypeError(f"{type(tokenizer).__name__} cannot consume precomputed features")
            tokens, centers = tokenize_features(features.to(self.device), grid)
        else:
            posed = PosedImage(
                images=features.unsqueeze(0).to(self.device),
                rays=grid,
                path="",
                alphas=torch.ones(1, 1, 224, 224, device=self.device),
            )
            tokens, centers = tokenizer.tokenize(posed)

        # Global modalities have different rays
        if modality == "DINOv2-B14-global":
            centers = rays.dino_global_centers(
                matrix,
                int(self.modality_info[modality].max_tokens),
                self.device,
            )

        return self._tokenized_entry(tokens, centers)

    def _tokenized_entry(self, tokens: torch.Tensor, centers: torch.Tensor) -> Dict[str, Any]:
        """Single view image-like modality formatter"""
        n_tok = tokens.shape[1]
        return {
            "tensor": tokens,
            "centers": centers,
            "view_num": entries.view_num([0], self.device),
            "input_mask": torch.zeros(1, n_tok, dtype=torch.bool, device=self.device),
            "target_mask": torch.ones(1, n_tok, dtype=torch.bool, device=self.device),
        }

    def from_text(self, addr: Addr, prompt: str, raw: bool = False) -> Condition:
        """A caption / tags / palette / bbox string as a full condition."""

        key = self._key(addr)

        if addr.base == "t5_embedding":
            if not isinstance(prompt, str):
                raise TypeError(
                    f"t5_embedding expects one caption string, got {type(prompt).__name__}"
                )
            hidden, valid = self._caption_t5_encoder().encode_one(prompt)
            expected_length = int(self.modality_info[addr.base].max_tokens)
            if hidden.shape[0] != expected_length:
                raise ValueError(
                    f"T5 caption embedding has length {hidden.shape[0]}, but t5_embedding "
                    f"declares max_tokens={expected_length}"
                )
            tensor = hidden.unsqueeze(0).to(self.device)
            valid = valid.unsqueeze(0).to(self.device)
            entry = {
                "tensor": tensor,
                "mask_valid": valid,
                "input_mask": ~valid,
                "target_mask": torch.ones_like(valid),
                "decoder_attention_mask": torch.zeros_like(valid),
                "_generation_role": "condition",
            }
            return Condition(
                entries={key: entry},
                provenance={key: f'T5 hidden-state caption condition: "{prompt}"'},
                sources={key: prompt},
            )

        level = addr.level if addr.level is not None else addr.level_of()
        if raw:
            body, note = prompt, "raw string, prefix supplied by the caller"
        elif level is None:
            body, note = prompt, "unlevelled text"
        else:
            body, note = f"v0={int(level)} {prompt}", f"level {level}"
        entry = text_mod.condition(
            addr.base,
            body,
            self.pool.tokenizers[addr.base],
            self.modality_info,
            self.eos_id,
            self.device,
        )

        return Condition(
            entries={key: entry}, provenance={key: f'{note}: "{body}"'}, sources={key: body}
        )

    def from_palette(self, colors: Sequence[Any], addr: Optional[Addr] = None) -> Condition:
        """Hand-set colours as a palette condition, replacing whatever the object had."""
        addr = addr or Addr("palette")
        key = self._key(addr)

        # Make sure the palette fits in the model's max_tokens for this modality
        fits = text_mod.palette_fits(int(self.modality_info[addr.base].max_tokens))
        colors = list(colors)
        if len(colors) > fits:
            raise ValueError(
                f"{len(colors)} colours exceed the {fits} that fit in max_tokens="
                f"{int(self.modality_info[addr.base].max_tokens)}; the tail would be truncated "
                f"silently. Pass at most {fits}."
            )

        # Prep the palette data
        payload = text_mod.palette_text(colors)
        entry = text_mod.condition(
            addr.base,
            payload,
            self.pool.tokenizers[addr.base],
            self.modality_info,
            self.eos_id,
            self.device,
        )

        hexes = " ".join("#%02X%02X%02X" % text_mod.rgb_triple(c) for c in colors)

        return Condition(
            entries={key: entry},
            provenance={key: f"manual palette, {len(colors)} colour(s): {hexes}"},
            sources={key: payload},
        )

    def from_bbox(
        self,
        corners: Sequence[float],
        addr: Optional[Addr] = None,
        coord_bins: int = 1000,
    ) -> Condition:
        """A 3D bounding box as conditioning, from six floats in [-1, 1]"""
        from ...data.transforms import BboxTransform

        addr = addr or Addr("bbox")
        corners = [float(value) for value in corners]

        # Check bounding box validity
        if len(corners) != 6:
            raise ValueError(
                f"a bbox is 6 coordinates (xmin ymin zmin xmax ymax zmax) in [-1, 1]; got "
                f"{len(corners)}. `BboxTransform` silently substitutes a centred box for a "
                f"malformed one, so this raises instead."
            )
        if any(not -1.0 <= value <= 1.0 for value in corners):
            raise ValueError(
                f"bbox coordinates are normalised to [-1, 1] before binning; {corners} would clamp "
                f"to the edge of the grid and describe a different box"
            )

        # Transform it into the form accepted by the model's tokenizer
        payload = BboxTransform(coord_bins=coord_bins).postprocess(
            " ".join(f"{value:.4f}" for value in corners)
        )
        entry = text_mod.condition(
            addr.base,
            payload,
            self.pool.tokenizers[addr.base],
            self.modality_info,
            self.eos_id,
            self.device,
        )

        return Condition(
            entries={self._key(addr): entry},
            provenance={self._key(addr): f"bbox {corners} -> {payload} ({coord_bins} bins)"},
            sources={self._key(addr): payload},
        )

    def from_state(
        self,
        state: Mapping[str, Mapping[str, Any]],
        addrs: Optional[Iterable[Addr]] = None,
        source: str = "previous chain",
    ) -> Condition:
        """A finished chain's tokens, ready to seed another model or another run"""
        wanted = None if addrs is None else {a.base for a in addrs}
        out: Dict[str, Any] = {}
        provenance: Dict[str, str] = {}
        cameras = Cameras(poses={})
        for base, entry in state.items():
            if wanted is not None and base not in wanted:
                continue
            # Repack the text
            if is_text_modality(base, self.modality_info):
                out[base] = text_mod.generated_to_condition(
                    base,
                    entry,
                    self.pool.tokenizers[base],
                    self.modality_info,
                    self.eos_id,
                    self.device,
                )
                provenance[base] = f"{source}: text span merged and repacked"
                continue
            # Copy over tensor, centers and view nums
            payload: Dict[str, Any] = {"tensor": entry["tensor"]}
            for key in ("centers", "view_num"):
                if entry.get(key) is not None:
                    payload[key] = entry[key]
            out[base] = payload

            # Keep the cameras too
            views = entries.held_views(entry)
            provenance[base] = f"{source}: tokens" + (f", views {views}" if views else "")
            cameras = cameras.union(self._cameras_of(entry, base, views))
        return Condition(entries=out, cameras=cameras, provenance=provenance)

    def _cameras_of(self, entry: Mapping[str, Any], base: str, views: Sequence[int]) -> Cameras:
        """The cameras a multi-view state entry was conditioned at, one per held view"""
        centers = entry.get("centers")
        if centers is None or not views:
            return Cameras(poses={})

        poseless = frozenset(entry.get("poseless_views") or ())
        n_tok = int(self.modality_info[base].max_tokens)
        poses: Dict[int, Any] = {}
        for position, view in enumerate(views):
            if view in poseless:
                continue
            recovered = _camera_from_rays(centers[:, position * n_tok : (position + 1) * n_tok])
            if recovered is not None:
                poses[int(view)] = recovered
        return Cameras(poses=poses, poseless_views=poseless)

    def from_raw(
        self,
        source: Any,
        addr: Addr,
        cameras: Optional[CameraSpec] = None,
        **kwargs: Any,
    ) -> Condition:
        """Any user-supplied payload, dispatched on the modality's `type`."""
        addr.check_known(self.modality_info)
        modality = addr.base

        # Extract palette and bounding-box labels from meshes before handling text inputs.
        if modality in {"palette", "bbox"} and _looks_like_mesh_source(source):
            from ...data.labelling.structured import bbox_from_mesh, palette_from_mesh

            if modality == "palette":
                level = addr.level_of()
                if level is None:
                    level = 4
                colors, render_dir = palette_from_mesh(
                    source,
                    self.pool.temp_folder,
                    n_colors=int(level),
                    binary=kwargs.pop("binary", None),
                )
                condition = self.from_palette(colors, addr=addr)
                key = self._key(addr)
                condition.provenance[key] = (
                    f"mesh palette, {len(colors)} colour(s), {20} Blender RGB views from "
                    f"{_describe(source)} ({render_dir})"
                )
                condition.sources[key] = {
                    "mesh": source,
                    "render_dir": str(render_dir),
                    "n_views": 20,
                    "n_colors": len(colors),
                }
                return condition

            corners, bbox_file = bbox_from_mesh(
                source,
                self.pool.temp_folder,
                binary=kwargs.pop("binary", None),
            )
            condition = self.from_bbox(corners, addr=addr)
            key = self._key(addr)
            condition.provenance[key] = (
                f"Blender-normalized mesh bbox from {_describe(source)} ({bbox_file})"
            )
            condition.sources[key] = {"mesh": source, "bbox_file": str(bbox_file)}
            return condition

        # Handle 1D and 2D with the standard interfaces
        if is_text_modality(modality, self.modality_info):
            return self.from_text(addr, source, **kwargs)
        if (
            modality in COSMOS_DATASETS
            or modality in ("raw_rgb", "raw_rgb_448")
            or modality.startswith(_FEATURE_PREFIXES)
        ):
            return self.from_image(source, addr, cameras=cameras, **kwargs)

        # Make sure the 3D modality can be handled
        labeller = self.labellers.get(modality)
        if labeller is None:
            raise NotImplementedError(
                f"no labeller registered for {modality} on this builder. Call "
                f"`omnidimm.data.labelling.register_all(builder)` first — it registers every "
                f"whole-object modality (mesh -> SDF / voxel / point cloud / TRELLIS SLAT -> "
                f"tokens). For a modality outside that set, "
                f"`builder.register_labeller({modality!r}, ...)` takes one directly. This is an "
                f"unregistered labeller, not an unsupported modality."
            )

        # Apply the lebeller
        key = self._key(addr)
        entry = _to_device(dict(labeller.label(source, modality)), self.device)

        # Also add centers if they are needed
        if self.modality_info[modality].get("requires_centers", False):
            entry = entries.inject_centers(modality, entry, self.modality_info, self.device)
        self.validate(modality, entry)

        return Condition(
            entries={key: entry},
            provenance={key: f"labelled by {type(labeller).__name__} from {_describe(source)}"},
            sources={key: source},
        )

    def validate(self, modality: str, entry: Mapping[str, Any]) -> None:
        """Make sure the entry is valid for this modality"""
        if (
            self.modality_info[modality].get("requires_centers", False)
            and entry.get("centers") is None
        ):
            raise ValueError(
                f"{modality} has requires_centers=True but this entry has none. Tokens alone "
                f"raise on decode and are silently mis-placed as a condition."
            )
        tensor = entry.get("tensor")
        if isinstance(tensor, torch.Tensor) and tensor.numel() and not bool(tensor.any()):
            raise ValueError(
                f"{modality} entry is all zeros — almost certainly a shard that lists the UID "
                f"without holding real data for it (the multi-dataset path zero-fills). This "
                f"would condition the model on nothing while looking like data."
            )


# ########### Helpers ###########


def _short_size(modality: str, modality_info: Mapping[str, Any]) -> int:
    declared = modality_info[modality].get("image_size")
    if declared is not None:
        return int(declared)

    # Defaults for if nothing is declared
    return 448 if modality.endswith("_448") else 224


def _matrix_for(resolved: Cameras, addr: Addr, modality: str) -> np.ndarray:
    """The 4x4 for this address's camera, or a stub when the chain is pose-free."""
    view = 0 if addr.view is None else addr.view

    if view in resolved.poses:
        return entries.to_matrix(resolved.poses[view])

    if resolved.is_poseless(view) or resolved.poseless:
        return np.eye(4, dtype=np.float32)

    raise ValueError(
        f"no camera for {modality} view {view}. Pass `cameras=` — GTPose/Rig/Anchored for a "
        f"known camera, PoseFree when there genuinely is none."
    )


def _describe(source: Any) -> str:
    if isinstance(source, (str, Path)):
        return str(source)
    return type(source).__name__


def _looks_like_mesh_source(source: Any) -> bool:
    """Whether a raw payload should be treated as geometry rather than as literal text."""
    from ...data.labelling.sources import MESH_SUFFIXES

    if isinstance(source, (str, Path)):
        return Path(source).suffix.lower() in MESH_SUFFIXES
    return hasattr(source, "vertices") and hasattr(source, "faces")


def combine(*conditions: Condition) -> Condition:
    """Fold several conditions into one"""
    out = Condition()
    for condition in conditions:
        out = out.merge(condition)
    return out
