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
import json
import os
from typing import Dict, Optional, Tuple
from warnings import warn

import torch
import trimesh
from hydra import compose, initialize
from hydra.utils import instantiate
from safetensors.torch import load_file

import omnidimm.tokenizers.trellis.trellis.modules.sparse as sp
from omnidimm.tokenizers._loading import load_checkpoint_with_diagnostics
from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.trellis.trellis import models as trellis_models
from omnidimm.tokenizers.trellis.trellis.models import SLatGaussianDecoder
from omnidimm.tokenizers.trellis.trellis.pipelines.samplers import FlowEulerCfgSampler
# Heavy training/eval-only utilities (need utils3d, nvdiffrast, xatlas, etc.).
# Lazy so inference-only environments (HF Space) can still import this module.
try:
    from omnidimm.tokenizers.trellis.trellis.utils import postprocessing_utils, render_utils
except ImportError:
    postprocessing_utils = None
    render_utils = None
from omnidimm.tokenizers.nn.vqvae import VQVAE


def _parse_bg_color(spec, default=(0.0, 0.0, 0.0)):
    """'white' / 'black' / '1,1,1' / '255,255,255' -> an (r, g, b) triple in 0..1."""
    if spec is None or not str(spec).strip():
        return default
    spec = str(spec).strip().lower()
    named = {"black": (0.0, 0.0, 0.0), "white": (1.0, 1.0, 1.0),
             "grey": (0.5, 0.5, 0.5), "gray": (0.5, 0.5, 0.5)}
    if spec in named:
        return named[spec]
    parts = [float(p) for p in spec.replace("(", "").replace(")", "").split(",")]
    if len(parts) != 3:
        raise ValueError(f"bg_color {spec!r}: expected 'white'/'black' or three comma-separated "
                         "channel values")
    return tuple(p / 255.0 for p in parts) if max(parts) > 1.0 else tuple(parts)


class TrellisTokenizer(Tokenizer):
    def __init__(
        self,
        quantizer: VQVAE,
        quantizer_checkpoint: Optional[str] = None,
        trellis_gs_decoder_checkpoint: Optional[str] = None,
        train_trellis_gs_decoder: bool = False,
        load_diffusion_decoder: bool = False,
        diffusion_decoder_ss_dir: Optional[str] = None,
        diffusion_decoder_slat_dir: Optional[str] = None,
        diffusion_decoder_ss_dec_path: Optional[str] = None,
        diffusion_decoder_checkpoint: str = "ema0.9999_step0320000.pt",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.quantizer = quantizer
        if trellis_gs_decoder_checkpoint is None:
            raise ValueError("TrellisTokenizer requires trellis_gs_decoder_checkpoint")
        self._init_slat_gs_decoder(trellis_gs_decoder_checkpoint)

        # Optional token-conditioned diffusion decoder. The weights are heavy
        # (~5 GB) and most generation runs only need the reconstruction decoder,
        # so loading is opt-in via `load_diffusion_decoder` (driven by
        # cfg.use_diffusion_decoder / ChainGenerator.use_diffusion_decoder).
        self.has_diffusion_decoder = bool(load_diffusion_decoder) and all(
            p is not None
            for p in (
                diffusion_decoder_ss_dir,
                diffusion_decoder_slat_dir,
                diffusion_decoder_ss_dec_path,
            )
        )
        if self.has_diffusion_decoder:
            self._init_diffusion_decoder(
                ss_dir=diffusion_decoder_ss_dir,
                slat_dir=diffusion_decoder_slat_dir,
                ss_dec_path=diffusion_decoder_ss_dec_path,
                checkpoint=diffusion_decoder_checkpoint,
            )

        if quantizer_checkpoint and os.path.isfile(quantizer_checkpoint):
            load_checkpoint_with_diagnostics(self.quantizer, quantizer_checkpoint)
            loaded_quantizer = True
            print("Loaded trellis output quantizer")
        else:
            warn("No trellis output quantizer checkpoint provided, model not loaded!")
            loaded_quantizer = False

        # Ensure that quantizer is in eval mode
        self.quantizer.eval()

        self.is_loaded = loaded_quantizer

    def _init_diffusion_decoder(self, ss_dir, slat_dir, ss_dec_path, checkpoint):
        """Load the token-conditioned sparse-structure + SLAT flow models.

        Each of ``ss_dir`` / ``slat_dir`` is a TRELLIS training output dir holding
        a ``config.json`` and a ``ckpts/`` folder; ``ss_dec_path`` is the pretrained
        sparse-structure decoder. Paths come from the Hydra config (see
        ``conf/model/trellis_tok.yaml``) so nothing is hard-coded here.
        """
        with open(os.path.join(ss_dir, "config.json")) as f:
            ss_config = json.load(f)
        with open(os.path.join(slat_dir, "config.json")) as f:
            slat_config = json.load(f)

        def load_stage(config, output_dir):
            stage = {}
            for name in ("denoiser", "conditioner"):
                model_config = config["models"][name]
                args = dict(model_config["args"])
                state = torch.load(
                    os.path.join(output_dir, "ckpts", f"{name}_{checkpoint}"),
                    map_location="cpu",
                    weights_only=True,
                )
                # The TokenConditioner config bakes in a `codebook_path` that only
                # exists on the original training machine. The trained embedding is
                # already in the checkpoint, so rebuild the module from the
                # checkpoint's embedding shape rather than re-reading that file.
                if "codebook_path" in args:
                    emb = state["embedding.weight"]
                    args.pop("codebook_path", None)
                    args.pop("codebook_key", None)
                    args["num_tokens"], args["token_dim"] = int(emb.shape[0]), int(emb.shape[1])
                model = getattr(trellis_models, model_config["name"])(**args)
                model.load_state_dict(state)
                model.eval()
                stage[name] = model
            return stage

        ss_stage = load_stage(ss_config, ss_dir)
        slat_stage = load_stage(slat_config, slat_dir)
        self.ss_flow_model = ss_stage["denoiser"]
        self.ss_token_conditioner = ss_stage["conditioner"]
        self.slat_flow_model = slat_stage["denoiser"]
        self.slat_token_conditioner = slat_stage["conditioner"]
        self.sparse_structure_decoder = trellis_models.from_pretrained(ss_dec_path).eval()
        self.diffusion_sigma_min = ss_config["trainer"]["args"]["sigma_min"]
        self.slat_normalization = slat_config["dataset"]["args"]["normalization"]

    def _init_slat_gs_decoder(self, gs_ckpt):
        self.decoder_gs = SLatGaussianDecoder(
            resolution=64,
            model_channels=768,
            latent_channels=8,
            num_blocks=12,
            num_heads=12,
            mlp_ratio=4,
            attn_mode="swin",
            window_size=8,
            use_fp16=True,
            representation_config={
                "lr": {
                    "_xyz": 1.0,
                    "_features_dc": 1.0,
                    "_opacity": 1.0,
                    "_scaling": 1.0,
                    "_rotation": 0.1,
                },
                "perturb_offset": True,
                "voxel_size": 1.5,
                "num_gaussians": 32,
                "2d_filter_kernel_size": 0.1,
                "3d_filter_kernel_size": 9e-4,
                "scaling_bias": 4e-3,
                "opacity_bias": 0.1,
                "scaling_activation": "softplus",
            },
        )

        self.decoder_gs.load_state_dict(load_file(gs_ckpt))

    @torch.no_grad()
    def tokenize(
        self,
        inp: Dict[str, torch.Tensor],
    ) -> Tuple[torch.LongTensor, Optional[torch.Tensor]]:
        grid = inp["grid"]

        # Squeeze the blank dimension
        grid_tokens = self.quantizer.tokenize(grid)  # (B, Q_H, Q_W, Q_D)

        positions = self.get_positions_for_grid(grid_tokens)  # (B, N, 3)

        grid_tokens = grid_tokens.flatten(start_dim=1).long()  # (B, N)

        return grid_tokens, positions

    def get_positions_for_grid(self, grid_tokens):
        # Grid tokens from quantizer are batched, so have shape (B, Q_H, Q_W, Q_D)

        # # Aligned centers
        xs = torch.linspace(-1, 1, grid_tokens.shape[1] + 1)
        xs = xs[:-1] + (xs[1] - xs[0]) / 2

        ys = torch.linspace(-1, 1, grid_tokens.shape[2] + 1)
        ys = ys[:-1] + (ys[1] - ys[0]) / 2

        zs = torch.linspace(-1, 1, grid_tokens.shape[3] + 1)
        zs = zs[:-1] + (zs[1] - zs[0]) / 2

        # N = Q_H * Q_W * Q_D
        positions = (
            torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij")).reshape(3, -1).T
        )  # (N, 3)
        positions = positions.unsqueeze(0).repeat(grid_tokens.shape[0], 1, 1)  # (B, N, 3)

        return positions.to(grid_tokens.device)

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.LongTensor,  # (B, N)
        centers: torch.Tensor,  # (B, N, 3)
    ) -> Dict[str, torch.Tensor]:

        # Outputs dense slat

        grids_out = []
        for tok, cent in zip(tokens, centers):
            # Unique values method:
            x_size = torch.unique(cent[:, 0]).shape[0]
            y_size = torch.unique(cent[:, 1]).shape[0]
            z_size = torch.unique(cent[:, 2]).shape[0]

            # Map centers from [-1, 1] to [0, token_grid_res - 1]
            centers_scaled = torch.clone(cent)
            centers_scaled[:, 0] = torch.round((cent[:, 0] + 1) / 2 * (x_size - 1))
            centers_scaled[:, 1] = torch.round((cent[:, 1] + 1) / 2 * (y_size - 1))
            centers_scaled[:, 2] = torch.round((cent[:, 2] + 1) / 2 * (z_size - 1))

            x_idx, y_idx, z_idx = centers_scaled.T.long()
            grid_token_grid = torch.zeros([x_size, y_size, z_size]).long().to(tok.device)
            grid_token_grid[x_idx, y_idx, z_idx] = tok
            grid_token_grid = grid_token_grid[None, ...]  # (1, x_size, y_size, z_size)

            grid = self.quantizer.decode_tokens(grid_token_grid.to(tok.device))

            grids_out.append(grid.squeeze(0))

        grids_batched = torch.stack(grids_out)

        return {"grid": grids_batched.to(tokens.device)}

    @torch.no_grad()
    def decode_tokens_diffusion(
        self,
        tokens: torch.LongTensor,
        centers: torch.Tensor,
        steps: int = 50,
        cfg_strength: float = 3.0,
    ) -> sp.SparseTensor:
        """Decode tokens into a sparse structured latent using token-conditioned flows."""
        if not getattr(self, "has_diffusion_decoder", False):
            raise RuntimeError(
                "Diffusion decoder requested but not initialized. Set "
                "diffusion_decoder_{ss_dir,slat_dir,ss_dec_path} in the "
                "TrellisTokenizer config (conf/model/trellis_tok.yaml)."
            )
        device = next(self.ss_flow_model.parameters()).device
        tokens = tokens.to(device)
        centers = centers.to(device)
        sampler = FlowEulerCfgSampler(self.diffusion_sigma_min)

        ss_cond = self.ss_token_conditioner(tokens, centers=centers)
        ss_noise = torch.randn(
            tokens.shape[0],
            self.ss_flow_model.in_channels,
            self.ss_flow_model.resolution,
            self.ss_flow_model.resolution,
            self.ss_flow_model.resolution,
            device=device,
        )
        ss_latent = sampler.sample(
            self.ss_flow_model,
            ss_noise,
            cond=ss_cond,
            neg_cond=torch.zeros_like(ss_cond),
            steps=steps,
            cfg_strength=cfg_strength,
        ).samples

        coords = torch.argwhere(self.sparse_structure_decoder(ss_latent) > 0)[
            :, [0, 2, 3, 4]
        ].int()
        slat_cond = self.slat_token_conditioner(tokens, centers=centers)
        slat_noise = sp.SparseTensor(
            feats=torch.randn(
                coords.shape[0],
                self.slat_flow_model.in_channels,
                device=device,
            ),
            coords=coords,
        )
        slat = sampler.sample(
            self.slat_flow_model,
            slat_noise,
            cond=slat_cond,
            neg_cond=torch.zeros_like(slat_cond),
            steps=steps,
            cfg_strength=cfg_strength,
        ).samples

        std = torch.tensor(self.slat_normalization["std"], device=device)[None]
        mean = torch.tensor(self.slat_normalization["mean"], device=device)[None]
        return slat * std + mean

    def dense_to_sparse_slat(
        self,
        dense: torch.Tensor,  # [B, C, G, G, G]
        threshold: float = 3.0,
    ):
        """
        Converts batched dense tensors [B, C, G, G, G] into a single Trellis SparseTensor.

        Thresholding is per-voxel using L2 norm across channels.
        Coords are (batch_idx, x, y, z) with int32 dtype.

        Returns:
            sp.SparseTensor with:
            feats:  [N_total, C] (same dtype/device as input)
            coords: [N_total, 4] int32 with leading batch index
        """
        if dense.dim() != 5:
            raise ValueError(f"`dense` must be 5D [B, C, G, G, G], got {tuple(dense.shape)}")

        B, C, Gx, Gy, Gz = dense.shape
        if not (Gx == Gy == Gz):
            raise ValueError("Grid must be cubic: Gx == Gy == Gz required.")
        G = Gx

        device = dense.device
        dtype = dense.dtype

        # Move channels to end and flatten spatial dims: [B, G^3, C]
        dense_flat = dense.permute(0, 2, 3, 4, 1).contiguous().view(B, G**3, C)

        # Per-voxel norm across channels -> [B, G^3]
        norms = dense_flat.norm(dim=2)
        keep_mask = norms > threshold

        # Fast gather of feats across all batches: [N_total, C]
        feats = dense_flat[keep_mask]  # advanced indexing flattens as desired

        if feats.numel() == 0:
            if threshold <= 0.01:
                return None
            if threshold < 0.25:
                return self.dense_to_sparse_slat(dense, threshold=0.0)
            return self.dense_to_sparse_slat(dense, threshold=(threshold / 2.0))

        # Indices of kept voxels
        b_idx, lin_idx = keep_mask.nonzero(as_tuple=True)  # each of shape [N_total]

        # Decode linear index -> (x, y, z)
        z = lin_idx % G
        y = (lin_idx // G) % G
        x = lin_idx // (G * G)

        # Build coords with leading batch index: [N_total, 4]
        coords = torch.stack([b_idx, x, y, z], dim=1).to(torch.int32)

        # Construct SparseTensor (keep feats on original device/dtype)
        sparse_latent = sp.SparseTensor(
            feats=feats,  # [N_total, C], dtype=dtype, device=device
            coords=coords,  # [N_total, 4], int32
        )

        return sparse_latent

    def decode_to_gs(self, dense_slat, sparsification_threshold: float = 1.0):
        # The diffusion decoder already emits a SparseTensor; the reconstruction
        # path emits a dense grid that needs sparsifying first.
        sparse_slat = (
            dense_slat
            if isinstance(dense_slat, sp.SparseTensor)
            else self.dense_to_sparse_slat(dense_slat, sparsification_threshold)
        )
        # `dense_to_sparse_slat` returns None when not one voxel clears the 0.01 floor, i.e. the
        # SLAT grid is empty. Passing that on lands in SparseLinear as
        # `AttributeError: 'NoneType' object has no attribute 'replace'`, six frames deep, which
        # reads like a tokenizer bug instead of "the generated structure is empty".
        if sparse_slat is None:
            raise ValueError(
                "trellis SLAT decoded to an empty grid: no voxel feature norm clears the "
                "sparsification floor, so there is nothing to decode into Gaussians. The "
                "generated structure is empty -- not a decoder failure."
            )
        gaussians_list = self.decoder_gs(sparse_slat)
        return gaussians_list

    @torch.no_grad()
    def tokens_to_gaussians(
        self,
        tokens: torch.LongTensor,
        centers: torch.Tensor,
        sparsification_threshold: float = 1.0,
    ):
        """Convert FM trellis tokens directly to a list of Gaussian objects.

        Each returned Gaussian exposes ``save_ply(path)`` for writing a .ply file.
        """
        dense_slat = self.decode_tokens(tokens, centers)["grid"]
        return self.decode_to_gs(dense_slat, sparsification_threshold=sparsification_threshold)

    def get_rotating_video_from_gs(self, gaussians_list, bg_color=None):
        """Rotating turntable video per Gaussian.

        `bg_color` is an (r, g, b) triple in 0..1; it defaults to $OMNIDIMM_TRELLIS_VIDEO_BG
        ('white' / 'black' / 'r,g,b'), itself defaulting to black so existing eval renders are
        unchanged. Splats have no alpha to composite against, so the background has to be set
        at render time rather than fixed up afterwards.
        """
        if bg_color is None:
            bg_color = _parse_bg_color(os.environ.get("OMNIDIMM_TRELLIS_VIDEO_BG"))
        videos = []
        for gs in gaussians_list:
            video = render_utils.render_video(gs, fov=60, bg_color=bg_color)["color"]
            videos.append(video)
        return videos
