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
import os
from typing import Dict, Optional, Tuple
from warnings import warn

import mcubes
import numpy as np
import torch
import trimesh
from einops import rearrange

from omnidimm.model.blocks import pair
from omnidimm.tokenizers._loading import load_checkpoint_with_diagnostics
from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.lrm.datasets.cam_utils import (
    build_camera_standard,
    create_intrinsics,
    surrounding_views_linspace,
)
from omnidimm.tokenizers.lrm.models.modeling_mvlrm import ModelMVLRM
from omnidimm.tokenizers.nn.vqvae import VQ


class TriplaneTokenizer(Tokenizer):
    def __init__(
        self,
        lrm: ModelMVLRM,
        quantizer: VQ,
        lrm_checkpoint: Optional[str] = None,
        quantizer_checkpoint: Optional[str] = None,
        triplane_inputs: bool = False,
        force_load_lrm: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.quantizer = quantizer
        self.triplane_inputs = triplane_inputs

        image_size = pair(self.quantizer.image_size)
        patch_size = pair(self.quantizer.patch_size)

        h = image_size[0] // patch_size[0]
        w = image_size[1] // patch_size[1]

        # Centers are the same for all tokens and describing patch coordinate and axis
        self.centers = torch.stack(
            torch.meshgrid(
                # The three dimensions
                torch.arange(3),
                # Number of patches in vertical direction
                torch.arange(h),
                # Number of patches in horizontal direction
                torch.arange(w),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 3)

        if not triplane_inputs or force_load_lrm:
            self.lrm = lrm
            if lrm_checkpoint and os.path.isfile(lrm_checkpoint):
                load_checkpoint_with_diagnostics(self.lrm, lrm_checkpoint)
                self.loaded_lrm = True
                print("Loaded lrm")
            else:
                warn("No lrm checkpoint provided, model not loaded!")
                self.loaded_lrm = False
        else:
            self.loaded_lrm = False
            self.lrm = None

        if quantizer_checkpoint and os.path.isfile(quantizer_checkpoint):
            load_checkpoint_with_diagnostics(self.quantizer, quantizer_checkpoint)
            self.loaded_quantizer = True
            print("Loaded triplane quantizer")
        else:
            warn("No triplane quantizer checkpoint provided, model not loaded!")
            self.loaded_quantizer = False

        # True if every module is loaded
        if triplane_inputs:
            self.is_loaded = self.loaded_quantizer
        else:
            self.is_loaded = self.loaded_lrm and self.loaded_quantizer

    @torch.no_grad()
    def tokenize(
        self, inp: Dict[str, torch.Tensor]
    ) -> Tuple[torch.LongTensor, Optional[torch.Tensor]]:
        if not self.triplane_inputs:
            assert self.loaded_lrm, "LRM model is not loaded"
            image = inp["source_image"]
            camera = inp["source_camera"]
            assert (
                image.shape[0] == camera.shape[0]
            ), "Batch size mismatch for image and source_camera"
            self.lrm = self.lrm.to(image.device)
            triplanes = self.lrm.forward_planes(image=image, camera=camera)
            image_like_triplanes = rearrange(triplanes, "b d c h w -> b (d c) h w")
        else:
            image_like_triplanes = inp["plane"]
        self.quantizer = self.quantizer.to(image_like_triplanes.device)
        grid_tokens = self.quantizer.tokenize(image_like_triplanes)

        if grid_tokens.ndim == 2:
            # The quantizer already flattened the batch axis.
            tokens = grid_tokens
        elif self.quantizer.concat_horizontal_axis:
            tokens = rearrange(grid_tokens, "b (d h) w -> b (d h w)", d=3)
        elif self.quantizer.concat_batch_axis:
            tokens = rearrange(grid_tokens, "(b d) h w -> b (d h w)", d=3)
        else:
            raise ValueError(
                "the triplane quantizer must concatenate the three planes along the batch or the "
                "horizontal axis; with neither flag set there is no token layout to unpack."
            )

        assert tokens.shape[1] == self.centers.shape[0]

        return tokens, self.centers.repeat(tokens.shape[0], 1, 1)

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.LongTensor,
        centers: torch.Tensor,
        render_cameras: Optional[torch.Tensor] = None,
        render_anchors: Optional[torch.Tensor] = None,
        render_full_resolutions: Optional[torch.Tensor] = None,
        render_bg_colors: Optional[torch.Tensor] = None,
        render_region_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        d, h, w = (centers.max(dim=1)[0][0] + 1).tolist()
        grid_tokens = rearrange(tokens, "b (d h w) -> (b d) h w", d=d, h=h, w=w)
        image_like_quantized_triplanes = self.quantizer.decode_tokens(grid_tokens, reshape=True)
        quantized_triplanes = rearrange(
            image_like_quantized_triplanes, "b (d c) h w -> b d c h w", d=3
        )
        if self.triplane_inputs:
            return {"plane": quantized_triplanes}
        else:
            assert self.loaded_lrm, "LRM model is not loaded"
            self.lrm = self.lrm.to(quantized_triplanes.device)
            render_results = self.lrm.synthesizer(
                planes=quantized_triplanes,
                cameras=render_cameras,
                anchors=render_anchors,
                resolutions=render_full_resolutions,
                bg_colors=render_bg_colors,
                region_size=render_region_size,
            )
            return render_results

    def _default_render_cameras(
        self,
        n_views: int,
        batch_size: int = 1,
        device: torch.device = torch.device("cpu"),
        f: float = 0.75,
        c: float = 0.5,
    ):
        # return: (N, M, D_cam_render)
        render_camera_extrinsics = surrounding_views_linspace(n_views=n_views, device=device)
        render_camera_intrinsics = (
            create_intrinsics(
                f=f,
                c=c,
                device=device,
            )
            .unsqueeze(0)
            .repeat(render_camera_extrinsics.shape[0], 1, 1)
        )
        render_cameras = build_camera_standard(render_camera_extrinsics, render_camera_intrinsics)
        return render_cameras.unsqueeze(0).repeat(batch_size, 1, 1)

    def infer_video(
        self,
        planes: torch.Tensor,
        frame_size: int = 2,
        render_size: int = 384,
        render_views: int = 160,
        render_fps: int = 40,
        f: float = 0.75,
        c: float = 0.5,
    ):
        if not self.loaded_lrm:
            raise ValueError("LRM model is not loaded")

        device = planes.device
        self.lrm = self.lrm.to(device)

        N = planes.shape[0]
        render_cameras = self._default_render_cameras(
            n_views=render_views, batch_size=N, device=device, f=f, c=c
        )
        render_anchors = torch.zeros(N, render_cameras.shape[1], 2, device=device)
        render_resolutions = torch.ones(N, render_cameras.shape[1], 1, device=device) * render_size
        render_bg_colors = (
            torch.ones(N, render_cameras.shape[1], 1, device=device, dtype=torch.float32) * 1.0
        )

        frames = []
        for i in range(0, render_cameras.shape[1], frame_size):
            frames.append(
                self.lrm.synthesizer(
                    planes=planes,
                    cameras=render_cameras[:, i : i + frame_size],
                    anchors=render_anchors[:, i : i + frame_size],
                    resolutions=render_resolutions[:, i : i + frame_size],
                    bg_colors=render_bg_colors[:, i : i + frame_size],
                    region_size=render_size,
                )
            )
        # merge frames
        frames = {k: torch.cat([r[k] for r in frames], dim=1) for k in frames[0].keys()}
        return frames

    def infer_mesh(self, planes: torch.Tensor, mesh_size: int = 384, mesh_thres: float = 3.0):
        if not self.loaded_lrm:
            raise ValueError("LRM model is not loaded")

        device = planes.device
        self.lrm = self.lrm.to(device)

        grid_out = self.lrm.synthesizer.forward_grid(
            planes=planes,
            grid_size=mesh_size,
        )

        vtx, faces = mcubes.marching_cubes(
            grid_out["sigma"].squeeze(0).squeeze(-1).cpu().numpy(), mesh_thres
        )
        vtx = vtx / (mesh_size - 1) * 2 - 1

        vtx_tensor = torch.tensor(vtx, dtype=torch.float32, device=device).unsqueeze(0)
        vtx_colors = (
            self.lrm.synthesizer.forward_points(planes, vtx_tensor)["rgb"].squeeze(0).cpu().numpy()
        )  # (0, 1)
        vtx_colors = (vtx_colors * 255).astype(np.uint8)

        mesh = trimesh.Trimesh(vertices=vtx, faces=faces, vertex_colors=vtx_colors)

        return mesh
