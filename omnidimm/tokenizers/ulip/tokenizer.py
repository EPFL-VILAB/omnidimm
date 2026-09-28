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

import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from omnidimm.tokenizers._loading import load_checkpoint_with_diagnostics
from omnidimm.tokenizers.base import Tokenizer
from omnidimm.tokenizers.nn.vqvae import VQVAE


class ULIPTokenizer(Tokenizer):
    def __init__(
        self,
        ulip_model_name: str,
        ulip_model_checkpoint: str,
        quantizer: VQVAE,
        quantizer_checkpoint: Optional[str] = None,
        load_ulip_model: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.ulip_model_name = ulip_model_name
        self.ulip_model_checkpoint = ulip_model_checkpoint
        self.quantizer = quantizer

        if load_ulip_model:
            from omnidimm.tokenizers.ulip.utils import init_ulip_model

            checkpoint = self.ulip_model_checkpoint
            if not os.path.isfile(checkpoint):
                # A third-party model in a HF *dataset* repo, not part of our tokenizer suite. The
                # YAMLs name a path nothing in this repo populates, so without this the tokenizer
                # came up with `ulip_model=None` and raised on the first `encode_pc` — which reads
                # as "ULIP is unsupported" rather than "a checkpoint is missing".
                from omnidimm.tokenizers.hf_assets import ensure_ulip_backbone

                fetched = ensure_ulip_backbone(destination=checkpoint)
                if fetched is None:
                    warn(
                        f"ULIP-2 encoder checkpoint not at {checkpoint} and not downloadable; "
                        f"tokenizing a raw point cloud will raise. Decoding ulip tokens (and so "
                        f"retrieval) is unaffected — it uses the quantizer only."
                    )
                checkpoint = str(fetched) if fetched else checkpoint

            self.ulip_model = (
                init_ulip_model(
                    ulip_model_name=self.ulip_model_name,
                    ulip_model_checkpoint=checkpoint,
                )
                if os.path.isfile(checkpoint)
                else None
            )
        else:
            self.ulip_model = None

        if quantizer_checkpoint and os.path.isfile(quantizer_checkpoint):
            load_checkpoint_with_diagnostics(self.quantizer, quantizer_checkpoint)
            loaded_quantizer = True
            print("Loaded ulip quantizer")
        else:
            warn("No ulip quantizer checkpoint provided, model not loaded!")
            loaded_quantizer = False

        # Ensure that quantizer is in eval mode
        self.quantizer.eval()

        self.is_loaded = loaded_quantizer

    @torch.no_grad()
    def get_pc_features(
        self,
        inp: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Get the point cloud features from the input data.
        This is used to get the features before tokenization.
        """
        points = inp["data"]
        if self.ulip_model is None:
            raise RuntimeError(
                "encoding a point cloud into ULIP features needs the ULIP-2 backbone, which is not "
                "loaded. It is Salesforce's model, published in the HF dataset repo SFXX/ulip: "
                "allow the download, or set OMNIDIMM_ULIP_CHECKPOINT to a local copy. "
                "(OMNIDIMM_ULIP_LOAD_ENCODER=0 disables it deliberately for output-only deployments — "
                "decoding ulip tokens, and therefore retrieval, needs only the quantizer.)"
            )
        from omnidimm.tokenizers.ulip.adapted_ulip.utils import utils as utils_file

        # Encode the point cloud to get features
        pc_features = utils_file.get_model(self.ulip_model).encode_pc(points)
        pc_features = pc_features / pc_features.norm(dim=-1, keepdim=True)
        ulip_features = pc_features[..., None, None]  # shape: (B, C, 1, 1)

        return ulip_features

    @torch.no_grad()
    def tokenize(
        self,
        inp: Dict[str, torch.Tensor],
    ) -> Tuple[torch.LongTensor, Optional[torch.Tensor]]:
        ulip_features = self.get_pc_features(inp)  # (B, C, 1, 1)

        tokens = self.quantizer.tokenize(ulip_features)  # (B, Q)

        tokens = tokens.flatten(start_dim=1).long()  # (B, N)

        return tokens, None

    @torch.no_grad()
    def decode_tokens(
        self,
        tokens: torch.LongTensor,  # (B, N)
    ) -> Dict[str, torch.Tensor]:
        # This is currently just decoding to the original features, NOT the point cloud.
        # I think this is the most reasonable thing to do, but we can change if needed.

        # Assume we get a squeezed tensor of tokens
        # So we need to unsqueeze to make an image-like output
        features_out = self.quantizer.decode_tokens(tokens[..., None, None])  # (B, C, 1, 1)

        return {"data": features_out}  # (B, C)
