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
"""
Model for any-to-any modality learning.

Code adapted from https://github.com/apple/ml-4m/blob/main/fourm/models/fm.py
"""

import math
import random
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig
from torch import nn
from torch.nn.parameter import Parameter

from ..utils.torch_utils import count_parameters

from .base import DecoderEmbedding
from .blocks import LayerNorm
from .embeddings.decoder import Dense3DDecoderEmbedding
from .embeddings.encoder import Dense3DEncoderEmbedding


class FourM(nn.Module):
    """4M model.

    Args:
        dim: Embedding dimension.
        encoder_depth: Number of encoder blocks.
        decoder_depth: Number of decoder blocks.
        drop_path_rate_encoder: Stochastic depth rate for encoder.
        drop_path_rate_decoder: Stochastic depth rate for decoder.
        shared_drop_path: If True, shares drop path between encoder and decoder.
        norm_layer: Normalization layer to be used.
        decoder_causal_mask: If True, decoder will use a causal mask for all tokens.
        decoder_sep_mask: If True, decoder attention is restricted to within each modality only.
        num_register_tokens: Number of register tokens.
        use_act_checkpoint: If True, use activation checkpoint for each block.
        share_modality_embeddings: If True, share modality embeddings across the encoder and decoder
            embedding modules.
        init_std: Standard deviation used to initialize encoder and decoder embeddings.
        encoder_block: Configuration of the encoder block.
        decoder_block: Configuration of the decoder block.
    """

    def __init__(
        self,
        modality_info: DictConfig,
        in_domains: List[str],
        out_domains: List[str],
        num_input_tokens: int,
        num_target_tokens: int,
        loss_type: str,
        dim: int,
        encoder_depth: int,
        decoder_depth: int,
        drop_path_rate_encoder: float,
        drop_path_rate_decoder: float,
        shared_drop_path: bool,
        norm_layer: DictConfig,
        decoder_causal_mask: bool,
        decoder_sep_mask: bool,
        num_register_tokens: int,
        use_act_checkpoint: bool,
        share_modality_embeddings: bool,
        init_std: float,
        encoder_block: DictConfig,
        decoder_block: DictConfig,
        dataset_multiplier: float = 1.0,
        share_multiview_positional_encoding: bool = False,
        flops_calculation: Literal["kaplan", "deepseek"] = "deepseek",
        mup_settings: Optional[DictConfig] = None,
        **kwargs,
    ):
        super().__init__()

        self.modality_info = modality_info
        self.num_input_tokens = num_input_tokens
        self.num_target_tokens = num_target_tokens
        self.loss_type = loss_type
        self.dataset_multiplier = dataset_multiplier

        self.dim = dim
        self.decoder_causal_mask = decoder_causal_mask
        self.decoder_sep_mask = decoder_sep_mask
        self.init_std = init_std
        self.use_act_checkpoint = use_act_checkpoint
        self.num_register_tokens = num_register_tokens
        self.mup_settings = mup_settings

        if self.mup_settings is not None and self.mup_settings.use_mup:
            self.use_mup = True
            self.mup_input_alpha = float(self.mup_settings.input_alpha)
            self.mup_output_alpha = float(self.mup_settings.output_alpha)
            self.mup_width_multiplier = float(self.mup_settings.width_multiplier)
        else:
            self.use_mup = False

        self.flops_calculation = flops_calculation

        self.unposed_mv_modalities = [
            k for k, v in self.modality_info.items() if v.get("unposed_multiview", False)
        ]

        # Encoder embeddings & init
        encoder_embeddings = {}
        for modality in in_domains:
            if self.modality_info[modality].encoder_embedding is not None:
                emb = instantiate(self.modality_info[modality].encoder_embedding, **kwargs)
                emb.init(dim_tokens=dim, init_std=self.init_std)
                encoder_embeddings[modality] = emb
        self.encoder_modalities = set(encoder_embeddings.keys())
        self.encoder_embeddings = nn.ModuleDict(encoder_embeddings)

        # Decoder embeddings & init
        decoder_embeddings = {}
        for modality in out_domains:
            if self.modality_info[modality].decoder_embedding is not None:
                emb = instantiate(self.modality_info[modality].decoder_embedding, **kwargs)
                emb.init(dim_tokens=dim, init_std=self.init_std)
                decoder_embeddings[modality] = emb
        self.decoder_modalities = set(decoder_embeddings.keys())
        self.decoder_embeddings = nn.ModuleDict(decoder_embeddings)

        # Share positional encoding across the multiview encoders and decoders
        if share_multiview_positional_encoding:
            self.share_multiview_positional_encoding()

        # Share modality embeddings across the encoder and decoder embedding modules
        if share_modality_embeddings:
            self.share_modality_embeddings()

        # Transformer encoder
        if shared_drop_path:
            dpr_encoder = [
                x.item()
                for x in torch.linspace(0, drop_path_rate_encoder, encoder_depth + decoder_depth)
            ][:encoder_depth]
        else:
            dpr_encoder = [
                x.item() for x in torch.linspace(0, drop_path_rate_encoder, encoder_depth)
            ]  # stochastic depth decay rule

        self.encoder = nn.ModuleList([
            instantiate(encoder_block, drop_path=dpr_encoder[i], block_depth=i + 1)
            for i in range(encoder_depth)
        ])
        self.encoder_norm = instantiate(norm_layer, normalized_shape=dim)

        # Transformer decoder
        if shared_drop_path:
            dpr_decoder = [
                x.item()
                for x in torch.linspace(0, drop_path_rate_decoder, encoder_depth + decoder_depth)
            ][encoder_depth:]
        else:
            dpr_decoder = [
                x.item() for x in torch.linspace(0, drop_path_rate_decoder, decoder_depth)
            ]  # stochastic depth decay rule

        # Projection of encoder tokens before adding the embeddings again
        self.decoder_proj_context = nn.Linear(dim, dim)

        self.decoder = nn.ModuleList([
            instantiate(decoder_block, drop_path=dpr_decoder[i], block_depth=i + 1)
            for i in range(decoder_depth)
        ])
        self.decoder_norm = instantiate(norm_layer, normalized_shape=dim)

        self.mask_token = Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.mask_token, std=self.init_std)

        # Additional register tokens that can be used by the encoder during fine-tuning
        if self.num_register_tokens > 0:
            logger.info(f"Using {self.num_register_tokens} register tokens.")
            self.register_tokens = Parameter(torch.zeros(1, self.num_register_tokens, dim))
            nn.init.normal_(self.register_tokens, std=self.init_std)
        else:
            self.register_tokens = None

        self.init_weights()

        self.flops_per_token = self.get_flops_per_token()

        self.set_model_param_variables()

    def share_multiview_positional_encoding(self):
        """Share positional encoding across the multiview encoders and decoders."""
        multiview_encoder_modalities = [
            mod
            for mod in self.encoder_modalities & self.decoder_modalities
            if (
                mod in self.encoder_embeddings
                and isinstance(self.encoder_embeddings[mod], Dense3DEncoderEmbedding)
            )
            or (
                mod in self.decoder_embeddings
                and isinstance(self.decoder_embeddings[mod], Dense3DDecoderEmbedding)
            )
        ]

        # Choose an anchor modality randomly
        random.shuffle(multiview_encoder_modalities)

        anchor_mod = multiview_encoder_modalities[0]
        if anchor_mod in self.encoder_embeddings:
            pos_emb = self.encoder_embeddings[anchor_mod].pos_emb
            if anchor_mod in self.decoder_embeddings:
                self.decoder_embeddings[anchor_mod].pos_emb = pos_emb
        else:
            pos_emb = self.decoder_embeddings[anchor_mod].pos_emb

        for mod in multiview_encoder_modalities[1:]:
            if mod in self.encoder_embeddings:
                self.encoder_embeddings[mod].pos_emb = pos_emb
            if mod in self.decoder_embeddings:
                self.decoder_embeddings[mod].pos_emb = pos_emb

    def share_modality_embeddings(self):
        """Share modality embeddings across the encoder and decoder embedding modules."""
        shared_modalities = self.encoder_modalities & self.decoder_modalities
        for mod in shared_modalities:
            self.decoder_embeddings[mod].mod_emb = self.encoder_embeddings[mod].mod_emb

    def init_weights(self):
        if self.mup_settings is not None and self.mup_settings.use_mup:
            # Init with mup settings
            self.init_weights_mup()
        else:
            self.init_weights_mae()

    @staticmethod
    def init_linear_layer(m, name):
        if "qkv" in name:
            # treat the weights of Q, K, V separately
            val = math.sqrt(6.0 / float(m.weight.shape[0] // 3 + m.weight.shape[1]))
            nn.init.uniform_(m.weight, -val, val)
        elif "kv" in name:
            # treat the weights of K, V separately
            val = math.sqrt(6.0 / float(m.weight.shape[0] // 2 + m.weight.shape[1]))
            nn.init.uniform_(m.weight, -val, val)
        else:
            nn.init.xavier_uniform_(m.weight)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)

    def init_weights_mae(self):
        """Weight initialization following MAE's initialization scheme"""

        for name, m in self.named_modules():
            # Skipping tokenizers to avoid reinitializing them
            if "tokenizer" in name:
                continue
            # Linear
            elif isinstance(m, nn.Linear):
                self.init_linear_layer(m=m, name=name)
            # LayerNorm
            elif isinstance(m, nn.LayerNorm) or isinstance(m, LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            # Embedding
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=self.init_std)
            # Conv2d
            elif isinstance(m, nn.Conv2d):
                if ".proj" in name:
                    # From MAE, initialize projection like nn.Linear (instead of nn.Conv2d)
                    w = m.weight.data
                    nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

    def init_weights_mup(self):
        assert self.mup_settings is not None and self.mup_settings.use_mup
        mup_std = self.mup_settings.mup_std
        width_mult = self.mup_settings.width_multiplier

        for name, m in self.named_modules():
            # Skipping tokenizers to avoid reinitializing them
            if "tokenizer" in name:
                continue

            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=mup_std)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm) or isinstance(m, LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                torch.nn.init.normal_(m.weight, mean=0.0, std=mup_std)

        for pn, p in self.named_parameters():
            # Skipping tokenizers to avoid reinitializing them
            if "tokenizer" in pn:
                continue

            # Adjust hidden weight initialization variance by 1 / mup_width_multiplier
            if (
                pn.endswith("qkv.weight")
                or pn.endswith("q.weight")
                or pn.endswith("kv.weight")
                or pn.endswith("fc1.weight")
                or pn.endswith("fc3.weight")
            ):
                torch.nn.init.normal_(
                    p,
                    mean=0.0,
                    std=mup_std / math.sqrt(width_mult),
                )
            # Output projections, we can separately change their variance if needed
            elif (
                pn.endswith("fc2.weight")
                or pn.endswith("proj.weight")
                or pn.endswith("decoder_proj_context.weight")
            ):
                torch.nn.init.normal_(
                    p,
                    mean=0.0,
                    std=mup_std / math.sqrt(width_mult),
                )

    def get_num_layers_encoder(self):
        return len(self.encoder)

    def get_num_layers_decoder(self):
        return len(self.decoder)

    def get_num_layers(self):
        return self.get_num_layers_encoder() + self.get_num_layers_decoder()

    def get_flops_per_token(self) -> float:
        n_layers = self.get_num_layers()
        d_model = self.dim

        # Standard formula (C = 6N)
        n_flops = 6 * 12 * n_layers * (d_model**2)

        logger.info(f"FLOPs per token (kaplan): {n_flops:,}")

        if self.flops_calculation == "deepseek":
            # Account for sequence length
            n_flops += 6 * 2 * self.get_num_layers_encoder() * d_model * self.num_input_tokens
            n_flops += 6 * 2 * self.get_num_layers_decoder() * d_model * self.num_target_tokens
            logger.info(f"FLOPs per token (deepseek): {n_flops:,}")

        return n_flops

    def set_model_param_variables(self):
        self.n_params_no_embedding = sum([
            count_parameters(self.encoder),
            count_parameters(self.encoder_norm),
            count_parameters(self.decoder_proj_context),
            count_parameters(self.decoder),
            count_parameters(self.decoder_norm),
        ])

        self.n_embedding_params = sum([
            count_parameters(self.encoder_embeddings),
            count_parameters(self.decoder_embeddings),
        ])

        self.n_params = self.n_params_no_embedding + self.n_embedding_params

        logger.info(
            f"Number of model parameters (no embeddings): {self.n_params_no_embedding / 1e6:_} M"
        )
        logger.info(f"Number of model parameters (with embeddings): {self.n_params / 1e6:_} M")

    def compile(self, **kwargs):
        # Wrap the full model forward, not a sub-region. The previous attempts
        # (compile of forward_core only, or per-block compile) created
        # compile-boundary / FSDP2-hook mismatches that surfaced as random
        # heap-corruption SIGSEGVs mid-training. The original code path that
        # successfully completed full training compiled the whole model — we
        # restore that here. nn.Module.compile() does `torch.compile(self)`.
        logger.info("Compiling full model with torch.compile()...")
        super().compile(**kwargs)

    @torch.jit.ignore  # type: ignore
    def no_weight_decay(self):
        no_wd_set = set()

        for mod, emb_module in self.encoder_embeddings.items():
            if hasattr(emb_module, "no_weight_decay"):
                to_skip = emb_module.no_weight_decay()  # type: ignore
                to_skip = set([f"encoder_embeddings.{mod}.{name}" for name in to_skip])
                no_wd_set = no_wd_set | to_skip

        for mod, emb_module in self.decoder_embeddings.items():
            if hasattr(emb_module, "no_weight_decay"):
                to_skip = emb_module.no_weight_decay()  # type: ignore
                to_skip = set([f"decoder_embeddings.{mod}.{name}" for name in to_skip])
                no_wd_set = no_wd_set | to_skip

        return no_wd_set

    def cat_encoder_tensors(
        self, mod_dict: Dict[str, Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate encoder tensors from different modalities.

        Args:
            mod_dict (dict): A dictionary containing information for each modality.
                             Expected keys for each modality are 'x' (input tokens),
                             'emb' (embeddings), 'input_mask', etc.

        Returns:
            tuple:
                - encoder_tokens_all (torch.Tensor): Concatenated encoder tokens from all
                    modalities. Shape (B, O, D) where O is the total number of all encoder tokens.
                - emb_all (torch.Tensor): Concatenated encoder embeddings from all modalities.
                    Shape (B, O, D)
                - encoder_mask_all (torch.Tensor): Concatenated boolean masks indicating which
                    tokens are part of the encoder input (set to 0 for valid tokens, 1 otherwise).
                    Shape (B, O)
                - mod_mask_all (torch.Tensor): Concatenated integer mask marking the modality type
                    for each encoder token. Shape (B, O)
        """

        encoder_tokens_all = []
        emb_all = []
        encoder_mask_all = []
        mod_mask_all = []

        for mod, d in mod_dict.items():
            encoder_tokens_all.append(d["x"])
            emb_all.append(d["emb"])
            encoder_mask_all.append(d["input_mask"])
            mod_mask_all.append(
                torch.full_like(d["input_mask"], self.modality_info[mod]["id"], dtype=torch.int16)
            )

        encoder_tokens_all = torch.cat(encoder_tokens_all, dim=1)
        emb_all = torch.cat(emb_all, dim=1)
        encoder_mask_all = torch.cat(encoder_mask_all, dim=1)
        mod_mask_all = torch.cat(mod_mask_all, dim=1)

        return encoder_tokens_all, emb_all, encoder_mask_all, mod_mask_all

    def cat_decoder_tensors(
        self, mod_dict: Dict[str, Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate decoder tensors from different modalities.

        Args:
            mod_dict (dict): A dictionary containing information for each modality.
                Expected keys for each modality include 'x' (input tokens),
                'ids' (target IDs), 'emb' (embeddings), 'target_mask',
                'decoder_attention_mask', etc.


        Returns:
            tuple:
                - decoder_tokens_all (torch.Tensor): Concatenated decoder tokens from all
                    modalities. Shape (B, P, D) where P is the total number of all decoder tokens.
                - emb_all (torch.Tensor): Concatenated decoder embeddings from all modalities.
                    Shape (B, P, D)
                - decoder_mask_all (torch.Tensor): Concatenated boolean masks indicating which
                    tokens are part of the decoder input / target (set to 0 for valid tokens,
                    1 otherwise). Shape (B, P)
                - target_ids_all (torch.Tensor): Concatenated target IDs from all modalities.
                    Shape (B, P)
                - attention_mask_all (torch.Tensor): Concatenated attention masks in compressed
                    format, needs to be passed to adapt_decoder_attention_mask() to obtain the
                    final attention mask. Shape (B, P)
                - mod_mask_all (torch.Tensor): Concatenated integer mask marking the modality type
                    for each decoder token. Shape (B, P)
        """

        decoder_tokens_all = []
        target_ids_all = []
        emb_all = []
        decoder_mask_all = []
        attention_mask_all = []
        mod_mask_all = []

        # Shuffle order in which modalities are provided (useful for modality causal mask)
        mod_dict = {mod: d for mod, d in random.sample(list(mod_dict.items()), len(mod_dict))}

        for mod, d in mod_dict.items():
            if self.modality_info[mod]["type"] in [
                "seq",
                "seq_token",
                "seq_text",
                "input_only_seq_token",
            ]:
                # Important: This makes the assumption that the target sequence appears sequentially
                # before sorting / gathering
                decoder_tokens_all.append(d["x"][:, :-1])
                target_ids_all.append(d["ids"][:, 1:])  # Shifted left
                emb_all.append(d["emb"][:, :-1])
                # Logical or with left shifting removes the last unmasked position
                decoder_mask_all.append(
                    torch.logical_or(d["target_mask"][:, 1:], d["target_mask"][:, :-1])
                )
                # Add attention mask ids
                attention_mask_all.append(d["decoder_attention_mask"][:, :-1])
                mod_mask_all.append(
                    torch.full_like(
                        d["ids"][:, :-1], self.modality_info[mod]["id"], dtype=torch.int16
                    )
                )
            else:
                # Important: For 2d / image modalities, the decoder input tokens are
                # replaced by the mask token
                decoder_tokens_all.append(
                    torch.zeros_like(d["x"]) + self.mask_token
                )  # Replace x by mask token
                target_ids_all.append(d["ids"])
                emb_all.append(d["emb"])
                decoder_mask_all.append(d["target_mask"])
                attention_mask_all.append(d["decoder_attention_mask"])
                mod_mask_all.append(
                    torch.full_like(d["ids"], self.modality_info[mod]["id"], dtype=torch.int16)
                )

        decoder_tokens_all = torch.cat(decoder_tokens_all, dim=1)
        emb_all = torch.cat(emb_all, dim=1)
        decoder_mask_all = torch.cat(decoder_mask_all, dim=1)
        target_ids_all = torch.cat(target_ids_all, dim=1)
        attention_mask_all = torch.cat(attention_mask_all, dim=1)
        mod_mask_all = torch.cat(mod_mask_all, dim=1)

        return (
            decoder_tokens_all,
            emb_all,
            decoder_mask_all,
            target_ids_all,
            attention_mask_all,
            mod_mask_all,
        )

    def forward_mask_encoder(
        self, mod_dict: Dict[str, Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenates and mask encoder tensors based on provided modality information.

        This function consolidates encoder tokens from multiple modalities, then selects a
        specified number of them based on modality information (i.e. masking).

        Args:
            mod_dict (dict): Dictionary containing tensors for different modalities.
                            It is expected to have keys for each modality and values
                            containing the modalities' associated tensors.

        Returns:
            tuple:
                - encoder_tokens (torch.Tensor): Selected encoder tokens from all modalities.
                    Shape (B, N, D) where N is the number of selected encoder tokens.
                - encoder_emb (torch.Tensor): Corresponding embeddings for encoder tokens.
                    Shape (B, N, D)
                - encoder_mask (torch.Tensor): A boolean mask indicating which encoder tokens are
                    valid (set to 0 for valid tokens, 1 otherwise). Shape (B, 1, N)
                - mod_mask (torch.Tensor): An integer mask marking the modality type for each
                    encoder token (with -1 indicating unassigned pad tokens). Shape (B, N)

        Notes:
            - If `num_register_tokens` is set and greater than 0, register tokens are added at the
            beginning of the sequence.
        """
        B = list(mod_dict.values())[0]["tensor"].shape[0]

        encoder_tokens_all, emb_all, encoder_mask_all, mod_mask_all = self.cat_encoder_tensors(
            mod_dict
        )

        # Add arange multiplied by small constant to mask so they get sorted in a deterministic way
        mask_arange = (
            torch.arange(encoder_mask_all.shape[1], device=encoder_mask_all.device).unsqueeze(0)
            * 1e-6
        )
        ids_shuffle = torch.argsort(encoder_mask_all + mask_arange, dim=1)
        ids_keep = ids_shuffle[:, : self.num_input_tokens]

        encoder_tokens = torch.gather(
            encoder_tokens_all,
            dim=1,
            index=repeat(ids_keep, "b n -> b n d", d=encoder_tokens_all.shape[2]),
        )
        encoder_emb = torch.gather(
            emb_all, dim=1, index=repeat(ids_keep, "b n -> b n d", d=emb_all.shape[2])
        )
        encoder_mask = torch.gather(encoder_mask_all, dim=1, index=ids_keep)
        mod_mask = torch.gather(mod_mask_all, dim=1, index=ids_keep)

        if self.register_tokens is not None:
            register_tokens = repeat(self.register_tokens, "() n d -> b n d", b=B)
            # We add register tokens at the beginning of the sequence
            encoder_tokens = torch.cat([register_tokens, encoder_tokens], dim=1)
            encoder_emb = torch.cat([torch.zeros_like(register_tokens), encoder_emb], dim=1)
            encoder_mask = torch.cat(
                [
                    torch.zeros(
                        (B, register_tokens.shape[1]), dtype=torch.bool, device=encoder_mask.device
                    ),
                    encoder_mask,
                ],
                dim=1,
            )
            mod_mask = torch.cat(
                [
                    torch.full(
                        (B, register_tokens.shape[1]), -1, dtype=torch.int16, device=mod_mask.device
                    ),
                    mod_mask,
                ],
                dim=1,
            )

        encoder_tokens[encoder_mask] = 0.0
        encoder_emb[encoder_mask] = 0.0
        mod_mask[encoder_mask] = -1
        # Mask could be of shape 'b n1 n2' but not needed for masked_fill
        # This means this mask can then be re-used for decoder cross-attention
        encoder_mask = rearrange(encoder_mask, "b n2 -> b 1 n2")

        return encoder_tokens, encoder_emb, encoder_mask, mod_mask

    def forward_mask_decoder(
        self, mod_dict: Dict[str, Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenates and mask decoder tensors based on provided modality information.

        This function consolidates decoder tokens from multiple modalities, selects a specified
        number of them based on modality information, and applies appropriate masking.

        Args:
            mod_dict (dict): Dictionary containing tensors for different modalities.
                            It is expected to have keys for each modality and values
                            containing the modalities' associated tensors.

        Returns:
            tuple:
                - decoder_tokens (torch.Tensor): Selected decoder tokens from all modalities.
                    Shape (B, M, D) where M is the number of selected decoder tokens.
                - decoder_emb (torch.Tensor): Corresponding embeddings for decoder tokens.
                    Shape (B, M, D)
                - decoder_mask (torch.Tensor): A boolean mask indicating which decoder tokens are
                    valid (set to 0 for valid tokens, 1 otherwise). Shape (B, 1, M)
                - target_ids (torch.Tensor): IDs of the target tokens corresponding to the decoder
                    tokens. Shape (B, M)
                - decoder_attention_mask (torch.Tensor): Mask for the decoder self-attention layers.
                    Shape (B, M, M)
                - mod_mask (torch.Tensor): An integer mask marking the modality type for each
                    decoder token (with -1 indicating unassigned pad tokens). Shape (B, M)
        """
        # decoder_mask and target_mask are equivalent, we rename it here to harmonize with
        # forward_mask_encoder
        (
            decoder_tokens_all,
            emb_all,
            decoder_mask_all,
            target_ids_all,
            decoder_attention_mask_all,
            mod_mask_all,
        ) = self.cat_decoder_tensors(mod_dict)

        # Add arange multiplied by small constant to mask so they get sorted in a deterministic way
        mask_arange = (
            torch.arange(decoder_mask_all.shape[1], device=decoder_mask_all.device).unsqueeze(0)
            * 1e-6
        )
        ids_shuffle = torch.argsort(decoder_mask_all + mask_arange, dim=1)
        ids_keep = ids_shuffle[:, : self.num_target_tokens]

        decoder_tokens = torch.gather(
            decoder_tokens_all,
            dim=1,
            index=repeat(ids_keep, "b n -> b n d", d=decoder_tokens_all.shape[2]),
        )
        decoder_emb = torch.gather(
            emb_all, dim=1, index=repeat(ids_keep, "b n -> b n d", d=emb_all.shape[2])
        )
        decoder_mask = torch.gather(decoder_mask_all, dim=1, index=ids_keep)
        target_ids = torch.gather(target_ids_all, dim=1, index=ids_keep)
        decoder_attention_mask = torch.gather(decoder_attention_mask_all, dim=1, index=ids_keep)
        mod_mask = torch.gather(mod_mask_all, dim=1, index=ids_keep)

        decoder_tokens[decoder_mask] = 0.0
        decoder_emb[decoder_mask] = 0.0
        target_ids[decoder_mask] = 0
        decoder_attention_mask = self.adapt_decoder_attention_mask(decoder_attention_mask, mod_mask)
        mod_mask[decoder_mask] = -1

        # This means this mask can then be re-used for decoder cross-attention
        decoder_mask = rearrange(decoder_mask, "b n2 -> b 1 n2")

        return (
            decoder_tokens,
            decoder_emb,
            decoder_mask,
            target_ids,
            decoder_attention_mask,
            mod_mask,
        )

    def adapt_decoder_attention_mask(
        self, decoder_attention_mask: torch.Tensor, mod_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Transforms the compressed decoder attention mask to a full attention mask based on the
        specified constraints.

        Args:
            decoder_attention_mask (torch.Tensor): Initial attention mask indicating attention
                constraints. Shape (B, M) where M is the number of the decoder tokens.
            mod_mask (torch.Tensor, optional): Modality mask to separate attention masks per
                modality. Shape (B, M)

        Returns:
            torch.Tensor: Adapted attention mask. Shape (B, M, M) where M is the number of the
                decoder tokens.
        """
        B, N = decoder_attention_mask.shape

        if self.decoder_causal_mask:
            # For causal mode, tokens can only attend to preceding tokens and themselves.
            causal_mask = torch.ones(
                (N, N), dtype=torch.bool, device=decoder_attention_mask.device
            ).triu(1)
            causal_mask = repeat(causal_mask, "n1 n2 -> b n1 n2", b=B)
            adapted_attention_mask = causal_mask
        else:
            # Cumulatively sum the attention mask to determine token-wise attention behavior.
            # Examples:
            # Mask [4, 0, 0, 0] -> Cumsum: [4, 4, 4, 4] -> All tokens attend to each other.
            # Mask [1, 1, 1, 1] -> Cumsum: [1, 2, 3, 4] -> Strict autoregressive behavior.
            # Mask [2, 0, 1, 1] -> Cumsum: [2, 2, 3, 4] -> Tokens 1 and 2 attend to each other,
            #   token 3 attends to tokens 1-3, and token 4 to all.
            attention_arange = torch.arange(N, device=decoder_attention_mask.device)
            attention_arange = repeat(attention_arange, "n2 -> b n1 n2", b=B, n1=N)
            cumsum_mask = torch.cumsum(decoder_attention_mask, dim=-1)
            cumsum_mask = rearrange(cumsum_mask, "b n -> b n 1")
            adapted_attention_mask = attention_arange >= cumsum_mask

        if self.decoder_sep_mask:
            # Separate attention between tokens based on their modality using mod_mask.
            sep_mask = repeat(mod_mask, "b n2 -> b n1 n2", n1=N) != repeat(
                mod_mask, "b n1 -> b n1 n2", n2=N
            )
            adapted_attention_mask = adapted_attention_mask | sep_mask

        return adapted_attention_mask

    def forward_encoder(self, x: torch.Tensor, encoder_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass for the encoder.

        Args:
            x (torch.Tensor): Encoder input tokens. Shape (B, N, D) where N is the number of
                encoder tokens.
            encoder_mask (torch.Tensor): Encoder mask indicating which tokens are valid
                (set to 0 for valid tokens, 1 otherwise). Shape (B, 1, N)

        Returns:
            torch.Tensor: Encoder output. Shape (B, N, D)
        """

        for blk in self.encoder:
            x = blk(x, mask=encoder_mask)

        x = self.encoder_norm(x)

        return x

    def forward_decoder(
        self,
        y: torch.Tensor,
        context: torch.Tensor,
        encoder_mask: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for the decoder.

        Args:
            y (torch.Tensor): Decoder input tokens. Shape (B, M, D).
            context (torch.Tensor): Context for the decoder (i.e. encoder output). Shape (B, N, D).
            encoder_mask (torch.Tensor): Encoder mask indicating which tokens are valid
                (set to 0 for valid tokens, 1 otherwise). Shape (B, 1, N).
            decoder_attention_mask (torch.Tensor): Decoder attention mask. Shape (B, M, M).

        Returns:
            torch.Tensor: Decoder output. Shape (B, M, D).
        """

        for blk in self.decoder:
            y = blk(y, context, sa_mask=decoder_attention_mask, xa_mask=encoder_mask)

        y = self.decoder_norm(y)

        return y

    @torch.compiler.disable()
    def forward_logits(
        self,
        y: torch.Tensor,
        decoder_mod_dict: Dict[str, Dict[str, DecoderEmbedding]],
        decoder_mod_mask: torch.Tensor,
        return_all_logits: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward computation of logits for each modality.

        Args:
            y (torch.Tensor): Decoder output. Shape (B, M, D).
            decoder_mod_dict (dict): Dictionary containing tensor information for each modality in
                the decoder.
            decoder_mod_mask (torch.Tensor): Integer mask indicating which tokens belong to which
                modality. Shape (B, M).

        Returns:
            Dict[str, torch.Tensor]: Dictionary of logits for each modality.
        """

        mod_logits = {}
        for mod, d in decoder_mod_dict.items():
            idx = self.modality_info[mod]["id"]
            if return_all_logits:
                logits = self.decoder_embeddings[mod].forward_logits(y)  # type: ignore
            else:
                logits = self.decoder_embeddings[mod].forward_logits(
                    y[decoder_mod_mask == idx]
                )  # type: ignore
            mod_logits[mod] = logits
        return mod_logits

    @torch.compiler.disable()
    def forward_loss(
        self,
        y: torch.Tensor,
        target_ids: torch.Tensor,
        decoder_mod_dict: Dict[str, Any],
        decoder_mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Computes the loss based on the specified loss type.

        Args:
            y (torch.Tensor): Decoder output. Shape (B, M, D).
            target_ids (torch.Tensor): Ground truth token IDs. Shape (B, M).
            decoder_mod_dict (dict): Dictionary containing tensor information for each modality
                in the decoder.
            decoder_mod_mask (torch.Tensor): Integer mask indicating which tokens belong to which
                modality. Shape (B, M).

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor]]: Total loss and dictionary of loss
                for each modality.
        """
        if self.loss_type in ["mod", "modality"]:
            loss, mod_loss = self.forward_mod_loss(
                y, target_ids, decoder_mod_dict, decoder_mod_mask
            )
        elif self.loss_type == "token":
            loss, mod_loss = self.forward_token_loss(
                y, target_ids, decoder_mod_dict, decoder_mod_mask
            )
        else:
            raise ValueError(f"Invalid loss type {self.loss_type}")

        return loss, mod_loss

    @torch.compiler.disable()
    def forward_mod_loss(
        self,
        y: torch.Tensor,
        target_ids: torch.Tensor,
        decoder_mod_dict: Dict[str, Any],
        decoder_mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Computes the modality-wise loss.

        Args:
            y (torch.Tensor): Decoder tokens. Shape (B, M, D).
            target_ids (torch.Tensor): Ground truth token IDs. Shape (B, M).
            decoder_mod_dict (dict): Dictionary containing tensor information for each modality
                in the decoder.
            decoder_mod_mask (torch.Tensor): Mask indicating which tokens belong to which modality.
                Shape (B, M).

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor]]: Total modality loss and dictionary of
                loss for each modality.
        """
        mod_loss = {}
        for mod in decoder_mod_dict.keys():
            idx = self.modality_info[mod]["id"]
            logits = self.decoder_embeddings[mod].forward_logits(y[decoder_mod_mask == idx])
            if logits.numel() == 0:
                # If there are no logits / targets, set mod_loss to 0
                mod_loss[mod] = torch.zeros(1, device=logits.device)
            else:
                loss = F.cross_entropy(
                    logits, target_ids[decoder_mod_mask == idx].long(), reduction="mean"
                )
                mod_loss[mod] = loss

        loss = sum(mod_loss.values()) / len(mod_loss)
        assert isinstance(loss, torch.Tensor)

        return loss, mod_loss

    @torch.compiler.disable()
    def forward_token_loss(
        self,
        y: torch.Tensor,
        target_ids: torch.Tensor,
        decoder_mod_dict: Dict[str, Any],
        decoder_mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Computes the token-wise loss.

        Args:
            y (torch.Tensor): Decoder tokens. Shape (B, M, D).
            target_ids (torch.Tensor): Ground truth token IDs. Shape (B, M).
            decoder_mod_dict (dict): Dictionary containing tensor information for each modality
                in the decoder.
            decoder_mod_mask (torch.Tensor): Mask indicating which tokens belong to which modality.
                Shape (B, M).

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor]]: Total token loss and dictionary of loss
                for each modality.
        """
        mod_loss = {}
        mod_count = {}

        for mod, d in decoder_mod_dict.items():
            idx = self.modality_info[mod]["id"]
            logits = self.decoder_embeddings[mod].forward_logits(
                y[decoder_mod_mask == idx]
            )  # type: ignore
            if logits.numel() == 0:
                # If there are no logits / targets, set mod_loss to 0
                mod_loss[mod] = torch.zeros(1, device=logits.device)
                mod_count[mod] = 0
            else:
                loss = F.cross_entropy(
                    logits, target_ids[decoder_mod_mask == idx].long(), reduction="mean"
                )
                mod_loss[mod] = loss
                mod_count[mod] = logits.numel()

        loss = sum([mod_loss[mod] * mod_count[mod] for mod in mod_loss.keys()]) / sum(
            mod_count.values()
        )

        return loss, mod_loss  # type: ignore

    def forward_core(
        self,
        encoder_tokens,
        encoder_emb,
        encoder_mask,
        decoder_tokens,
        decoder_emb,
        decoder_attention_mask,
    ):
        # Encoder
        x = encoder_tokens + encoder_emb

        if self.use_mup:
            # muP alpha input scaling for encoder input
            x = x * self.mup_input_alpha

        x = self.forward_encoder(x, encoder_mask=encoder_mask)

        # Decoder
        context = self.decoder_proj_context(x) + encoder_emb
        y = decoder_tokens + decoder_emb

        if self.use_mup:
            # muP alpha input scaling for decoder input
            y = y * self.mup_input_alpha

        y = self.forward_decoder(
            y, context, encoder_mask=encoder_mask, decoder_attention_mask=decoder_attention_mask
        )

        if self.use_mup:
            # Output logits scaling for muP
            # Scaling here is ok I think, and also simplifies things
            # From https://github.com/EleutherAI/nanoGPT-mup
            y = y * (self.mup_output_alpha / self.mup_width_multiplier)

        return y

    def forward(
        self,
        mod_dict: Dict[str, Dict[str, DecoderEmbedding]],
        return_logits: bool = False,
    ) -> Union[Dict[str, torch.Tensor], Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Forward pass for the model.

        Args:
            mod_dict (Dict[str, Dict[str, torch.Tensor]]): Dictionary containing the tensors, masks,
                and other info for each modality.
                - mod_dict[modality_name]["tensor_name"]: Shape can vary based on tensor_name and
                    modality.
            return_logits (bool, optional): If True, return the logits. Default is False.

        Returns:
            Union[dict, tuple]:
                - If return_logits is True: Dictionary of logits for each modality.
                - Otherwise: Tuple containing the total loss and dictionary of loss
                    for each modality.
        """

        # Mod dicts
        encoder_mod_dict = {
            mod: self.encoder_embeddings[mod](d)
            for mod, d in mod_dict.items()
            if mod in self.encoder_embeddings
        }
        encoder_tokens, encoder_emb, encoder_mask, encoder_mod_mask = self.forward_mask_encoder(
            encoder_mod_dict
        )

        decoder_mod_dict = {
            mod: self.decoder_embeddings[mod].forward_embed(d)  # type: ignore
            for mod, d in mod_dict.items()
            if mod in self.decoder_embeddings
        }
        (
            decoder_tokens,
            decoder_emb,
            _,
            target_ids,
            decoder_attention_mask,
            decoder_mod_mask,
        ) = self.forward_mask_decoder(decoder_mod_dict)

        y = self.forward_core(
            encoder_tokens,
            encoder_emb,
            encoder_mask,
            decoder_tokens,
            decoder_emb,
            decoder_attention_mask,
        )

        # Logits
        if return_logits:
            mod_logits = self.forward_logits(
                y, decoder_mod_dict, decoder_mod_mask, return_all_logits=True
            )
            return mod_logits

        # Loss
        loss, mod_loss = self.forward_loss(y, target_ids, decoder_mod_dict, decoder_mod_mask)

        return loss, mod_loss

    def freeze_encoder(self, freeze_embeddings=True):
        for param in self.encoder.parameters():
            param.requires_grad = False

        for param in self.encoder_norm.parameters():
            param.requires_grad = False

        if freeze_embeddings:
            for param in self.encoder_embeddings.parameters():
                param.requires_grad = False

    def freeze_encoder_except_specific_embeddings(self, frozen_embedding_domain):
        frozen_embedding_domain = frozen_embedding_domain.split("-")
        for param in self.encoder.parameters():
            param.requires_grad = False

        for param in self.encoder_norm.parameters():
            param.requires_grad = False

        for name, param in self.encoder_embeddings.named_parameters():
            if name.split(".")[0] in frozen_embedding_domain:
                param.requires_grad = False

    def unfreeze_encoder(self, unfreeze_embeddings=True):
        for param in self.encoder.parameters():
            param.requires_grad = True

        for param in self.encoder_norm.parameters():
            param.requires_grad = True

        if unfreeze_embeddings:
            for param in self.encoder_embeddings.parameters():
                param.requires_grad = True

    def freeze_decoder(self, freeze_embeddings=True):
        for param in self.decoder.parameters():
            param.requires_grad = False

        for param in self.decoder_norm.parameters():
            param.requires_grad = False

        if freeze_embeddings:
            for param in self.decoder_embeddings.parameters():
                param.requires_grad = False

    def freeze_decoder_except_specific_embeddings(self, frozen_embedding_domain):
        frozen_embedding_domain = frozen_embedding_domain.split("-")
        for param in self.decoder.parameters():
            param.requires_grad = False

        for param in self.decoder_norm.parameters():
            param.requires_grad = False

        for name, param in self.decoder_embeddings.named_parameters():
            if name.split(".")[0] in frozen_embedding_domain:
                param.requires_grad = False

    def unfreeze_decoder(self, unfreeze_embeddings=True):
        for param in self.decoder.parameters():
            param.requires_grad = True

        for param in self.decoder_norm.parameters():
            param.requires_grad = True

        if unfreeze_embeddings:
            for param in self.decoder_embeddings.parameters():
                param.requires_grad = True

    def freeze_shared_params(self):
        self.freeze_encoder(freeze_embeddings=False)
        self.freeze_decoder(freeze_embeddings=False)

    def freeze_params_except_specific_embeddings(self, frozen_embedding_domain):
        self.freeze_encoder_except_specific_embeddings(
            frozen_embedding_domain=frozen_embedding_domain
        )
        self.freeze_decoder_except_specific_embeddings(
            frozen_embedding_domain=frozen_embedding_domain
        )

    def unfreeze_shared_params(self):
        self.unfreeze_encoder(unfreeze_embeddings=False)
        self.unfreeze_decoder(unfreeze_embeddings=False)

    def unfreeze_all(self):
        self.unfreeze_encoder(unfreeze_embeddings=True)
        self.unfreeze_decoder(unfreeze_embeddings=True)
