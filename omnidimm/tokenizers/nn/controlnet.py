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
ControlNet model.

Controlnet code from https://github.com/apple/ml-4m/blob/main/fourm/vq/models/controlnet.py
create_model function from https://github.com/apple/ml-4m/blob/main/fourm/vq/models/lm_models.py
VQControlNet from https://github.com/apple/ml-4m/blob/main/fourm/vq/vqvae.py
"""

import copy
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin
from diffusers.models.controlnet import ControlNetModel, zero_module
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.unets.unet_2d_blocks import UNetMidBlock2D, get_up_block
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
from einops import rearrange, repeat
from torch.nn.parameter import Parameter

from omnidimm.utils.distributed import pprint
from omnidimm.utils.misc import to_2tuple

from .schedulers import PipelineCond, PNDMScheduler
from .vqvae import VQ


class VQControlNet(VQ):
    """VQControlNet model = simple pertrained encoder + a ControlNet decoder conditioned on tokens.

    Args:
        sd_path: Path to the Stable Diffusion weights for training the ControlNet.
        image_size_sd: Stable diffusion input image size. Defaults to image_size.
            Change this to the image size that Stable Diffusion is trained on.
        pretrained_cn: Whether to use pretrained Stable Diffusion weights for the control model.
        cls_free_guidance_dropout: Dropout probability for classifier-free guidance.
        masked_cfg: Whether or not to randomly mask out conditioning tokens.
          cls_free_guidance_dropout must be > 0.0 for this to have any effect, and
          decides how often masking is performed. E.g. with 0.5, half of the time
          the conditioning tokens will be randomly masked, and half the time they
          will be kept as is.
        masked_cfg_low: Lower bound of number of tokens to mask out.
        masked_cfg_high: Upper bound of number of tokens to mask out (inclusive).
          Defaults to total number of tokens (H_Q * W_Q) if it is set to None.
        enable_xformer: Enables xFormers.
        adapter: Path to the adapter model weights. The adapter model is initialy trained to map
            the tokens to a VAE latent-like representation. Then the output of the adapter model
            is passed as the condition to train the ControlNet.
            By default there is no adapter usage.
        config: Dictionary containing the model configuration. Only used when loading
            from Huggingface Hub. Ignore otherwise.
    """

    def __init__(
        self,
        sd_path: str = "runwayml/stable-diffusion-v1-5",
        image_size_sd: Optional[int] = None,
        pretrained_cn: bool = False,
        cls_free_guidance_dropout: float = 0.0,
        masked_cfg: bool = False,
        masked_cfg_low: int = 0,
        masked_cfg_high: Optional[int] = None,
        enable_xformer: bool = False,
        adapter: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        *args,
        **kwargs,
    ):
        if config is not None:
            config = copy.deepcopy(config)
            self.__init__(**config)
            return
        # Don't want to load the weights just yet
        self.original_ckpt_path = kwargs.get("ckpt_path", None)
        kwargs["ckpt_path"] = None
        super().__init__(*args, **kwargs)
        self.ckpt_path = self.original_ckpt_path

        if cls_free_guidance_dropout > 0.0:
            self.cfg_dist = torch.distributions.Bernoulli(probs=cls_free_guidance_dropout)
        else:
            self.cfg_dist = None
        self.masked_cfg = masked_cfg
        self.masked_cfg_low = masked_cfg_low
        self.masked_cfg_high = masked_cfg_high
        self.image_size_sd = self.image_size if image_size_sd is None else image_size_sd

        sd_pipeline = StableDiffusionPipeline.from_pretrained(sd_path)
        try:
            import xformers  # type: ignore # noqa

            XFORMERS_AVAILABLE = True
        except ImportError:
            pprint("xFormers not available")
            XFORMERS_AVAILABLE = False
        enable_xformer = enable_xformer and XFORMERS_AVAILABLE
        if enable_xformer:
            pprint("Enabling xFormer for Stable Diffusion")
            sd_pipeline.enable_xformers_memory_efficient_attention()

        self.decoder = getattr(controlnet, "controlnet")(
            in_channels=4,
            cond_channels=self.latent_dim,
            sd_pipeline=sd_pipeline,
            image_size=self.image_size_sd,
            pretrained_cn=pretrained_cn,
            enable_xformer=enable_xformer,
            adapter=adapter,
        )

        # Use the defualt controlnet pipeline both for training and generation
        self.noise_scheduler = PNDMScheduler(**sd_pipeline.scheduler.config)
        self.vae = sd_pipeline.vae
        self._freeze_vae()

        self.pipeline = PipelineCond(model=self.decoder, scheduler=self.noise_scheduler)

        # Load checkpoint
        if self.ckpt_path is not None:
            self.init_from_ckpt(self.ckpt_path, ignore_keys=self.ignore_keys)

    def sample_mask(
        self, quant: torch.Tensor, low: int = 0, high: Optional[int] = None
    ) -> torch.Tensor:
        """Returns a mask of shape B H_Q W_Q, where True = masked-out, False = keep.

        Args:
            quant: Dequantized latent tensor of shape B D_Q H_Q W_Q
            low: Lower bound of number of tokens to mask out
            high: Upper bound of number of tokens to mask out (inclusive).
              Defaults to total number of tokens (H_Q * W_Q) if it is set to None.

        Returns:
            Boolean mask of shape B H_Q W_Q
        """
        B, _, H_Q, W_Q = quant.shape
        num_tokens = H_Q * W_Q
        high = high if high is not None else num_tokens

        zero_idxs = torch.randint(low=low, high=high + 1, size=(B,), device=quant.device)
        noise = torch.rand(B, num_tokens, device=quant.device)
        ids_arange_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        mask = torch.where(ids_arange_shuffle < zero_idxs.unsqueeze(1), 0, 1)
        mask = rearrange(mask, "b (h w) -> b h w", h=H_Q, w=W_Q).bool()

        return mask

    def decode_quant(
        self,
        quant: torch.Tensor,
        timesteps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        image_size: Optional[Union[Tuple[int, int], int]] = None,
        verbose: bool = False,
        vae_decode: bool = False,
        scheduler_timesteps_mode: str = "leading",
        prompt: Optional[Union[List[str], str]] = None,
        orig_res: Optional[Union[torch.LongTensor, Tuple[int, int]]] = None,
        guidance_scale: float = 0.0,
        cond_scale: float = 1.0,
    ) -> torch.Tensor:
        """Decodes quantized latent codes back to an image.

        Args:
            quant: Quantized latent code of shape B D_Q H_Q W_Q
            timesteps: Number of diffusion timesteps to use. Defaults to self.num_train_timesteps.
            generator: Random number generator to use for sampling.
                By default generations are stochastic.
            image_size: Image size to use for the diffusion pipeline.
                Defaults to decoder image size.
            verbose: Whether or not to print progress bar.
            vae_decode: If set to True decodes the latent output of stable diffusion
            scheduler_timesteps_mode: The mode to use for DDIMScheduler. One of `trailing`,
                `linspace`, `leading`. See https://arxiv.org/abs/2305.08891 for more details.
            prompt: the input prompts for controlnet.
            orig_res: The original resolution of the image to condition the diffusion on.
                Ignored if None. See SDXL https://arxiv.org/abs/2307.01952 for more details.
            guidance_scale: Classifier free guidance scale.
            cond_scale: Scale that is multiplied by the output of control model before being added
                to stable diffusion layers in controlnet.

        Returns:
            Decoded tensor of shape B C H W
        """
        dec = self.pipeline(
            quant,
            timesteps=timesteps,
            generator=generator,
            image_size=image_size,
            verbose=verbose,
            scheduler_timesteps_mode=scheduler_timesteps_mode,
            prompt=prompt,
            guidance_scale=guidance_scale,
            cond_scale=cond_scale,
        )

        if vae_decode:
            return self.vae_decode(dec)

        return dec

    def decode_tokens(self, tokens: torch.LongTensor, **kwargs) -> torch.Tensor:
        """See `decode_quant` for details on the optional args."""
        return super().decode_tokens(tokens, **kwargs)

    @torch.no_grad()
    def vae_encode(self, x: torch.Tensor):
        """Encodes the input image into vae latent representaiton.

        Args:
            x: Input images

        Returns:
           Encoded latent tensor of shape B C H W
        """
        z = self.vae.encode(x).latent_dist.sample()
        z = z * self.vae.config.scaling_factor
        return z

    @torch.no_grad()
    def vae_decode(self, x: torch.Tensor, clip: bool = True) -> torch.Tensor:
        """Decodes the vae latent representation into vae latent representaiton.

        Args:
            x: VAE latent representation
            clip: If set True clips the decoded image between -1 and 1.

        Returns:
           Decoded image of shape B C H W
        """
        x = self.vae.decode(x / self.vae.config.scaling_factor).sample
        if clip:
            x = torch.clip(x, min=-1, max=1)
        return x

    def autoencode(
        self,
        input_clean: torch.Tensor,
        timesteps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        image_size: Optional[Union[Tuple[int, int], int]] = None,
        verbose: bool = False,
        vae_decode: bool = False,
        scheduler_timesteps_mode: str = "leading",
        prompt: Optional[Union[List[str], str]] = None,
        orig_res: Optional[Union[torch.LongTensor, Tuple[int, int]]] = None,
        guidance_scale: float = 0.0,
        cond_scale: float = 1.0,
    ) -> torch.Tensor:
        """Autoencodes an input image tensor by encoding it, quantizing the latent code,
            and decoding it back to an image.

        Args:
            input_clean: Input image tensor of shape B C H W
              or B H W in case of semantic segmentation
            timesteps: Number of diffusion timesteps to use. Defaults to self.num_train_timesteps.
            scheduler: Scheduler to use for the diffusion pipeline.
                Defaults to the training scheduler.
            generator: Random number generator to use for sampling.
                By default generations are stochastic.
            image_size: Image size to use for the diffusion pipeline.
                Defaults to decoder image size.
            verbose: Whether or not to print progress bar.
            vae_decode: If set to True, decodes the latent output of stable diffusion
            scheduler_timesteps_mode: The mode to use for DDIMScheduler. One of `trailing`,
                `linspace`, `leading`. See https://arxiv.org/abs/2305.08891 for more details.
            prompt: the input prompts for controlnet.
            orig_res: The original resolution of the image to condition the diffusion on.
                Ignored if None. See SDXL https://arxiv.org/abs/2307.01952 for more details.
            guidance_scale: Classifier free guidance scale.
            cond_scale: Scale that is multiplied by the output of control model before being added
                to stable diffusion layers in controlnet.

        Returns:
            Reconstructed tensor of shape B C H W
        """
        quant, _, _ = self.encode(input_clean)
        dec = self.pipeline(
            quant,
            timesteps=timesteps,
            generator=generator,
            verbose=verbose,
            scheduler_timesteps_mode=scheduler_timesteps_mode,
            prompt=prompt,
            guidance_scale=guidance_scale,
            cond_scale=cond_scale,
        )

        if vae_decode:
            return self.vae_decode(dec)

        return dec

    def forward(
        self,
        input_clean: torch.Tensor,
        input_noised: torch.Tensor,
        timesteps: Union[torch.Tensor, float, int],
        cond_mask: Optional[torch.Tensor] = None,
        prompt: Optional[Union[List[str], str]] = None,
        orig_res: Optional[Union[torch.LongTensor, Tuple[int, int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the encoder, quantizer, and decoder.

        Args:
            input_clean: Clean input image tensor of shape B C H W
              or B H W in case of semantic segmentation. Used for encoding.
            input_noised: Noised input image tensor of shape B C H W. Used as
              input to the diffusion decoder.
            timesteps: Timesteps for conditioning the diffusion decoder on.
            cond_mask: Optional mask for the diffusion conditioning.
              True = masked-out, False = keep.
            prompt: ControlNet input prompt. Defaults to an empty string.
            orig_res: The original resolution of the image to condition the diffusion on.
                Ignored if None. See SDXL https://arxiv.org/abs/2307.01952 for more details.

        Returns:
            dec: Decoded image tensor of shape B C H W
            code_loss: Codebook loss
        """
        with torch.no_grad() if self.freeze_enc else nullcontext():
            quant, code_loss, _ = self.encode(input_clean)

        if cond_mask is None and self.cfg_dist is not None and self.training:
            # Create a random mask for each batch element. True = masked-out, False = keep
            B, _, H_Q, W_Q = quant.shape
            cond_mask = self.cfg_dist.sample(sample_shape=torch.Size((B,))).to(
                quant.device, dtype=torch.bool
            )
            cond_mask = repeat(cond_mask, "b -> b h w", h=H_Q, w=W_Q)
            if self.masked_cfg:
                mask = self.sample_mask(quant, low=self.masked_cfg_low, high=self.masked_cfg_high)
                cond_mask = mask * cond_mask

        dec = self.decoder(
            input_noised, timesteps, quant, cond_mask=cond_mask, orig_res=orig_res, prompt=prompt
        )
        return dec, code_loss

    def _freeze_vae(self):
        """Freezes VAE"""
        for param in self.vae.parameters():
            param.requires_grad = False


class ControlNetAdapterEmbedding(nn.Module):

    def __init__(
        self,
        conditioning_embedding_channels,
        adapter,
        conditioning_channels=3,
    ):
        super().__init__()

        self.adapter_model = create_model(
            in_channels=conditioning_channels,
            output_type="stats",
        )
        self._load_adapter(adapter)

        self.conv_out = zero_module(
            nn.Conv2d(8, conditioning_embedding_channels, kernel_size=3, padding=1)
        )

    def forward(self, conditioning):
        embedding = self.adapter_model(quant=conditioning)

        embedding = self.conv_out(embedding)

        return embedding

    def _load_adapter(self, path):
        ckpt = torch.load(path)["model"]
        for key in list(ckpt.keys()):
            if "vq_model" in key or "vae" in key:
                del ckpt[key]
        self.adapter_model.load_state_dict(ckpt)
        pprint("Loaded the adapter model")


class ControlNetConditioningEmbedding(nn.Module):

    def __init__(
        self,
        conditioning_embedding_channels,
        conditioning_channels=3,
        block_out_channels=(16, 32, 96, 256),
    ):
        super().__init__()

        self.conv_in = nn.Conv2d(
            conditioning_channels, block_out_channels[0], kernel_size=3, padding=1
        )

        self.blocks = nn.ModuleList([])

        for i in range(len(block_out_channels) - 1):
            channel_in = block_out_channels[i]
            channel_out = block_out_channels[i + 1]
            self.blocks.append(nn.Conv2d(channel_in, channel_in, kernel_size=3, padding=1))
            self.blocks.append(nn.Conv2d(channel_in, channel_out, kernel_size=3, padding=1))

        self.conv_out = zero_module(
            nn.Conv2d(
                block_out_channels[-1], conditioning_embedding_channels, kernel_size=3, padding=1
            )
        )

    def forward(self, conditioning):
        embedding = self.conv_in(conditioning)
        embedding = F.silu(embedding)

        for block in self.blocks:
            embedding = block(embedding)
            embedding = F.silu(embedding)

        embedding = self.conv_out(embedding)

        return embedding


class ControlnetCond(ModelMixin, ConfigMixin):
    def __init__(
        self,
        in_channels,
        cond_channels,
        sd_pipeline,
        image_size,
        freeze_params=True,
        block_out_channels=(320, 640, 1280, 1280),
        conditioning_embedding_out_channels=(32, 32, 96, 256),
        pretrained_cn=False,
        enable_xformer=False,
        adapter=None,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.cond_channels = cond_channels

        self.sd_pipeline = sd_pipeline
        self.unet = sd_pipeline.unet
        self.text_encoder = sd_pipeline.text_encoder
        self.tokenizer = sd_pipeline.tokenizer

        if pretrained_cn:
            self.controlnet = ControlNetModel.from_unet(
                self.unet, conditioning_embedding_out_channels=conditioning_embedding_out_channels
            )
            self.controlnet.conditioning_channels = cond_channels
            self.controlnet.config.conditioning_channels = cond_channels  # type: ignore
        else:
            self.controlnet = ControlNetModel(
                in_channels=in_channels,
                conditioning_channels=cond_channels,
                block_out_channels=block_out_channels,
                conditioning_embedding_out_channels=conditioning_embedding_out_channels,
                *args,
                **kwargs,
            )

        self.use_adapter = adapter is not None
        if adapter is not None:
            self.controlnet.controlnet_cond_embedding = ControlNetAdapterEmbedding(  # type: ignore
                conditioning_embedding_channels=self.controlnet.config.block_out_channels[0],
                adapter=adapter,
                conditioning_channels=cond_channels,
            )
        else:
            self.controlnet.controlnet_cond_embedding = ControlNetConditioningEmbedding(
                conditioning_embedding_channels=self.controlnet.config.block_out_channels[0],
                block_out_channels=self.controlnet.config.conditioning_embedding_out_channels,
                conditioning_channels=cond_channels,
            )

        if enable_xformer:
            pprint("xFormer enabled")
            self.unet.enable_xformers_memory_efficient_attention()
            self.controlnet.enable_xformers_memory_efficient_attention()

        self.empty_str_encoding = Parameter(self._encode_prompt(""), requires_grad=False)
        if freeze_params:
            self.freeze_params()

        self.sample_size = image_size // sd_pipeline.vae_scale_factor
        self.H, self.W = to_2tuple(self.sample_size)

    def forward(
        self,
        sample: torch.FloatTensor,  # Shape (B, C, H, W),
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: Optional[torch.Tensor] = None,  # Shape (B, D_C, H_C, W_C)
        cond_mask: Optional[
            torch.BoolTensor
        ] = None,  # Boolen tensor of shape (B, H_C, W_C). True for masked out pixels,
        prompt=None,
        unconditional=False,
        cond_scale=1.0,
        **kwargs,
    ):

        # Optionally mask out conditioning
        if cond_mask is not None:
            assert encoder_hidden_states is not None
            encoder_hidden_states = torch.where(
                cond_mask[:, None, :, :], 0.0, encoder_hidden_states
            )

        if not self.use_adapter:
            controlnet_cond = F.interpolate(encoder_hidden_states, (self.H, self.W), mode="nearest")
        else:
            controlnet_cond = F.interpolate(
                encoder_hidden_states, (self.H // 2, self.W // 2), mode="nearest"
            )

        # encoder_hidden_states is the propmp embedding in the controlnet model,
        # for now it's set to zeros.
        if prompt is None or unconditional:
            encoder_hidden_states = torch.cat(
                [self.empty_str_encoding] * sample.shape[0]  # type: ignore
            )
        else:
            encoder_hidden_states = self._encode_prompt(prompt)

        down_block_res_samples, mid_block_res_sample = self.controlnet(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=controlnet_cond,
            conditioning_scale=cond_scale,
            return_dict=False,
        )

        # TODO not the most efficient way
        if unconditional:
            down_block_res_samples = [torch.zeros_like(s) for s in down_block_res_samples]
            controlnet_cond = torch.zeros_like(controlnet_cond)

        noise_pred = self.unet(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
            return_dict=False,
        )[0]

        return noise_pred

    def freeze_params(self):
        for param in self.unet.parameters():
            param.requires_grad = False
        for param in self.text_encoder.parameters():
            param.requires_grad = False

    def unfreeze_params(self):
        for param in self.unet.parameters():
            param.requires_grad = True
        for param in self.text_encoder.parameters():
            param.requires_grad = True

    @torch.no_grad()
    def _encode_prompt(self, prompt):

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids

        if (
            hasattr(self.text_encoder.config, "use_attention_mask")
            and self.text_encoder.config.use_attention_mask
        ):
            attention_mask = text_inputs.attention_mask.to(self.device)
        else:
            attention_mask = None

        prompt_embeds = self.text_encoder(
            text_input_ids.to(self.device),
            attention_mask=attention_mask,
        )[0]

        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder.dtype, device=self.device)

        return prompt_embeds


def controlnet(*args, **kwargs):
    return ControlnetCond(
        flip_sin_to_cos=True,
        freq_shift=0,
        down_block_types=[
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ],
        only_cross_attention=False,
        block_out_channels=[320, 640, 1280, 1280],
        layers_per_block=2,
        downsample_padding=1,
        mid_block_scale_factor=1,
        act_fn="silu",
        norm_num_groups=32,
        norm_eps=1e-05,
        cross_attention_dim=768,
        attention_head_dim=8,
        num_attention_heads=None,
        use_linear_projection=False,
        class_embed_type=None,
        num_class_embeds=None,
        upcast_attention=False,
        resnet_time_scale_shift="default",
        projection_class_embeddings_input_dim=None,
        controlnet_conditioning_channel_order="rgb",
        conditioning_embedding_out_channels=[kwargs["cond_channels"], 32, 96, 256],
        global_pool_conditions=False,
        freeze_params=True,
        *args,
        **kwargs,
    )


class Token2VAE(nn.Module):
    def __init__(
        self,
        in_channels=32,
        output_type="stats",
        up_block_types=(
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
        ),
        block_out_channels=(256, 512),
        layers_per_block=2,
        norm_num_groups=32,
        act_fn="silu",
        vq_model=None,
        vae=None,
    ):
        super().__init__()

        assert output_type in [
            "stats",
            "sample",
        ], "`output_type` can be either of 'stats' or 'sample'"
        self.output_type = output_type
        out_channels = 4 if output_type == "sample" else 8

        self.layers_per_block = layers_per_block

        self.conv_in = nn.Conv2d(
            in_channels,
            block_out_channels[-1],
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.mid_block = None
        self.up_blocks = nn.ModuleList([])

        # mid
        self.mid_block = UNetMidBlock2D(
            in_channels=block_out_channels[-1],
            resnet_eps=1e-6,
            resnet_act_fn=act_fn,
            output_scale_factor=1,
            resnet_time_scale_shift="default",
            attention_head_dim=block_out_channels[-1],
            resnet_groups=norm_num_groups,
            temb_channels=None,  # type: ignore
        )

        # up
        reversed_block_out_channels = list(reversed(block_out_channels))
        output_channel = reversed_block_out_channels[0]
        for i, up_block_type in enumerate(up_block_types):
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]

            is_final_block = i == len(block_out_channels) - 1

            up_block = get_up_block(
                up_block_type,
                num_layers=self.layers_per_block + 1,
                in_channels=prev_output_channel,
                out_channels=output_channel,
                prev_output_channel=None,  # type: ignore
                add_upsample=not is_final_block,
                resnet_eps=1e-6,
                resnet_act_fn=act_fn,
                resnet_groups=norm_num_groups,
                attention_head_dim=output_channel,
                temb_channels=None,  # type: ignore
                resnet_time_scale_shift="group",
            )
            self.up_blocks.append(up_block)
            prev_output_channel = output_channel

        # out
        self.conv_norm_out = nn.GroupNorm(
            num_channels=block_out_channels[0], num_groups=norm_num_groups, eps=1e-6
        )
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, 3, padding=1)

        self.vq_model = vq_model
        self.vae = vae

    @torch.no_grad()
    def vae_encode(self, x):
        assert self.vae is not None, "VAE is not initialized"
        z = self.vae.encode(x).latent_dist
        if self.output_type == "sample":
            z = z.sample()
        else:
            z = torch.cat((z.mean, z.std), dim=1)
        z = z * self.vae.config.scaling_factor
        return z

    @torch.no_grad()
    def vae_decode(self, x, clip=True):
        assert self.vae is not None, "VAE is not initialized"
        x = self.sample(x)
        x = self.vae.decode(x / self.vae.config.scaling_factor).sample
        if clip:
            x = torch.clip(x, min=-1, max=1)
        return x

    def sample(self, x):
        if x.shape[1] == 4:
            return x
        mean, std = x.chunk(2, dim=1)
        x = mean + std * torch.randn_like(std)
        return x

    def forward(self, quant=None, image=None):

        if quant is None:
            assert image is not None, "Neither of `quant` or `image` are provided"
            assert self.vq_model is not None, "VQ encoder is not initialized"
            with torch.no_grad():
                quant, _, _ = self.vq_model.encode(image)

        x = self.conv_in(quant)

        upscale_dtype = next(iter(self.up_blocks.parameters())).dtype

        # middle
        assert self.mid_block is not None
        x = self.mid_block(x)
        x = x.to(upscale_dtype)

        # up
        for up_block in self.up_blocks:
            x = up_block(x)

        # post-process
        x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)

        return x


def create_model(
    in_channels=32,
    output_type="stats",
    vq_model=None,
    vae=None,
):
    return Token2VAE(
        in_channels=in_channels,
        output_type=output_type,
        up_block_types=(
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
        ),
        block_out_channels=(256, 512),
        layers_per_block=2,
        norm_num_groups=32,
        act_fn="silu",
        vq_model=vq_model,
        vae=vae,
    )
