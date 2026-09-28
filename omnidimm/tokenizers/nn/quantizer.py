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
File used to quantize latents.

GumbelSoftmaxQuantization adapted from
https://github.com/Julie-tang00/Point-BERT/blob/master/models/dvae.py
and its loss from
https://github.com/Julie-tang00/Point-BERT/blob/master/models/dvae.py

The codebook usage function is adapted from
https://github.com/apple/ml-4m/blob/main/fourm/vq/vq_utils.py

FSQ adapted from:
https://github.com/lucidrains/vector-quantize-pytorch/blob/master/vector_quantize_pytorch/finite_scalar_quantization.py

The rest of the code is adapted from
https://github.com/apple/ml-4m/blob/main/fourm/vq/quantizers/quantize_lucid.py
"""

from contextlib import nullcontext
from functools import partial, wraps
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as distributed
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, rearrange, repeat, unpack
from einops.layers.torch import EinMix as Mix
from loguru import logger
from omegaconf import DictConfig
from torch.amp.autocast_mode import autocast
from torch.nn.parameter import Parameter

from omnidimm.utils.distributed import is_main_process

from .dimensionality_dependance import Dim


def compute_codebook_usage(
    all_tokens: torch.Tensor, codebook_size: int = 16_384, window_size: int = 65_536
) -> float:
    """Computes the codebook usage for a given set of encoded tokens, by computing the
    percentage of unique tokens in windows of a given size. The window size should be
    chosen as batch_size * sequence_length, where batch_size is recommended to be set
    to 256, and the sequence_length is the number of tokens per image. We follow
    ViT-VQGAN's approach of using batch_size 256. (https://arxiv.org/abs/2110.04627)

    Args:
        all_tokens: A tensor of shape (n_tokens, ) containing all the encoded tokens.
        codebook_size: The size of the codebook.
        window_size: The size of the window to compute the codebook usage in.

    Returns:
        The average codebook usage.
    """
    n_full_windows = all_tokens.shape[0] // window_size

    percentages = []
    for i, token_window in enumerate(torch.split(all_tokens, window_size)):
        if i < n_full_windows:
            usage_perc = len(np.unique(token_window)) / codebook_size
            percentages.append(usage_perc)
        else:
            break

    mean_percentage = np.mean(percentages)
    assert isinstance(mean_percentage, float)
    return mean_percentage


class Quantizer(nn.Module):
    def __init__(self):
        super().__init__()

    @property
    def input_dim(self) -> int:
        """
        Returns:
            Input dimensionality of the quantizer
        """
        raise NotImplementedError

    def forward(
        self, input: torch.Tensor, *args, **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Forward method for the quantizer.

        Args:
            input: Tensor to quantize.

        Returns:
            Tuple with the quantized tensor (aka embeddings), the loss (if any) and the indices.
        """
        raise NotImplementedError

    def indices_to_embedding(self, indices: torch.Tensor, *args, **kwargs):
        """Converts indices to embeddings.

        Args:
            indices: Tensor indicating the indices.
        """
        raise NotImplementedError


def get_quantizer(name: str, *args, **kwargs) -> Quantizer:
    if name == "gumbel":
        return GumbelSoftmaxQuantization(*args, **kwargs)
    elif name == "vq":
        return VectorQuantize(*args, **kwargs)
    elif name == "fsq":
        return FSQ(*args, **kwargs)
    elif name == "memcodes":
        return Memcodes(*args, **kwargs)
    else:
        raise ValueError(f"Quantizer {name} not supported")


class GumbelSoftmaxQuantization(Quantizer):
    def __init__(
        self,
        codebook_size: int,
        dim: int,
        temperature: Optional[DictConfig] = None,
        **kwargs,
    ):
        super().__init__()
        self.num_tokens = codebook_size

        self.temperature = temperature
        self.codebook = Parameter(torch.randn(self.num_tokens, dim))

    @property
    def input_dim(self):
        # Input dimension should be a distribution over the number of tokens
        return self.num_tokens

    def get_temperature(self, n_iter):
        if self.temperature is not None:
            start = self.temperature.start
            target = self.temperature.target
            ntime = self.temperature.ntime
            if n_iter > ntime:
                return target
            else:
                temp = (
                    target + (start - target) * (1.0 + np.cos(np.pi * float(n_iter) / ntime)) / 2.0
                )
                return temp
        else:
            return 0

    def code_loss(self, logits):
        # kl divergence
        logits = logits  # B G N
        softmax = F.softmax(logits, dim=-1)
        mean_softmax = softmax.mean(dim=1)
        log_qy = torch.log(mean_softmax)
        log_uniform = torch.log(torch.tensor([1.0 / self.num_tokens], device=logits.device))
        return F.kl_div(
            log_qy,
            log_uniform.expand(log_qy.size(0), log_qy.size(1)),
            None,
            None,
            "batchmean",
            log_target=True,
        )

    def forward(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        n_iter: Optional[int] = None,
        writer=None,
    ):
        if n_iter is not None:
            temperature = self.get_temperature(n_iter=n_iter)
            if writer is not None:
                writer.log({"Loss/Batch/Temperature": temperature})

        soft_one_hot = F.gumbel_softmax(
            logits, tau=temperature, dim=2, hard=False if self.training else True
        )  # B G N
        quant = torch.einsum("b g n, n c -> b g c", soft_one_hot, self.codebook)  # B G C

        code_loss = self.code_loss(logits=logits)

        codebook_indices = soft_one_hot.argmax(dim=-1)
        return quant, code_loss, codebook_indices

    def indices_to_embedding(self, codebook_indices: torch.Tensor):
        return self.codebook[codebook_indices]


class VectorQuantize(Quantizer):
    def __init__(
        self,
        dim,
        codebook_size: int,
        codebook_dim=None,
        heads=1,
        decay=0.8,
        eps=1e-5,
        kmeans_init=False,
        kmeans_iters=10,
        use_cosine_sim=False,
        threshold_ema_dead_code=0.0,
        code_replacement_policy="batch_random",  # batch_random or linde_buzo_gray
        channel_last=False,
        commitment_weight=1.0,
        orthogonal_reg_weight=0.0,
        orthogonal_reg_active_codes_only=False,
        orthogonal_reg_max_codes=None,
        sample_codebook_temp: float = 0.0,
        sync_codebook=False,
        norm_latents=False,
        fmap_dims=Dim.TWO_D,
        **kwargs,
    ):
        super().__init__()
        self.heads = heads
        codebook_dim = codebook_dim if codebook_dim is not None else dim
        codebook_input_dim = codebook_dim * heads

        self.codebook_dim = codebook_dim

        requires_projection = codebook_input_dim != dim
        self.project_in = (
            nn.Linear(dim, codebook_input_dim) if requires_projection else nn.Identity()
        )
        self.project_out = (
            nn.Linear(codebook_input_dim, dim) if requires_projection else nn.Identity()
        )

        self.eps = eps
        self.commitment_weight = commitment_weight
        self.norm_latents = norm_latents

        has_codebook_orthogonal_loss = orthogonal_reg_weight > 0
        self.orthogonal_reg_weight = orthogonal_reg_weight
        self.orthogonal_reg_active_codes_only = orthogonal_reg_active_codes_only
        self.orthogonal_reg_max_codes = orthogonal_reg_max_codes

        codebook_class = EuclideanCodebook if not use_cosine_sim else CosineSimCodebook

        self._codebook = codebook_class(
            dim=codebook_dim,
            codebook_size=codebook_size,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            decay=decay,
            eps=eps,
            threshold_ema_dead_code=threshold_ema_dead_code,
            code_replacement_policy=code_replacement_policy,
            use_ddp=sync_codebook,
            learnable_codebook=has_codebook_orthogonal_loss,
            sample_codebook_temp=sample_codebook_temp,
        )

        self.codebook_size = codebook_size

        self.channel_last = channel_last

        self.fmap_dims = fmap_dims

    @property
    def input_dim(self):
        # Input dimension should be the codebook dimension
        return self.codebook_dim

    @property
    def codebook(self):
        return self._codebook.embed

    def indices_to_embedding(self, indices):
        embedding = F.embedding(indices, self.codebook)
        if self.fmap_dims == Dim.TWO_D:
            embedding = rearrange(embedding, "b h w c -> b c h w")
        elif self.fmap_dims == Dim.THREE_D:
            embedding = rearrange(embedding, "b h w d c -> b c h w d")

        return embedding

    def forward(self, x, **kwargs):
        device, heads, is_multiheaded = (
            x.device,
            self.heads,
            self.heads > 1,
        )

        need_transpose = not self.channel_last and self.fmap_dims == Dim.ONE_D

        height, width, depth = None, None, None
        if self.fmap_dims == Dim.TWO_D:
            height, width = x.shape[-2:]
            depth = None
            x = rearrange(x, "b c h w -> b (h w) c")
        elif self.fmap_dims == Dim.THREE_D:
            height, width, depth = x.shape[-3:]
            x = rearrange(x, "b c h w d -> b (h w d) c")
        else:
            height = width = depth = None

        if need_transpose:
            x = rearrange(x, "b d n -> b n d")

        x = self.project_in(x)

        if is_multiheaded:
            x = rearrange(x, "b n (h d) -> (b h) n d", h=heads)

        if self.norm_latents:
            # If specified, normalize encoder latents for computing commitment loss
            x = l2norm(x)

        quantize, embed_ind = self._codebook(x)

        if self.training:
            quantize = x + (quantize - x).detach()

        loss = torch.tensor([0.0], device=device, requires_grad=self.training)

        if self.training:
            if self.commitment_weight > 0:
                commit_loss = F.mse_loss(quantize.detach(), x)
                loss = loss + commit_loss * self.commitment_weight

            if self.orthogonal_reg_weight > 0:
                codebook = self.codebook

                if self.orthogonal_reg_active_codes_only:
                    # only calculate orthogonal loss for the activated codes for this batch
                    unique_code_ids = torch.unique(embed_ind)
                    codebook = codebook[unique_code_ids]

                num_codes = codebook.shape[0]
                if (
                    self.orthogonal_reg_max_codes is not None
                    and num_codes > self.orthogonal_reg_max_codes
                ):
                    rand_ids = torch.randperm(num_codes, device=device)[
                        : self.orthogonal_reg_max_codes
                    ]
                    codebook = codebook[rand_ids]

                orthogonal_reg_loss = orthogonal_loss_fn(codebook)
                loss = loss + orthogonal_reg_loss * self.orthogonal_reg_weight

        if is_multiheaded:
            quantize = rearrange(quantize, "(b h) n d -> b n (h d)", h=heads)
            embed_ind = rearrange(embed_ind, "(b h) n -> b n h", h=heads)

        quantize = self.project_out(quantize)

        if need_transpose:
            quantize = rearrange(quantize, "b n d -> b d n")

        if self.fmap_dims == Dim.TWO_D:
            quantize = rearrange(quantize, "b (h w) c -> b c h w", h=height, w=width)
            embed_ind = rearrange(embed_ind, "b (h w) ... -> b h w ...", h=height, w=width)
            if is_multiheaded:
                embed_ind = rearrange(embed_ind, "b h w ... -> b ... h w")
        elif self.fmap_dims == Dim.THREE_D:
            quantize = rearrange(quantize, "b (h w d) c -> b c h w d", h=height, w=width, d=depth)
            embed_ind = rearrange(
                embed_ind, "b (h w d) ... -> b h w d ...", h=height, w=width, d=depth
            )
            if is_multiheaded:
                embed_ind = rearrange(embed_ind, "b h w d ... -> b ... h w d")

        return quantize, loss, embed_ind


"""
Finite Scalar Quantization: VQ-VAE Made Simple - https://arxiv.org/abs/2309.15505
Code adapted from Jax version in Appendix A.1
"""

# helper functions


def exists(v):
    return v is not None


def default(*args):
    for arg in args:
        if exists(arg):
            return arg
    return None


def maybe(fn):
    @wraps(fn)
    def inner(x, *args, **kwargs):
        if not exists(x):
            return x
        return fn(x, *args, **kwargs)

    return inner


def pack_one(t, pattern):
    return pack([t], pattern)


def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]


# tensor helpers


def round_ste(z: torch.Tensor) -> torch.Tensor:
    """Round with straight through gradients."""
    zhat = z.round()
    return z + (zhat - z).detach()


# main class


class FSQ(Quantizer):
    def __init__(
        self,
        codebook_size: Optional[int] = None,
        levels: Optional[List[int]] = None,
        dim: int | None = None,
        num_codebooks=1,
        keep_num_codebooks_dim: bool | None = None,
        scale: float | None = None,
        allowed_dtypes: Tuple[torch.dtype, ...] = (torch.float32, torch.float64),
        channel_first: bool = False,
        projection_has_bias: bool = True,
        return_indices=True,
        force_quantization_f32=True,
        preserve_symmetry: bool = False,
        noise_dropout=0.0,
    ):
        super().__init__()

        if levels is None:
            assert codebook_size is not None, "Either codebook_size or levels have to be specified"
            # Set default levels from paper (https://arxiv.org/abs/2309.15505)
            power = np.log2(codebook_size)

            if power < 9:
                levels = [8, 6, 5]
                target_codebook_size = 256
            elif power < 11:
                levels = [8, 5, 5, 5]
                target_codebook_size = 1024
            elif power < 13:
                levels = [7, 5, 5, 5, 5]
                target_codebook_size = 4096
            elif power < 15:
                levels = [8, 8, 8, 6, 5]
                target_codebook_size = 16384
            else:
                levels = [8, 8, 8, 5, 5, 5]
                target_codebook_size = 65536
            if is_main_process():
                logger.info(
                    f"Setting FSQ levels with target codebook size {target_codebook_size} "
                    "as it is the closest power of 2 (from those in the FSQ paper) "
                    f"to the specified codebook size {codebook_size}"
                )

        _levels = torch.tensor(levels, dtype=torch.int32)
        self.register_buffer("_levels", _levels, persistent=False)

        _basis = torch.cumprod(torch.tensor([1] + levels[:-1]), dim=0, dtype=torch.int32)
        self.register_buffer("_basis", _basis, persistent=False)

        self.scale = scale

        self.preserve_symmetry = preserve_symmetry
        self.noise_dropout = noise_dropout

        codebook_dim = len(levels)
        self.codebook_dim = codebook_dim

        effective_codebook_dim = codebook_dim * num_codebooks
        self.num_codebooks = num_codebooks
        self.effective_codebook_dim = effective_codebook_dim

        keep_num_codebooks_dim = default(keep_num_codebooks_dim, num_codebooks > 1)
        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim

        self.dim = default(dim, len(_levels) * num_codebooks)

        self.channel_first = channel_first

        has_projections = self.dim != effective_codebook_dim
        assert self.dim is not None
        self.project_in = (
            nn.Linear(self.dim, effective_codebook_dim, bias=projection_has_bias)
            if has_projections
            else nn.Identity()
        )
        self.project_out = (
            nn.Linear(effective_codebook_dim, self.dim, bias=projection_has_bias)
            if has_projections
            else nn.Identity()
        )

        self.has_projections = has_projections

        self.return_indices = return_indices
        if return_indices:
            assert isinstance(self._levels, torch.Tensor)
            self.codebook_size = int(self._levels.prod().item())
            implicit_codebook = self._indices_to_codes(torch.arange(self.codebook_size))
            self.register_buffer("implicit_codebook", implicit_codebook, persistent=False)
        else:
            assert codebook_size is not None
            self.codebook_size = codebook_size

        self.allowed_dtypes = allowed_dtypes
        self.force_quantization_f32 = force_quantization_f32

    def bound(self, z, eps: float = 1e-3):
        """Bound `z`, an array of shape (..., d)."""
        assert isinstance(self._levels, torch.Tensor)
        half_l = (self._levels - 1) * (1 + eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).atanh()
        return (z + shift).tanh() * half_l - offset

    # symmetry-preserving and noise-approximated quantization
    # section 3.2 in https://arxiv.org/abs/2411.19842

    def symmetry_preserving_bound(self, z):
        """
        QL(x) = 2 / (L - 1) * [(L - 1) * (tanh(x) + 1) / 2 + 0.5] - 1
        """
        assert isinstance(self._levels, torch.Tensor)
        levels_minus_1 = self._levels - 1
        scale = 2.0 / levels_minus_1
        bracket = (levels_minus_1 * (torch.tanh(z) + 1) / 2.0) + 0.5
        return scale * bracket - 1.0

    def quantize(self, z, preserve_symmetry=False):
        """Quantizes z, returns quantized zhat, same shape as z."""

        assert isinstance(self._levels, torch.Tensor)
        half_width = self._levels // 2

        if self.training:
            unquantized = z

            # determine where to quantize elementwise

            quantize_mask = (
                torch.bernoulli(
                    torch.full([z.shape[0], 1, 1, 1], self.noise_dropout, device=z.device)
                )
                .bool()
                .expand_as(z)
            )

            if preserve_symmetry:
                quantized = round_ste(self.symmetry_preserving_bound(z)) / half_width
            else:
                quantized = round_ste(self.bound(z)) / half_width
            quantized = torch.where(quantize_mask, unquantized, quantized)

            # determine where to add a random offset elementwise

            offset_mask = (
                torch.bernoulli(
                    torch.full([z.shape[0], 1, 1, 1], self.noise_dropout, device=z.device)
                )
                .bool()
                .expand_as(z)
            )

            offset = (torch.rand_like(z) - 0.5) / half_width
            quantized = torch.where(offset_mask, unquantized + offset, quantized)
        elif preserve_symmetry:
            quantized = round_ste(self.symmetry_preserving_bound(z)) / half_width
        else:
            quantized = round_ste(self.bound(z)) / half_width

        return quantized

    def _scale_and_shift(self, zhat_normalized):
        assert isinstance(self._levels, torch.Tensor)
        half_width = self._levels // 2
        return (zhat_normalized * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat):
        assert isinstance(self._levels, torch.Tensor)
        half_width = self._levels // 2
        return (zhat - half_width) / half_width

    def _indices_to_codes(self, indices):
        level_indices = self.indices_to_level_indices(indices)
        codes = self._scale_and_shift_inverse(level_indices)
        return codes

    def codes_to_indices(self, zhat):
        """Converts a `code` to an index in the codebook."""
        assert zhat.shape[-1] == self.codebook_dim
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim=-1).to(torch.int32)

    def indices_to_level_indices(self, indices):
        """Converts indices to indices at each level, perhaps needed for a transformer with
        factorized embeddings"""
        indices = rearrange(indices, "... -> ... 1")
        codes_non_centered = (indices // self._basis) % self._levels
        return codes_non_centered

    def indices_to_codes(self, indices):
        """Inverse of `codes_to_indices`."""
        assert exists(indices)

        assert self.keep_num_codebooks_dim is not None
        is_img_or_video = indices.ndim >= (3 + int(self.keep_num_codebooks_dim))

        codes = self._indices_to_codes(indices)

        if self.keep_num_codebooks_dim:
            codes = rearrange(codes, "... c d -> ... (c d)")

        codes = self.project_out(codes)

        if is_img_or_video or self.channel_first:
            codes = rearrange(codes, "b ... d -> b d ...")

        return codes

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Forward method for the quantizer.

        Args:
            input: Tensor to quantize. In einstein notation
                b - batch
                n - sequence (or flattened spatial dimensions)
                d - feature dimension
                c - number of codebook dim

        Returns:
            Tuple with the quantized tensor (aka embeddings), the loss and the indices.
        """

        is_img_or_video = z.ndim >= 4
        need_move_channel_last = is_img_or_video or self.channel_first

        # standardize image or video into (batch, seq, dimension)

        ps = None
        if need_move_channel_last:
            z = rearrange(z, "b d ... -> b ... d")
            z, ps = pack_one(z, "b * d")

        assert (
            z.shape[-1] == self.dim
        ), f"expected dimension of {self.dim} but found dimension of {z.shape[-1]}"

        z = self.project_in(z)

        z = rearrange(z, "b n (c d) -> b n c d", c=self.num_codebooks)

        # whether to force quantization step to be full precision or not

        force_f32 = self.force_quantization_f32
        quantization_context = (
            partial(autocast, device_type="cuda", enabled=False) if force_f32 else nullcontext
        )

        with quantization_context():
            orig_dtype = z.dtype

            if force_f32 and orig_dtype not in self.allowed_dtypes:
                z = z.float()

            codes = self.quantize(z, preserve_symmetry=self.preserve_symmetry)

            # returning indices could be optional

            indices = None

            if self.return_indices:
                indices = self.codes_to_indices(codes)

            codes = rearrange(codes, "b n c d -> b n (c d)")

            codes = codes.to(orig_dtype)

        # project out

        out = self.project_out(codes)

        # reconstitute image or video dimensions

        if need_move_channel_last:
            out = unpack_one(out, ps, "b * d")
            out = rearrange(out, "b ... d -> b d ...")

            indices = maybe(unpack_one)(indices, ps, "b * c")

        if not self.keep_num_codebooks_dim and self.return_indices:
            indices = maybe(rearrange)(indices, "... 1 -> ...")

        assert isinstance(out, torch.Tensor)
        assert isinstance(indices, torch.Tensor)

        code_loss = torch.tensor(0.0)

        return out, code_loss, indices

    @property
    def input_dim(self):
        # Input dimension should be a distribution over the number of tokens
        assert self.dim is not None
        return self.dim


def uniform_init(*shape):
    t = torch.empty(shape)
    nn.init.kaiming_uniform_(t)
    return t


def pad_shape(shape, size, dim=0):
    return [size if i == dim else s for i, s in enumerate(shape)]


def sample_multinomial(total_count, probs):
    device = probs.device
    probs = probs.cpu()

    total_count = probs.new_full((), total_count)
    remainder = probs.new_ones(())
    sample = torch.empty_like(probs, dtype=torch.long)

    for i, p in enumerate(probs):
        s = torch.binomial(total_count, p / remainder)
        sample[i] = s
        total_count -= s
        remainder -= p

    return sample.to(device)


def all_gather_sizes(x, dim):
    size = torch.tensor(x.shape[dim], dtype=torch.long, device=x.device)
    all_sizes = [torch.empty_like(size) for _ in range(distributed.get_world_size())]
    distributed.all_gather(all_sizes, size)

    return torch.stack(all_sizes)


def all_gather_variably_sized(x, sizes, dim=0):
    rank = distributed.get_rank()
    all_x = []

    for i, size in enumerate(sizes):
        t = x if i == rank else x.new_empty(pad_shape(x.shape, size, dim))
        distributed.broadcast(t, src=i, async_op=True)
        all_x.append(t)

    distributed.barrier()
    return all_x


def l2norm(t):
    return F.normalize(t, p=2, dim=-1)


def sample_vectors(samples, num):
    num_samples, device = samples.shape[0], samples.device

    if num_samples >= num:
        indices = torch.randperm(num_samples, device=device)[:num]
    else:
        indices = torch.randint(0, num_samples, (num,), device=device)

    return samples[indices]


def sample_vectors_distributed(local_samples, num):
    rank = distributed.get_rank()
    all_num_samples = all_gather_sizes(local_samples, dim=0)

    if rank == 0:
        samples_per_rank = sample_multinomial(num, all_num_samples / all_num_samples.sum())
    else:
        samples_per_rank = torch.empty_like(all_num_samples)

    distributed.broadcast(samples_per_rank, src=0)
    samples_per_rank = samples_per_rank.tolist()

    local_samples = sample_vectors(local_samples, samples_per_rank[rank])
    all_samples = all_gather_variably_sized(local_samples, samples_per_rank, dim=0)
    return torch.cat(all_samples, dim=0)


def add_noise(x, eps=1e-10):
    return x + torch.randn_like(x) * eps


def add_noise_distributed(x, eps=1e-10):
    if distributed.get_rank() == 0:
        randn_noise = torch.randn_like(x)
    else:
        randn_noise = torch.empty_like(x)
    distributed.broadcast(randn_noise, src=0)
    return x + randn_noise * eps


def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))


def gumbel_noise(t):
    noise = torch.zeros_like(t).uniform_(0, 1)
    return -log(-log(noise))


def gumbel_sample(t, temperature=1.0, dim=-1):
    if temperature == 0:
        return t.argmax(dim=dim)

    return ((t / temperature) + gumbel_noise(t)).argmax(dim=dim)


def noop(*args, **kwargs):
    pass


def ema_inplace(moving_avg, new, decay):
    moving_avg.data.mul_(decay).add_(new, alpha=(1 - decay))


def laplace_smoothing(x, n_categories, eps=1e-5):
    return (x + eps) / (x.sum() + n_categories * eps)


def kmeans(
    samples,
    num_clusters,
    num_iters=10,
    use_cosine_sim=False,
    sample_fn=sample_vectors,
    all_reduce_fn=noop,
):
    dim, dtype = samples.shape[-1], samples.dtype
    means = sample_fn(samples, num_clusters)

    bins = None
    for _ in range(num_iters):
        if use_cosine_sim:
            dists = samples @ means.t()
        else:
            diffs = rearrange(samples, "n d -> n () d") - rearrange(means, "c d -> () c d")
            dists = -(diffs**2).sum(dim=-1)

        buckets = torch.argmax(dists, dim=-1)
        bins = torch.bincount(buckets, minlength=num_clusters)
        all_reduce_fn(bins)

        zero_mask = bins == 0
        bins_min_clamped = bins.masked_fill(zero_mask, 1)

        new_means = buckets.new_zeros(num_clusters, dim, dtype=dtype)
        new_means.scatter_add_(0, repeat(buckets, "n -> n d", d=dim), samples)
        new_means = new_means / bins_min_clamped[..., None]
        all_reduce_fn(new_means)

        if use_cosine_sim:
            new_means = l2norm(new_means)

        means = torch.where(zero_mask[..., None], means, new_means)

    assert bins is not None

    return means, bins


def orthogonal_loss_fn(t):
    # eq (2) from https://arxiv.org/abs/2112.00384
    n = t.shape[0]
    normed_codes = l2norm(t)
    identity = torch.eye(n, device=t.device)
    cosine_sim = torch.einsum("i d, j d -> i j", normed_codes, normed_codes)
    return ((cosine_sim - identity) ** 2).sum() / (n**2)


class EuclideanCodebook(nn.Module):
    def __init__(
        self,
        dim,
        codebook_size: int,
        kmeans_init=False,
        kmeans_iters=10,
        decay=0.8,
        eps=1e-5,
        threshold_ema_dead_code=2.0,
        code_replacement_policy="batch_random",  # batch_random or linde_buzo_gray
        use_ddp=False,
        learnable_codebook=False,
        sample_codebook_temp: float = 0.0,
    ):
        super().__init__()
        self.decay = decay
        init_fn = uniform_init if not kmeans_init else torch.zeros
        embed = init_fn(codebook_size, dim)

        self.codebook_size = codebook_size
        self.kmeans_iters = kmeans_iters
        self.eps = eps
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.code_replacement_policy = code_replacement_policy
        self.sample_codebook_temp = sample_codebook_temp

        self.sample_fn = sample_vectors_distributed if use_ddp else sample_vectors
        self.all_reduce_fn = distributed.all_reduce if use_ddp else noop
        self.add_noise_fn = add_noise_distributed if use_ddp else add_noise

        self.register_buffer("initted", torch.Tensor([not kmeans_init]))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed_avg", embed.clone())

        self.learnable_codebook = learnable_codebook
        if learnable_codebook:
            self.embed = Parameter(embed)
        else:
            self.register_buffer("embed", embed)

    @torch.jit.ignore  # type: ignore
    def init_embed_(self, data):
        if self.initted:
            return

        embed, cluster_size = kmeans(
            data,
            self.codebook_size,
            self.kmeans_iters,
            sample_fn=self.sample_fn,
            all_reduce_fn=self.all_reduce_fn,
        )

        self.embed.data.copy_(embed)
        self.embed_avg.data.copy_(embed.clone())  # type: ignore
        self.cluster_size.data.copy_(cluster_size)  # type: ignore
        self.initted.data.copy_(torch.Tensor([True]))

    def replace_batch_random(self, samples, mask):
        samples = l2norm(samples)
        self.embed.data[mask] = self.sample_fn(samples, mask.sum().item())

    def replace_linde_buzo_gray(self, mask):
        num_unused = mask.sum()
        most_used_idxs = self.cluster_size.argsort(descending=True)[:num_unused]  # type: ignore
        most_used_codes = self.embed.data[most_used_idxs]
        self.embed.data[mask] = l2norm(self.add_noise_fn(most_used_codes))

    def expire_codes_(self, batch_samples):
        if self.threshold_ema_dead_code == 0:
            return

        expired_codes = self.cluster_size < self.threshold_ema_dead_code  # type: ignore
        if not torch.any(expired_codes):
            return

        if self.code_replacement_policy == "batch_random":
            # Replace dead codes by random latents from encoder
            batch_samples = rearrange(batch_samples, "... d -> (...) d")
            self.replace_batch_random(batch_samples, mask=expired_codes)
        elif self.code_replacement_policy == "linde_buzo_gray":
            # Replace dead codes by most used codes + some noise
            # (Linde-Buzo-Gray splitting algorithm)
            self.replace_linde_buzo_gray(mask=expired_codes)
        else:
            raise ValueError(
                f"{self.code_replacement_policy} is not a valid dead code replacement strategy."
            )

    @autocast("cuda", enabled=False)
    def forward(self, x):
        x = x.float()

        shape, dtype = x.shape, x.dtype
        flatten = rearrange(x, "... d -> (...) d")

        self.init_embed_(flatten)

        embed = self.embed if not self.learnable_codebook else self.embed.detach()
        embed = self.embed.t()

        dist = -(
            flatten.pow(2).sum(1, keepdim=True)
            - 2 * flatten @ embed
            + embed.pow(2).sum(0, keepdim=True)
        )

        embed_ind = gumbel_sample(dist, dim=-1, temperature=self.sample_codebook_temp)
        embed_onehot = F.one_hot(embed_ind, self.codebook_size).type(dtype)
        embed_ind = embed_ind.view(*shape[:-1])
        quantize = F.embedding(embed_ind, self.embed)

        if self.training:
            cluster_size = embed_onehot.sum(0)
            self.all_reduce_fn(cluster_size)

            ema_inplace(self.cluster_size, cluster_size, self.decay)

            embed_sum = flatten.t() @ embed_onehot
            self.all_reduce_fn(embed_sum)

            ema_inplace(self.embed_avg, embed_sum.t(), self.decay)
            cluster_size = (
                laplace_smoothing(self.cluster_size, self.codebook_size, self.eps)
                * self.cluster_size.sum()  # type: ignore
            )
            embed_normalized = self.embed_avg / cluster_size.unsqueeze(1)  # type: ignore
            self.embed.data.copy_(embed_normalized)
            self.expire_codes_(x)

        return quantize, embed_ind


class CosineSimCodebook(nn.Module):
    def __init__(
        self,
        dim,
        codebook_size: int,
        kmeans_init=False,
        kmeans_iters=10,
        decay=0.8,
        eps=1e-5,
        threshold_ema_dead_code=2.0,
        code_replacement_policy="batch_random",  # batch_random or linde_buzo_gray
        use_ddp=False,
        learnable_codebook=False,
        sample_codebook_temp: float = 0.0,
    ):
        super().__init__()
        self.decay = decay

        if not kmeans_init:
            embed = l2norm(uniform_init(codebook_size, dim))
        else:
            embed = torch.zeros(codebook_size, dim)

        self.codebook_size = codebook_size
        self.kmeans_iters = kmeans_iters
        self.eps = eps
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.code_replacement_policy = code_replacement_policy
        self.sample_codebook_temp = sample_codebook_temp

        self.sample_fn = sample_vectors_distributed if use_ddp else sample_vectors
        self.all_reduce_fn = distributed.all_reduce if use_ddp else noop
        self.add_noise_fn = add_noise_distributed if use_ddp else add_noise

        self.register_buffer("initted", torch.Tensor([not kmeans_init]))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))

        self.learnable_codebook = learnable_codebook
        if learnable_codebook:
            self.embed = Parameter(embed)
        else:
            self.register_buffer("embed", embed)

        self.counter = 0

    @torch.jit.ignore  # type: ignore
    def init_embed_(self, data):
        if self.initted:
            return

        embed, cluster_size = kmeans(
            data,
            self.codebook_size,
            self.kmeans_iters,
            use_cosine_sim=True,
            sample_fn=self.sample_fn,
            all_reduce_fn=self.all_reduce_fn,
        )

        self.embed.data.copy_(embed)
        self.cluster_size.data.copy_(cluster_size)  # type: ignore
        self.initted.data.copy_(torch.Tensor([True]))

    def replace_batch_random(self, samples, mask):
        samples = l2norm(samples)
        self.embed.data[mask] = self.sample_fn(samples, mask.sum().item())

    def replace_linde_buzo_gray(self, mask):
        num_unused = mask.sum()
        most_used_idxs = self.cluster_size.argsort(descending=True)[:num_unused]  # type: ignore
        most_used_codes = self.embed.data[most_used_idxs]
        self.embed.data[mask] = l2norm(self.add_noise_fn(most_used_codes))

    def expire_codes_(self, batch_samples):
        if self.threshold_ema_dead_code == 0:
            return

        expired_codes = self.cluster_size < self.threshold_ema_dead_code  # type: ignore
        if not torch.any(expired_codes):
            return

        if self.code_replacement_policy == "batch_random":
            # Replace dead codes by random latents from encoder
            batch_samples = rearrange(batch_samples, "... d -> (...) d")
            self.replace_batch_random(batch_samples, mask=expired_codes)
        elif self.code_replacement_policy == "linde_buzo_gray":
            # Replace dead codes by most used codes + some noise
            # (Linde-Buzo-Gray splitting algorithm)
            self.replace_linde_buzo_gray(mask=expired_codes)
        else:
            raise ValueError(
                f"{self.code_replacement_policy} is not a valid dead code replacement strategy."
            )

    @autocast("cuda", enabled=False)
    def forward(self, x):
        x = x.float()

        shape, dtype = x.shape, x.dtype

        flatten = rearrange(x, "... d -> (...) d")
        flatten = l2norm(flatten)

        self.init_embed_(flatten)

        embed = self.embed if not self.learnable_codebook else self.embed.detach()
        embed = l2norm(embed)

        dist = flatten @ embed.t()
        embed_ind = gumbel_sample(dist, dim=-1, temperature=self.sample_codebook_temp)
        embed_onehot = F.one_hot(embed_ind, self.codebook_size).type(dtype)
        embed_ind = embed_ind.view(*shape[:-1])

        quantize = F.embedding(embed_ind, self.embed)

        if self.training:
            bins = embed_onehot.sum(0)
            self.all_reduce_fn(bins)

            ema_inplace(self.cluster_size, bins, self.decay)

            zero_mask = bins == 0
            bins = bins.masked_fill(zero_mask, 1.0)

            embed_sum = flatten.t() @ embed_onehot
            self.all_reduce_fn(embed_sum)

            embed_normalized = (embed_sum / bins.unsqueeze(0)).t()
            embed_normalized = l2norm(embed_normalized)
            embed_normalized = torch.where(zero_mask[..., None], embed, embed_normalized)
            ema_inplace(self.embed, embed_normalized, self.decay)
            self.expire_codes_(x)

        return quantize, embed_ind


class Memcodes(Quantizer):
    def __init__(
        self,
        *,
        dim: int,
        codebook_size: int,
        heads=1,
        temperature=1.0,
        channel_last=False,
        accept_image_fmap=True,
        **kwargs,
    ):
        super().__init__()
        assert (dim % heads) == 0, "dimension must be divisible by number of heads"
        self.heads = heads
        self.dim = dim
        self.scale = (dim // heads) ** -0.5
        self.temperature = temperature
        self.codebook_size = codebook_size
        self.accept_image_fmap = accept_image_fmap
        self.channel_last = channel_last

        num_codebooks = heads
        codebook_dim = dim // heads

        self.codes = Parameter(torch.randn(num_codebooks, codebook_size, codebook_dim))
        self.to_k = Mix(
            "h n d -> h n c", weight_shape="h d c", h=heads, d=codebook_dim, c=codebook_dim
        )
        self.to_v = Mix(
            "h n d -> h n c", weight_shape="h d c", h=heads, d=codebook_dim, c=codebook_dim
        )

    @property
    def input_dim(self) -> int:
        """
        Returns:
            Input dimensionality of the quantizer
        """
        return self.dim

    def indices_to_embedding(self, indices):
        batch = indices.shape[0]

        values = self.to_v(self.codes)
        values = repeat(values, "h n d -> b h n d", b=batch)

        indices = repeat(indices, "... -> ... d", d=values.shape[-1]).squeeze(2)

        if self.accept_image_fmap and len(indices.size()) == 4:
            out = values.gather(2, indices)
            out = rearrange(out, "b h n d -> b (h d) n 1")
            return out
        else:
            out = values.gather(2, indices.unsqueeze(2))
            return rearrange(out, "b h n d -> b n (h d)")

    def forward(self, x):
        need_transpose = not self.channel_last and not self.accept_image_fmap

        height, width = None, None
        if self.accept_image_fmap:
            height, width = x.shape[-2:]
            x = rearrange(x, "b c h w -> b (h w) c")
        else:
            height = width = None

        if need_transpose:
            x = rearrange(x, "b d n -> b n d")

        assert x.shape[-1] == self.dim

        # split out heads

        q = rearrange(x, "b n (h d) -> b h n d", h=self.heads)

        q = q * self.scale

        # get key / values of codes

        k, v = self.to_k(self.codes), self.to_v(self.codes)

        # straight through gumbel softmax

        logits = torch.einsum("b h i d, h j d -> b h i j", q, k)

        if self.training:
            attn = F.gumbel_softmax(logits, tau=self.temperature, dim=-1, hard=True)
            codebook_indices = attn.argmax(dim=-1)
        else:
            codebook_indices = logits.argmax(dim=-1)
            attn = F.one_hot(codebook_indices, num_classes=self.codebook_size).float()

        if self.heads == 1:
            codebook_indices = codebook_indices.squeeze(1)

        out = torch.einsum("b h i j, h j d -> b h i d", attn, v)

        # merge heads
        out = rearrange(out, "b h n d -> b n (h d)")

        if need_transpose:
            out = rearrange(out, "b n d -> b d n")

        if self.accept_image_fmap:
            out = rearrange(out, "b (h w) c -> b c h w", h=height, w=width)
            if self.heads == 1:
                codebook_indices = rearrange(
                    codebook_indices, "b (h w) -> b h w", h=height, w=width
                )
            else:
                codebook_indices = rearrange(
                    codebook_indices, "b n (h w) -> b n h w", h=height, w=width
                )

        # Dummy codebook loss for compatibility with other types of quantizers
        codebook_loss = torch.tensor([0.0], device=x.device)

        return out, codebook_loss, codebook_indices
