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
Convnet-based encoder and decoder from VQ-GAN

Code adapted from
https://github.com/CompVis/taming-transformers/blob/master/taming/modules/diffusionmodules/model.py
"""

import numpy as np
import torch
from torch import Tensor, nn

from .dimensionality_dependance import Dim, avg_pool_funcs, conv_classes


def gumbel_sigmoid(logits, tau=1.0, hard=True, eps=1e-20):
    # Gumbel noise for binary case: sample u~U(0,1), g = -log(-log u)
    u = torch.rand_like(logits)
    g = -torch.log(-torch.log(u + eps) + eps)
    y = torch.sigmoid((logits + g) / tau)   # soft gate \in (0,1)

    if not hard:
        return y
    # straight-through hard gate: 1_{y>0.5} on forward, soft on backward
    y_hard = (y > 0.5).float()
    y_st = y_hard.detach() + y - y.detach()
    return y_st

def nonlinearity(x):
    # swish
    return x * torch.sigmoid(x)


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class Upsample(nn.Module):
    def __init__(self, in_channels, with_conv, dim=Dim.TWO_D):
        super().__init__()
        self.with_conv = with_conv
        self.dim = dim
        if self.with_conv:
            self.conv = conv_classes[self.dim](
                in_channels, in_channels, kernel_size=3, stride=1, padding=1
            )

    def forward(self, x):
        x = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels, with_conv, dim=Dim.TWO_D):
        super().__init__()
        self.with_conv = with_conv
        self.dim = dim
        if self.with_conv:
            # no asymmetric padding in torch conv, must do it ourselves
            self.conv = conv_classes[self.dim](
                in_channels, in_channels, kernel_size=3, stride=2, padding=0
            )

    def forward(self, x):
        if self.with_conv:
            pad = (0, 1) * self.dim.value
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = avg_pool_funcs[self.dim](x, kernel_size=2, stride=2)
        return x


class ResnetBlock(nn.Module):
    def __init__(
        self,
        *,
        in_channels,
        out_channels=None,
        conv_shortcut=False,
        dropout,
        temb_channels=512,
        dim=Dim.TWO_D,
    ):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut
        self.dim = dim

        self.norm1 = Normalize(in_channels)
        self.conv1 = conv_classes[self.dim](
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        if temb_channels > 0:
            self.temb_proj = torch.nn.Linear(temb_channels, out_channels)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = conv_classes[self.dim](
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = conv_classes[self.dim](
                    in_channels, out_channels, kernel_size=3, stride=1, padding=1
                )
            else:
                self.nin_shortcut = conv_classes[self.dim](
                    in_channels, out_channels, kernel_size=1, stride=1, padding=0
                )

    def forward(self, x, temb):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)

        if temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:, :, None, None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class AttnBlock(nn.Module):
    def __init__(self, in_channels, dim=Dim.TWO_D):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

        self.norm = Normalize(in_channels)
        self.q = conv_classes[self.dim](
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.k = conv_classes[self.dim](
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.v = conv_classes[self.dim](
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )
        self.proj_out = conv_classes[self.dim](
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        sh = q.shape
        b = sh[0]
        c = sh[1]
        axes = torch.tensor(sh[2:]).long()

        q = q.reshape(b, c, axes.prod())
        q = q.permute(0, 2, 1)  # b,hw,c
        k = k.reshape(b, c, axes.prod())  # b,c,hw
        w_ = torch.bmm(q, k)  # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c) ** (-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = v.reshape(b, c, axes.prod())
        w_ = w_.permute(0, 2, 1)  # b,hw,hw (first hw of k, second of q)
        h_ = torch.bmm(v, w_)  # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]
        h_ = h_.reshape(b, c, *axes)

        h_ = self.proj_out(h_)

        return x + h_


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels,
        resolution,
        ch=128,
        ch_mult=(1, 2, 4, 8),
        num_dont_downsample_last=1,
        num_res_blocks=2,
        attn_resolutions=[16],
        dropout=0.0,
        resamp_with_conv=True,
        z_channels=256,
        double_z=True,
        dim=Dim.TWO_D,
        init_downsample_kernel=3,
    ):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.num_dont_downsample_last = num_dont_downsample_last

        self.dim = dim

        # downsampling
        self.conv_in = conv_classes[self.dim](
            in_channels, self.ch, kernel_size=init_downsample_kernel, stride=1, padding=(init_downsample_kernel // 2)
        )

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                        dim=self.dim,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in, dim=self.dim))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level < self.num_resolutions - num_dont_downsample_last:
                down.downsample = Downsample(block_in, resamp_with_conv, dim=self.dim)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
            dim=self.dim,
        )
        self.mid.attn_1 = AttnBlock(block_in, dim=self.dim)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
            dim=self.dim,
        )

        # end
        self.norm_out = Normalize(block_in)

        self.dim_out = 2 * z_channels if double_z else z_channels
        self.conv_out = conv_classes[self.dim](
            block_in, self.dim_out, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x):
        # timestep embedding
        temb = None

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level < self.num_resolutions - self.num_dont_downsample_last:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Decoder(nn.Module):
    def __init__(
        self,
        out_channels,
        resolution,
        ch=128,
        ch_mult=(1, 2, 4, 8),
        num_dont_upsample_first=1,
        num_res_blocks=2,
        attn_resolutions=[16],
        dropout=0.0,
        resamp_with_conv=True,
        z_channels=256,
        give_pre_end=False,
        output_sigmoid=False,
        dim=Dim.TWO_D,
        **ignorekwargs,
    ):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.give_pre_end = give_pre_end
        self.output_sigmoid = output_sigmoid
        self.dim = dim
        self.num_dont_upsample_first = num_dont_upsample_first

        # compute block_in and curr_res at lowest res
        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // 2 ** (self.num_resolutions - 1)
        self.z_shape = (
            1,
            z_channels,
        ) + (curr_res,) * dim.value

        self.dim_in = z_channels

        # z to block_in
        self.conv_in = conv_classes[self.dim](
            z_channels, block_in, kernel_size=3, stride=1, padding=1
        )

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
            dim=self.dim,
        )
        self.mid.attn_1 = AttnBlock(block_in, dim=self.dim)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
            dim=self.dim,
        )

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                        dim=self.dim,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in, dim=self.dim))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level >= num_dont_upsample_first:
                up.upsample = Upsample(block_in, resamp_with_conv, dim=self.dim)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = conv_classes[self.dim](
            block_in, out_channels, kernel_size=3, stride=1, padding=1
        )

    def forward(self, z):
        self.last_z_shape = z.shape

        # timestep embedding
        temb = None

        # z to block_in
        h = self.conv_in(z)

        # middle
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h, temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level >= self.num_dont_upsample_first:
                h = self.up[i_level].upsample(h)

        # end
        if self.give_pre_end:
            return h

        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        if self.output_sigmoid:
            h = torch.sigmoid(h)
        return h


class MultiHeadGatedTrellisDecoder(nn.Module):
    def __init__(
        self,
        out_channels,
        resolution,
        ch=128,
        ch_mult=(1, 2, 4, 8),
        num_dont_upsample_first=1,
        num_res_blocks=2,
        attn_resolutions=[16],
        dropout=0.0,
        resamp_with_conv=True,
        z_channels=256,
        give_pre_end=False,
        output_sigmoid=False,
        dim=Dim.TWO_D,
        init_gumbel_tau=1.0,
        use_hard_gate=True,
        **ignorekwargs,
    ):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.give_pre_end = give_pre_end
        self.output_sigmoid = output_sigmoid
        self.dim = dim
        self.num_dont_upsample_first = num_dont_upsample_first

        # compute block_in and curr_res at lowest res
        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // 2 ** (self.num_resolutions - 1)
        self.z_shape = (
            1,
            z_channels,
        ) + (curr_res,) * dim.value

        self.dim_in = z_channels

        # z to block_in
        self.conv_in = conv_classes[self.dim](
            z_channels, block_in, kernel_size=3, stride=1, padding=1
        )

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
            dim=self.dim,
        )
        self.mid.attn_1 = AttnBlock(block_in, dim=self.dim)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
            dim=self.dim,
        )

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                        dim=self.dim,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in, dim=self.dim))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level >= num_dont_upsample_first:
                up.upsample = Upsample(block_in, resamp_with_conv, dim=self.dim)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = Normalize(block_in)
        self.feat_conv_out = nn.Sequential(
            conv_classes[self.dim](block_in, out_channels, kernel_size=3, stride=1, padding=1),
            conv_classes[self.dim](out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        )
        self.occu_conv_out = nn.Sequential(
            conv_classes[self.dim](block_in, out_channels, kernel_size=3, stride=1, padding=1),
            conv_classes[self.dim](out_channels, 1, kernel_size=1, stride=1, padding=0)
        )

        self.gumbel_tau = init_gumbel_tau
        self.use_hard_gate = use_hard_gate

    def update_gumbel_tau(self, new_value):
        self.gumbel_tau = new_value

    def forward(self, z):
        self.last_z_shape = z.shape

        # timestep embedding
        temb = None

        # z to block_in
        h = self.conv_in(z)

        # middle
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h, temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level >= self.num_dont_upsample_first:
                h = self.up[i_level].upsample(h)

        # end
        if self.give_pre_end:
            return h

        h = self.norm_out(h)
        h = nonlinearity(h)

        feat = self.feat_conv_out(h)
        occu = self.occu_conv_out(h)
        if self.training:
            occu_gate = gumbel_sigmoid(occu, tau=self.gumbel_tau, hard=self.use_hard_gate)
        else:
            occu_gate = (torch.sigmoid(occu) > 0.5).float()

        return feat, occu_gate, occu
