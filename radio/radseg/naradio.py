# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# Portions of this file are derived from RayFronts (MIT License):
#
# Copyright 2025 Carnegie Mellon University (Omar Alama, Avigyan Bhattacharya, Haoyang He, Seungchan Kim, Yuheng
# Qiu, Wenshan Wang, Cherie Ho, Nikhil Keetha, Sebastian Scherer)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without
# limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so, subject to the following
# conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions
# of the Software.
#
# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
# TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
# CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

# Portions of this file are derived from RADSeg (MIT License):
#
# Copyright 2025 Carnegie Mellon University (Omar Alama, Darshil Jariwala, Avigyan Bhattacharya, Seungchan Kim,
# Wenshan Wang, Sebastian Scherer)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without
# limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so, subject to the following
# conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions
# of the Software.
#
# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
# TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
# CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""NARADIO: NACLIP-style key-key attention with a Gaussian spatial prior in the last block.

A port of `GaussKernelAttn` from RayFronts (which adapts NACLIP's attention to RADIO).
"""
import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Block

from .backbone import AttentionReplacement, ReplacedAttentionBlock
from .registry import register_last_block_modifier


def _gaussian_window(dim1: int, dim2: int, std: float, device) -> torch.Tensor:
    """Isotropic 2D Gaussian of shape (dim1, dim2) with peak 1 at the center."""
    c = 1.0 / (std * math.sqrt(2))
    s1 = -(dim1 - 1) / 2.0
    k1 = torch.linspace(s1 * c, (s1 + dim1 - 1) * c, dim1, device=device)
    s2 = -(dim2 - 1) / 2.0
    k2 = torch.linspace(s2 * c, (s2 + dim2 - 1) * c, dim2, device=device)
    d2 = (torch.stack(torch.meshgrid(k1, k2, indexing='ij')) ** 2).sum(0)
    return torch.exp(-d2)


def spatial_prior(h: int, w: int, std: float, num_prefix: int, device=None, legacy_grid_order: bool = False) -> torch.Tensor:
    """Additive attention prior of shape (num_prefix + h*w, num_prefix + h*w).

    Entry (i, j) for patches i, j is `exp(-|p_i - p_j|^2 / (2 std^2))` over patch-grid coordinates; rows
    and columns of prefix tokens are zero. `legacy_grid_order=True` builds the grid as (w, h), as RayFronts
    did; that equals the (h, w) prior only on square grids.
    """
    d1, d2 = (w, h) if legacy_grid_order else (h, w)
    window = _gaussian_window(2 * d1 - 1, 2 * d2 - 1, std, device)
    eye = torch.einsum('ij,kl->ijkl', torch.eye(d1, device=device), torch.eye(d2, device=device))
    eye = eye.permute(0, 3, 1, 2).contiguous()
    out = F.conv2d(eye.view(-1, d1, d2).unsqueeze(1), window.unsqueeze(0).unsqueeze(1), padding='same').squeeze(1)
    out = out.view(d1 * d2, d1 * d2)
    if num_prefix > 0:
        n = d1 * d2
        out = torch.vstack([torch.zeros((num_prefix, n), device=device), out])
        out = torch.hstack([torch.zeros((n + num_prefix, num_prefix), device=device), out])
    return out


class NARadioAttention(AttentionReplacement):
    """NARADIO's attention, which `build_naradio` runs instead of the last block's `attn`: attention logits
    `k k^T * scale` (`attn_type='qk'` keeps the native `q k^T`), plus the Gaussian `spatial_prior` over the patch
    grid it is called with (`gauss=False` drops it), then softmax, values and `proj`.

    Of the N tokens, the first N - h*w are prefix tokens, whose rows and columns of the prior are zero. One prior is
    cached per device and rebuilt when the grid, the prefix count, `gauss_std` or `legacy_grid_order` changes.
    """

    def __init__(self, attn: Attention, attn_type: str = 'kk', gauss_std: float = 7.0, gauss: bool = True,
                 legacy_grid_order: bool = False):
        super().__init__(attn)
        if attn_type not in ('kk', 'qk'):
            raise ValueError(f"attn must be 'kk' or 'qk', not {attn_type!r}")
        self.attn_type = attn_type
        self.gauss_std = float(gauss_std)
        self.gauss = gauss
        self.legacy_grid_order = legacy_grid_order
        # One (settings, prior) pair per device, with settings = (grid, gauss_std, num_prefix, legacy_grid_order).
        self._priors: Dict[str, Tuple[tuple, torch.Tensor]] = dict()

    def _prior(self, grid: Tuple[int, int], num_prefix: int, device) -> torch.Tensor:
        settings = (tuple(grid), self.gauss_std, num_prefix, self.legacy_grid_order)
        cached = self._priors.get(str(device))
        if cached is None or cached[0] != settings:
            cached = settings, spatial_prior(*grid, self.gauss_std, num_prefix, device, self.legacy_grid_order)
            self._priors[str(device)] = cached
        return cached[1]

    def forward(self, x: torch.Tensor, patch_grid: Tuple[int, int]) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.heads_qkv(x)
        logits = (k if self.attn_type == 'kk' else q) @ k.transpose(-2, -1) * self.scale
        if self.gauss:
            logits = logits + self._prior(patch_grid, N - patch_grid[0] * patch_grid[1], x.device).to(logits.dtype)
        out = (self.attn_drop(logits.softmax(dim=-1)) @ v).transpose(1, 2).reshape(B, N, C)
        return self.project(out)


@register_last_block_modifier('naradio')
def build_naradio(block: Block, attn: str = 'kk', gauss_std: float = 7.0, gauss: bool = True,
                  legacy_grid_order: bool = False) -> ReplacedAttentionBlock:
    """The `naradio` last-block modifier: the timm `Block` `block` with `NARadioAttention` instead of its attention
    (`attn`, `gauss_std`, `gauss` and `legacy_grid_order` are its settings). The returned module holds the block's
    own submodules; the block does not change. NaViT blocks (RoPE-2D) are not supported."""
    if not isinstance(block, Block):
        raise ValueError(f'naradio needs a timm Block; the last block is a {type(block).__name__}. '
                         'On a NaViT backbone, use scra_c or scra_p.')
    return ReplacedAttentionBlock(block, NARadioAttention(block.attn, attn_type=attn, gauss_std=gauss_std, gauss=gauss,
                                                          legacy_grid_order=legacy_grid_order))
