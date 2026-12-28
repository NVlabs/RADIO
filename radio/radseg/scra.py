# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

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

"""Self-Correlating Recursive Attention (SCRA), RADSeg's last-block modifier, in two variants: SCRA-c (`scra_c`), as
RADSeg's released code implements it, and SCRA-p (`scra_p`), as the RADSeg paper's equations give it. Neither refines
the other. Their names before 2026-11-18, `scra_v1` and `scra_v2`, still work (`radio.radseg.registry`).

Both build a module from the backbone's last block that holds the block's own submodules under their names; the
block does not change. Each variant has a timm-ViT form and a NaViT form (`NaViTBlock`, RoPE-2D); the builders pick
by the block's type.
"""
import warnings
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Block

from ..vision_transformer_navit import NaViTBlock
from .backbone import (AttentionReplacement, NaViTAttentionReplacement, ReplacedAttentionBlock,
                       ReplacedAttentionNaViTBlock)
from .registry import register_last_block_modifier


def _route(logits: torch.Tensor) -> torch.Tensor:
    """Correlation logits -> routing weights: negative correlations are masked, then a row softmax."""
    return logits.masked_fill(logits < 0, float('-inf')).softmax(dim=-1)


class SCRAAttention(AttentionReplacement):
    """SCRA-c's attention, which `build_scra_c` runs instead of the last block's `attn`.

    The native multi-head attention runs first. Its output goes through `proj` and is cut into
    `head_dim` slices; per slice, `softmax(tau * cos)` over the tokens (negative cosines masked)
    replaces the query-key attention for that head's values. The result goes through `proj` again.
    The patch grid is not used.
    """

    def __init__(self, attn: Attention, tau: float = 10.0):
        super().__init__(attn)
        self.tau = float(tau)

    def forward(self, x: torch.Tensor, patch_grid: Tuple[int, int]) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.heads_qkv(x)
        attn = self.attn_drop((q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1))
        native = (attn @ v).transpose(1, 2).reshape(B, N, C)
        corr = self.project(native)
        corr = F.normalize(corr.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2), dim=-1)
        routed = _route(self.tau * (corr @ corr.transpose(-2, -1))) @ v
        return self.project(routed.transpose(1, 2).reshape(B, N, C))


class SCRAPaperBlock(nn.Module):
    """SCRA-p, which computes the last block's output tokens from its input tokens.

    The native block runs first. `softmax(tau * cos)` over its output tokens (negative cosines masked),
    shared by every head, then routes values recomputed from `norm1(x)`; the block's residual,
    LayerScale and MLP follow as in the native block. The patch grid is not used.
    """

    _PARTS = ('norm1', 'attn', 'ls1', 'drop_path1', 'norm2', 'mlp', 'ls2', 'drop_path2')

    def __init__(self, block: Block, tau: float = 10.0):
        super().__init__()
        for name in self._PARTS:
            setattr(self, name, getattr(block, name))
        self.tau = float(tau)

    def forward(self, x: torch.Tensor, patch_grid: Tuple[int, int]) -> torch.Tensor:
        out = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        out = out + self.drop_path2(self.ls2(self.mlp(self.norm2(out))))

        t = F.normalize(out, dim=-1)
        route = _route(self.tau * (t @ t.transpose(-2, -1)))
        B, N, C = x.shape
        attn = self.attn
        v = attn.qkv(self.norm1(x)).reshape(B, N, 3, attn.num_heads, attn.head_dim)[:, :, 2].transpose(1, 2)
        h = (route.unsqueeze(1) @ v).transpose(1, 2).reshape(B, N, C)
        h = x + self.drop_path1(self.ls1(attn.proj_drop(attn.proj(h))))
        return h + self.drop_path2(self.ls2(self.mlp(self.norm2(h))))


class SCRANaViTAttention(NaViTAttentionReplacement):
    """SCRA-c's attention for a `NaViTBlock`, which `build_scra_c` runs instead of the block's
    `VarlenRoPEAttention`.

    As in `SCRAAttention`, the native multi-head attention runs first: here the block's own attention, with RoPE on
    q and k at the block's positions (`native`). Its output, after `proj`, is cut into `head_dim` slices; per slice,
    `softmax(tau * cos)` over the tokens (negative cosines masked) replaces the query-key attention for that head's
    values, which RoPE does not rotate. The result goes through `proj` again. The patch grid is not used.
    """

    def __init__(self, attn: nn.Module, tau: float = 10.0):
        super().__init__(attn)
        self.tau = float(tau)

    def forward(self, x: torch.Tensor, patch_grid: Tuple[int, int], position_ids: Optional[torch.Tensor] = None,
                attn_info: Optional[dict] = None) -> torch.Tensor:
        B, N, C = x.shape
        corr = self.native(x, position_ids, attn_info)
        corr = F.normalize(corr.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2), dim=-1)
        routed = _route(self.tau * (corr @ corr.transpose(-2, -1))) @ self.values(x)
        return self.project(routed.transpose(1, 2).reshape(B, N, C))


class SCRAPaperNaViTBlock(nn.Module):
    """SCRA-p for a `NaViTBlock`: `SCRAPaperBlock` with the NaViT block's pre/post norms and no drop path.

    The native block runs first, with RoPE at the block's positions (`native`). `softmax(tau * cos)` over its output
    tokens (negative cosines masked), shared by every head, then routes values recomputed from `norm_attn_pre(x)`,
    which RoPE does not rotate; the block's residual, `norm_attn_post`, LayerScale and MLP follow as in the native
    block. The patch grid is not used.
    """

    _PARTS = ('norm_attn_pre', 'attn', 'norm_attn_post', 'ls1', 'norm_mlp_pre', 'mlp', 'norm_mlp_post', 'ls2')

    def __init__(self, block: NaViTBlock, tau: float = 10.0):
        super().__init__()
        for name in self._PARTS:
            setattr(self, name, getattr(block, name))
        self.tau = float(tau)

    def native(self, x: torch.Tensor, position_ids: Optional[torch.Tensor] = None,
               attn_info: Optional[dict] = None) -> torch.Tensor:
        """The native block's output tokens: `NaViTBlock.forward` on this module's submodules (the block's own, under
        its names)."""
        return NaViTBlock.forward(self, x, position_ids=position_ids, attn_info=attn_info)

    def forward(self, x: torch.Tensor, patch_grid: Tuple[int, int], position_ids: Optional[torch.Tensor] = None,
                attn_info: Optional[dict] = None) -> torch.Tensor:
        out = self.native(x, position_ids, attn_info)

        t = F.normalize(out, dim=-1)
        route = _route(self.tau * (t @ t.transpose(-2, -1)))
        B, N, C = x.shape
        attn = self.attn
        v = attn.qkv(self.norm_attn_pre(x)).reshape(B, N, 3, attn.num_heads, attn.head_dim)[:, :, 2].transpose(1, 2)
        h = (route.unsqueeze(1) @ v).transpose(1, 2).reshape(B, N, C)
        h = x + self.ls1(self.norm_attn_post(attn.proj_drop(attn.proj(h))))
        return h + self.ls2(self.norm_mlp_post(self.mlp(self.norm_mlp_pre(h))))


@register_last_block_modifier('scra_c')
def build_scra_c(block: nn.Module, tau: float = 10.0) -> nn.Module:
    """The `scra_c` last-block modifier (SCRA-c): the timm `Block` `block` with `SCRAAttention` (routing weights
    `softmax(tau * cos)`) instead of its attention, or a `NaViTBlock` with `SCRANaViTAttention`. The returned module
    holds the block's own submodules; the block does not change."""
    if isinstance(block, NaViTBlock):
        return ReplacedAttentionNaViTBlock(block, SCRANaViTAttention(block.attn, tau=tau))
    return ReplacedAttentionBlock(block, SCRAAttention(block.attn, tau=tau))


@register_last_block_modifier('scra_p')
def build_scra_p(block: nn.Module, tau: float = 10.0) -> nn.Module:
    """The `scra_p` last-block modifier (SCRA-p): `SCRAPaperBlock` (routing weights `softmax(tau * cos)`) on the timm
    `Block` `block`, or `SCRAPaperNaViTBlock` on a `NaViTBlock`. The returned module holds the block's own submodules;
    the block does not change."""
    if isinstance(block, NaViTBlock):
        return SCRAPaperNaViTBlock(block, tau=tau)
    return SCRAPaperBlock(block, tau=tau)


# The names before 2026-11-18, when SCRA v1 and v2 became SCRA-c and SCRA-p.
build_scra_v1, build_scra_v2 = build_scra_c, build_scra_p
SCRAv2Block, SCRAv2NaViTBlock = SCRAPaperBlock, SCRAPaperNaViTBlock
_OLD_VARIANTS = dict(v1='c', v2='p')


def build_scra(block: Block, variant: str = 'c', tau: float = 10.0) -> nn.Module:
    """SCRA for the last block `block`: `variant='c'` (SCRA-c, `build_scra_c`) or `'p'` (SCRA-p, `build_scra_p`).
    The old variant names 'v1' and 'v2' still work, with a FutureWarning."""
    if variant in _OLD_VARIANTS:
        warnings.warn(f"SCRA variant {variant!r} is now {_OLD_VARIANTS[variant]!r} (SCRA v1 and v2 are SCRA-c and "
                      "SCRA-p); the old name is deprecated.", FutureWarning, stacklevel=2)
        variant = _OLD_VARIANTS[variant]
    builders = dict(c=build_scra_c, p=build_scra_p)
    if variant not in builders:
        raise ValueError(f"Unknown SCRA variant {variant!r}; use 'c' or 'p'.")
    return builders[variant](block, tau=tau)
