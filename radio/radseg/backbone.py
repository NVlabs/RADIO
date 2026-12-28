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

from typing import Callable, Optional, Tuple

import torch
from torch import nn
from timm.models.vision_transformer import Attention, Block, VisionTransformer

from ..radio1d import RADIO1D
from ..vision_transformer_navit import NaViT, NaViTBlock, VarlenRoPEAttention


def timm_vit_backbone(radio) -> VisionTransformer:
    """The CPE timm ViT inside a `RADIOModel`, after checking that RADSeg's last-block modifiers apply to it.

    RADSeg recomputes the last timm `Block` from the tokens entering it and reads the prefix-token count from the
    `ViTPatchGenerator`, so NaViT, E-RADIO, RADIO1D and other backbones are rejected, as is ViTDet
    windowed attention (it reorders tokens inside the blocks). `radseg_backbone` also accepts a NaViT.
    """
    vit = radio.model
    if not isinstance(vit, VisionTransformer) or isinstance(vit, RADIO1D) or getattr(vit, 'patch_generator', None) is None:
        raise ValueError('RADSeg needs a timm ViT backbone with a CPE ViTPatchGenerator; '
                         f'this model\'s backbone is {type(vit).__name__}.')
    if getattr(radio, 'window_size', None) is not None:
        raise ValueError('RADSeg does not support ViTDet windowed attention (vitdet_window_size).')
    return vit


def radseg_backbone(radio) -> nn.Module:
    """The backbone inside a `RADIOModel`, after checking that RADSeg's last-block modifiers apply to it: a CPE timm
    ViT (`timm_vit_backbone`) or a NaViT.

    For a NaViT, RADSeg re-runs the last `NaViTBlock` with the RoPE positions and attention info that the block ran
    with, and reads the prefix-token count from the NaViT. A NaViT with ViTDet windows (`vitdet_config`), which
    reorders tokens inside the blocks, is rejected, as is ViTDet windowed attention on the RADIO model.
    """
    model = radio.model
    if not isinstance(model, NaViT):
        return timm_vit_backbone(radio)
    if model.vitdet_config is not None:
        raise ValueError('RADSeg does not support a NaViT with ViTDet windowed attention (vitdet_config).')
    if getattr(radio, 'window_size', None) is not None:
        raise ValueError('RADSeg does not support ViTDet windowed attention (vitdet_window_size).')
    return model


def unmodified_last_block(radio) -> nn.Module:
    """The backbone's last block: a timm `Block` with a timm `Attention`, or for a NaViT a `NaViTBlock` with global
    `VarlenRoPEAttention`."""
    backbone = radseg_backbone(radio)
    block = backbone.blocks[-1]
    if isinstance(backbone, NaViT):
        if not isinstance(block, NaViTBlock) or not isinstance(block.attn, VarlenRoPEAttention) \
                or block.attn.self_attn_kernel_size is not None:
            raise ValueError('The last block is not a NaViTBlock with global VarlenRoPEAttention: '
                             f'{type(block).__name__} with {type(getattr(block, "attn", None)).__name__}.')
        return block
    if not isinstance(block, Block) or not isinstance(block.attn, Attention):
        raise ValueError('The last block is not a timm Block with a timm Attention: '
                         f'{type(block).__name__} with {type(getattr(block, "attn", None)).__name__}.')
    return block


class AttentionReplacement(nn.Module):
    """Base class for modules that a `ReplacedAttentionBlock` runs instead of a timm `Attention`.

    It holds the attention's own submodules, under timm's names and in timm's order: nothing is copied, and its
    state-dict keys are the attention's. `forward(x, patch_grid)` takes the block's normalized (B, N, C) tokens and
    the input's (h, w) patch grid.
    """

    def __init__(self, attn: Attention):
        super().__init__()
        self.num_heads = attn.num_heads
        self.head_dim = attn.head_dim
        self.scale = attn.scale
        self.qkv = attn.qkv
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.attn_drop = attn.attn_drop
        self.norm = getattr(attn, 'norm', nn.Identity())  # timm < 1.0 has no `norm`
        self.proj = attn.proj
        self.proj_drop = attn.proj_drop

    def heads_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """q, k, v as (B, heads, N, head_dim), with `q_norm` / `k_norm` applied."""
        B, N, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        return self.q_norm(q), self.k_norm(k), v

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """timm's output projection of (B, N, C) tokens: `norm`, `proj`, `proj_drop`."""
        return self.proj_drop(self.proj(self.norm(x)))


class ReplacedAttentionBlock(nn.Module):
    """A timm `Block`'s forward with `attn` instead of the block's attention.

    It holds the block's other submodules (norms, MLP, LayerScale, drop path), so nothing is copied and the block
    does not change. `forward(x, patch_grid)` maps the (B, N, C) tokens entering the block to its output tokens and
    passes `patch_grid` on to `attn`.
    """

    def __init__(self, block: Block, attn: nn.Module):
        super().__init__()
        self.norm1 = block.norm1
        self.attn = attn
        for name in ('ls1', 'drop_path1', 'norm2', 'mlp', 'ls2', 'drop_path2'):
            setattr(self, name, getattr(block, name))

    def forward(self, x: torch.Tensor, patch_grid: Tuple[int, int]) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), patch_grid)))
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))


class NaViTAttentionReplacement(nn.Module):
    """Base class for modules that a `ReplacedAttentionNaViTBlock` runs instead of a NaViT block's
    `VarlenRoPEAttention`.

    It holds the attention's own submodules under their names: nothing is copied, and its state-dict keys are the
    attention's. `forward(x, patch_grid, position_ids, attn_info)` takes the block's pre-normalized (B, N, C) tokens,
    the input's (h, w) patch grid, and the RoPE positions and attention info that the block ran with.
    """

    def __init__(self, attn: VarlenRoPEAttention):
        super().__init__()
        self.num_heads = attn.num_heads
        self.head_dim = attn.head_dim
        self.scale = attn.scale
        self.attn_drop_p = attn.attn_drop_p
        self.qkv = attn.qkv
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.proj = attn.proj
        self.proj_drop = attn.proj_drop
        self.rope = attn.rope

    def native(self, x: torch.Tensor, position_ids: Optional[torch.Tensor], attn_info: Optional[dict]) -> torch.Tensor:
        """The attention's own output on (B, N, C) tokens: `VarlenRoPEAttention`'s batched path (`q_norm` / `k_norm`,
        RoPE on q and k, attention, `proj`) on this module's submodules."""
        return VarlenRoPEAttention._forward_batched(self, x, position_ids, attn_info)

    def values(self, x: torch.Tensor) -> torch.Tensor:
        """v as (B, heads, N, head_dim). RoPE rotates only q and k."""
        B, N, _ = x.shape
        return self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)[:, :, 2].transpose(1, 2)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """The output projection of (B, N, C) tokens: `proj`, `proj_drop`."""
        return self.proj_drop(self.proj(x))


class ReplacedAttentionNaViTBlock(nn.Module):
    """A `NaViTBlock`'s forward with `attn` instead of the block's attention.

    It holds the block's other submodules (pre/post norms, MLP, LayerScale), so nothing is copied and the block does
    not change. `forward(x, patch_grid, position_ids, attn_info)` maps the (B, N, C) tokens entering the block to its
    output tokens and passes the patch grid, the RoPE positions and the attention info on to `attn`.
    """

    def __init__(self, block: NaViTBlock, attn: nn.Module):
        super().__init__()
        self.norm_attn_pre = block.norm_attn_pre
        self.attn = attn
        for name in ('norm_attn_post', 'ls1', 'norm_mlp_pre', 'mlp', 'norm_mlp_post', 'ls2'):
            setattr(self, name, getattr(block, name))

    def forward(self, x: torch.Tensor, patch_grid: Tuple[int, int], position_ids: Optional[torch.Tensor] = None,
                attn_info: Optional[dict] = None) -> torch.Tensor:
        x = x + self.ls1(self.norm_attn_post(self.attn(self.norm_attn_pre(x), patch_grid, position_ids, attn_info)))
        return x + self.ls2(self.norm_mlp_post(self.mlp(self.norm_mlp_pre(x))))


class LastBlockHead(nn.Module):
    """The RADIO model's last block and what the model computes after it, run on the tokens entering that block.

    `forward(tokens, patch_grid)` maps the (B, N, C) tokens entering the backbone's last block to (B, C, h, w)
    features as `RADIOModel` computes its backbone features: the block, or the module that the last-block modifier
    `build` built from it; the backbone's final `norm`; the prefix tokens dropped; `radio.feature_normalizer`.
    With `build=None` the features are the model's own backbone features.

    For a NaViT backbone, `forward(tokens, patch_grid, position_ids=..., attn_info=...)` also takes the RoPE
    positions and attention info that the last block ran with and passes them to the block; the final norm is the
    NaViT's `norm_post` and the prefix tokens are its CLS and register tokens. These are the features of the NaViT's
    eval forward (`RADIOModel` on a (B, 3, H, W) tensor), without the Matryoshka truncation it applies in training.

    It holds the RADIO model's modules rather than copies of them, so `.to()`, `.half()` and `nn.DataParallel`
    reach them through both module paths.

    build: a last-block modifier, `build(block, **kwargs) -> nn.Module` (see `register_last_block_modifier`), or None.
    """

    def __init__(self, radio, build: Optional[Callable[..., nn.Module]] = None, **kwargs):
        super().__init__()
        backbone = radseg_backbone(radio)
        self.is_navit = isinstance(backbone, NaViT)
        self.modified = build is not None
        self.block = build(unmodified_last_block(radio), **kwargs) if self.modified else backbone.blocks[-1]
        self.norm = backbone.norm_post if self.is_navit else backbone.norm
        self.feature_normalizer = radio.feature_normalizer
        self.num_prefix = backbone.num_prefix_tokens if self.is_navit else backbone.patch_generator.num_skip

    def forward(self, tokens: torch.Tensor, patch_grid: Tuple[int, int], **block_kwargs) -> torch.Tensor:
        y = self.block(tokens, patch_grid, **block_kwargs) if self.modified else self.block(tokens, **block_kwargs)
        feats = self.feature_normalizer(self.norm(y)[:, self.num_prefix:])
        return feats.reshape(feats.shape[0], *patch_grid, feats.shape[2]).permute(0, 3, 1, 2)
