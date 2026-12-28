# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""List-of-tensor input for CPE-enabled timm ViTs.

`enable_navit(model)` reclasses a timm `VisionTransformer` (after `enable_cpe`) and its
`Attention` / `Block` modules so that `forward_features` also accepts a list of (C, H_i, W_i)
images. All tokens are packed into one sequence and attended with FlashAttention's varlen kernel
(`cu_seqlens`), so images do not attend to each other. Tensor input keeps the original path.
"""
from itertools import accumulate
from typing import Dict, List, Optional, Tuple, Type

import torch
from torch import nn
from timm.models import VisionTransformer
from timm.models.vision_transformer import Attention, Block

from .vision_transformer_navit import flash_attn_varlen_func, is_flash_attn_available


class _ListInputAttentionMixin:
    # `attn_info` is keyword-only: timm's positional second argument is `attn_mask`.
    def forward(self, x: torch.Tensor, *args, attn_info: Optional[Dict] = None, **kwargs) -> torch.Tensor:
        if attn_info is None or 'cu_seqlens' not in attn_info:
            return super().forward(x, *args, **kwargs)

        total_tokens = x.shape[0]
        qkv = self.qkv(x).reshape(total_tokens, 3, self.num_heads, self.head_dim)
        # The varlen kernel takes fp16 or bf16: keep a half dtype (autocast or a half model), cast fp32 to bf16.
        dtype = qkv.dtype if qkv.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        q, k, v = qkv.unbind(1)
        q, k = self.q_norm(q), self.k_norm(k)
        out = flash_attn_varlen_func(
            q.to(dtype), k.to(dtype), v.to(dtype),
            cu_seqlens_q=attn_info['cu_seqlens'],
            cu_seqlens_k=attn_info['cu_seqlens'],
            max_seqlen_q=attn_info['max_seqlen'],
            max_seqlen_k=attn_info['max_seqlen'],
            softmax_scale=self.scale,
        )
        if isinstance(out, tuple):  # FA3 returns (out, lse)
            out = out[0]
        out = out.reshape(total_tokens, -1).to(x.dtype)
        norm = getattr(self, 'norm', None)
        if norm is not None:
            out = norm(out)
        return self.proj_drop(self.proj(out))


class _ListInputBlockMixin:
    def forward(self, x: torch.Tensor, *args, attn_info: Optional[Dict] = None, **kwargs) -> torch.Tensor:
        if attn_info is None:
            return super().forward(x, *args, **kwargs)
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_info=attn_info)))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class _ListInputViTMixin:
    # Register-token recording, as on a NaViT (`vision_transformer_navit.NaViT`), for a caption decoder trained with
    # `memory_registers`. While `record_register_tokens` is True, each forward appends its images' register tokens,
    # (num_images, num_registers, C), to `recorded_register_tokens`: the rows of the final output (after `norm`) that
    # follow each image's CLS tokens, so they come from the same tensor as the patch tokens. Appending keeps every image
    # of a list that RADIOModel runs image by image, in input order. Off by default, and the output is the same either
    # way.
    record_register_tokens = False
    recorded_register_tokens: Optional[torch.Tensor] = None

    @property
    def num_register_tokens(self) -> int:
        return self.patch_generator.num_registers

    def forward_features(self, x):
        if not isinstance(x, (list, tuple)):
            y = super().forward_features(x)
            if self.record_register_tokens:
                self._record_register_tokens(y[:, self.patch_generator.num_cls_tokens:self.patch_generator.num_skip])
            return y
        return self.forward_features_packed(list(x))

    def _record_register_tokens(self, registers: torch.Tensor) -> None:
        """Appends `registers`, (num_images, num_registers, C), to `recorded_register_tokens` while
        `record_register_tokens` is on. The record is a copy: it keeps no view of the output."""
        if not self.record_register_tokens or self.num_register_tokens == 0:
            return
        prev = self.recorded_register_tokens
        self.recorded_register_tokens = registers.clone() if prev is None else torch.cat([prev, registers])

    def forward_features_packed(self, images: List[torch.Tensor]) -> List[torch.Tensor]:
        """Run (C, H_i, W_i) images as one packed sequence; returns per-image tokens (L_i, C)."""
        if flash_attn_varlen_func is None:
            raise RuntimeError(
                'List input to `forward_features` needs the flash-attn varlen kernel on CUDA, and flash-attn is not '
                'installed. `RADIOModel` accepts list input without it: it runs the images one by one.')
        seqs = []
        for img in images:
            out = self.patch_generator(img.unsqueeze(0))
            seqs.append((out[0] if isinstance(out, tuple) else out).squeeze(0))
        lens = [s.shape[0] for s in seqs]
        cu_seqlens = torch.tensor([0, *accumulate(lens)], dtype=torch.int32, device=seqs[0].device)
        attn_info = {'cu_seqlens': cu_seqlens, 'max_seqlen': max(lens)}
        x = torch.cat(seqs, dim=0)
        for blk in self.blocks:
            x = blk(x, attn_info=attn_info)
        x = self.norm(x)
        tokens = list(x.split(lens, dim=0))
        if self.record_register_tokens:
            first, end = self.patch_generator.num_cls_tokens, self.patch_generator.num_skip
            self._record_register_tokens(torch.stack([t[first:end] for t in tokens]))
        return tokens


_CLASS_CACHE: Dict[Tuple[Type, Type], Type] = {}


def _reclass(obj: nn.Module, mixin: Type) -> None:
    cls = type(obj)
    if issubclass(cls, mixin):
        return
    key = (cls, mixin)
    new_cls = _CLASS_CACHE.get(key)
    if new_cls is None:
        name = f'ListInput_{cls.__name__}'
        new_cls = type(name, (mixin, cls), {'__module__': __name__, '__qualname__': name})
        _CLASS_CACHE[key] = new_cls
    obj.__class__ = new_cls


def enable_navit(model: nn.Module) -> nn.Module:
    """Let a CPE-enabled timm VisionTransformer take a list of different-size images."""
    if not isinstance(model, VisionTransformer) or getattr(model, 'patch_generator', None) is None:
        raise ValueError('enable_navit expects a timm VisionTransformer with CPE enabled')
    for m in model.modules():
        if isinstance(m, Attention):
            _reclass(m, _ListInputAttentionMixin)
        elif isinstance(m, Block):
            _reclass(m, _ListInputBlockMixin)
    _reclass(model, _ListInputViTMixin)
    return model


def supports_packed_list(model: nn.Module, device: torch.device) -> bool:
    """True when `model.forward_features` can run a list of images as one packed sequence.

    The model, every block and every block's `attn` must still be the classes `enable_navit` made: a
    block or attention replaced afterwards cannot take `attn_info`, so such a model runs per image."""
    return (isinstance(model, _ListInputViTMixin)
            and all(isinstance(b, _ListInputBlockMixin) and isinstance(getattr(b, 'attn', None), _ListInputAttentionMixin)
                    for b in model.blocks)
            and is_flash_attn_available() and device.type == 'cuda')
