# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
import math
from typing import Dict, Optional

import torch
from torch import nn

from einops import rearrange
from timm.models.vision_transformer import Block

from .enable_spectral_reparam import disable_spectral_reparam, enable_spectral_reparam
from .adaptor_base import AdaptorModuleBase
from .adaptor_mlp import MLP2


class AttnFDHead(AdaptorModuleBase):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_inner: int = 0,
        pre_norm: bool = False,
        device: torch.device = None,
        upsample_factor: int = 1,
        upsample_rank: int = 0,
        **kwargs  # Ignore kwargs that might be to other "mlp" verions, e.g. teacher_summary_idxs
    ) -> None:
        super().__init__(requires_summary_and_spatial=False)
        from timm.models.vision_transformer import Block
        self.blocks = nn.Sequential(*[
            Block(input_size, num_heads=16, init_values=1e-5)
            for _ in range(2)
        ])
        self.upsample_factor = upsample_factor
        self.mlp = MLP2(input_size, hidden_size, output_size,
                        num_inner=0, pre_norm=pre_norm, device=device,
                        upsample_factor=upsample_factor, upsample_rank=upsample_rank, **kwargs)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        x = self.blocks(x)
        x = self.mlp(x)
        return x


class AttnFDHeadRoPE(AdaptorModuleBase):
    """Self-attention feature head with 2D RoPE, as stored in C-RADIOv5 checkpoints.

    Two NaViT blocks (`norm_attn_pre` / `norm_mlp_pre`, qkv bias, LayerScale, RoPE2D), then an
    MLP2 without inner blocks. Built from the in-repo `NaViTBlock` / `RoPE2D`, so the math matches
    training. Older checkpoints use `AttnFDHead`; `create_mlp_from_state` picks between them from
    the state-dict keys.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_inner: int = 0,
        pre_norm: bool = False,
        device: torch.device = None,
        upsample_factor: int = 1,
        upsample_rank: int = 0,
        num_heads: int = 16,
        num_layers: int = 2,
        rope_base: float = 10000.0,
        rope_fraction: float = 0.75,
        init_values: float = 1e-5,
        **kwargs,  # Ignore kwargs meant for other head versions
    ) -> None:
        super().__init__(requires_summary_and_spatial=False)
        from .vision_transformer_navit import RoPE2D, NaViTBlock

        self.num_heads = num_heads
        self.rope = RoPE2D(input_size // num_heads, base=rope_base, rope_fraction=rope_fraction)
        self.blocks = nn.ModuleList([
            NaViTBlock(
                dim=input_size,
                num_heads=num_heads,
                rope=self.rope,
                mlp_ratio=4.0,
                qkv_bias=True,
                proj_drop=0.0,
                init_values=init_values,
            )
            for _ in range(num_layers)
        ])
        self.mlp = MLP2(input_size, hidden_size, output_size,
                        num_inner=0, pre_norm=pre_norm, device=device,
                        upsample_factor=upsample_factor, upsample_rank=upsample_rank, **kwargs)
        # GenericAdaptor reads `feat_mlp.upsample_factor` for the NCHW reshape.
        self.upsample_factor = self.mlp.upsample_factor

    @torch.no_grad()
    def _position_ids(self, grid_h: int, grid_w: int, device) -> torch.Tensor:
        # Row-major (row, col) ids, matching the row-major patch-token order.
        rows = torch.arange(grid_h, device=device, dtype=torch.float32)
        cols = torch.arange(grid_w, device=device, dtype=torch.float32)
        rg, cg = torch.meshgrid(rows, cols, indexing='ij')
        return torch.stack([rg.flatten(), cg.flatten()], dim=-1)  # (H*W, 2)

    def forward(self, x: torch.Tensor, images: torch.Tensor = None,
                patch_size: int = None, **kwargs) -> torch.Tensor:
        B, N, _ = x.shape
        if images is not None and patch_size is not None:
            grid_h = images.shape[-2] // patch_size
            grid_w = images.shape[-1] // patch_size
        else:
            side = math.isqrt(N)
            if side * side != N:
                raise ValueError(f'Cannot infer a square grid from {N} tokens; pass `images` and `patch_size`')
            grid_h = grid_w = side
        if grid_h * grid_w != N:
            raise ValueError(f'Grid {grid_h}x{grid_w} does not match {N} tokens')

        position_ids = self._position_ids(grid_h, grid_w, x.device).unsqueeze(0).expand(B, -1, -1)
        attn_info: dict = {}
        # The RoPE attention runs in bf16 as in training; GenericAdaptor casts the result back. A head cast to fp16 runs
        # in fp16: CPU autocast leaves LayerNorm inputs as they are, so bf16 activations would reach fp16 LayerNorms.
        dtype = torch.float16 if self.mlp.fc1.weight.dtype == torch.float16 else torch.bfloat16
        with torch.autocast(device_type=x.device.type, dtype=dtype):
            for blk in self.blocks:
                x = blk(x, position_ids=position_ids, attn_info=attn_info)
            x = self.mlp(x, images=images, patch_size=patch_size)
        return x
