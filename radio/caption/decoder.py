# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""The caption decoder: a causal text decoder that cross-attends to RADIO's backbone patch tokens.

Each pre-LN block runs:
- causal self-attention with a 1D rotary embedding over token positions (position 0 is BOS);
- cross-attention to the backbone tokens (the memory: the patch tokens, after the register tokens for a decoder
  trained with `memory_registers`) with no positional encoding. Each block has its own LayerNorm over the raw
  `memory_dim`-wide tokens and its own K/V projections from that width;
- a GELU MLP.
A final LayerNorm and a bias-free vocabulary head follow. The module tree and the state-dict keys are those of
the training checkpoints' `caption_decoder.*` entries.

Numerics follow the training code:
- q, k and v are cast to bfloat16 for every attention call, and the output is cast back to q's dtype;
- the RoPE cos/sin are computed in fp32 and rounded to q's dtype. On CUDA, when flash-attn is installed, q and k are
  rotated by flash-attn's fused rotary kernel, as the training code does: the rotation runs in fp32 and is rounded
  once to q's dtype. Otherwise (CPU, or no flash-attn) they are rotated by the half-split formula in q's dtype, the
  training code's fallback;
- `forward` (teacher forcing) computes the vocabulary head in fp32 with autocast disabled.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# RADIO's guard for flash-attn's fused rotary kernel. The module is imported, not its names: `apply_rope` reads
# `_FUSED_ROTARY_AVAILABLE` and `_apply_rotary_emb_fused` at every call, so setting the flag switches the path.
from .. import vision_transformer_navit as _navit
from ..enable_spectral_reparam import disable_spectral_reparam, enable_spectral_reparam

DEFAULT_MAX_LEN: Dict[str, int] = {'cap': 16384, 'aref': 2048, 'gcap': 4096, 'det': 16384, 'cdet': 4096,
                                   'kpt': 256, 'kdet': 4096}


@dataclass
class CaptionDecoderConfig:
    """The decoder's shape, plus the decoding metadata stored with it.

    `max_len` maps a task key to its total-length limit (prompt plus generated tokens). `token_ids` holds the
    tokenizer ids the checkpoint was exported with, or None. `memory_registers` is True for a decoder trained with
    evfm's `caption_decoder.memory_registers`: its memory is each image's backbone register tokens followed by its
    patch tokens (`RADIOCaptioner.encode` builds it); otherwise the memory is the patch tokens.
    """
    dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    memory_dim: int = 1280
    vocab_size: int = 32000
    rope_base: float = 10000.0
    tokenizer: str = 'mistralai/Mistral-7B-v0.1'
    coord_bins: int = 500
    max_len: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_MAX_LEN))
    token_ids: Optional[Dict[str, Any]] = None
    memory_registers: bool = False

    @classmethod
    def from_checkpoint_config(cls, cfg: Mapping[str, Any], memory_dim: int) -> 'CaptionDecoderConfig':
        """Reads a checkpoint's `args.caption_decoder` block, the training config as written.

        - `dim`, `depth` and `num_heads` must be present.
        - `vocab_size`, `mlp_ratio`, `tokenizer` and `coord_bins` default to the training defaults, which are this
          class's defaults.
        - `max_len` entries that the block does not set take `DEFAULT_MAX_LEN`.
        - `token_ids` is carried when present.
        - `memory_registers` (the backbone's register tokens ahead of the patch tokens in the memory) is false when
          absent, as in training.
        Training-only keys are ignored.

        Raises ValueError unless `heterogeneous_memory` is true (the only memory layout this module builds),
        `rope_fraction` is 1.0 (RoPE on every channel) and `memory_registers`, when present, is true or false.
        """
        if not bool(cfg.get('heterogeneous_memory', False)):
            raise ValueError('caption decoder: only checkpoints trained with `heterogeneous_memory: true` are '
                             'supported (per-block K/V projections from the backbone width, no memory bridge)')
        rope_fraction = float(cfg.get('rope_fraction', 1.0))
        if rope_fraction != 1.0:
            raise ValueError(f'caption decoder: only rope_fraction 1.0 is supported, got {rope_fraction}')
        memory_registers = cfg.get('memory_registers', False)
        if not isinstance(memory_registers, bool):
            raise ValueError(f'caption decoder: memory_registers must be true or false, got {memory_registers!r}')
        missing = [k for k in ('dim', 'depth', 'num_heads') if k not in cfg]
        if missing:
            raise ValueError(f'caption decoder: the checkpoint config does not set {missing}')
        max_len = dict(DEFAULT_MAX_LEN)
        max_len.update({str(k): int(v) for k, v in (cfg.get('max_len') or {}).items()})
        token_ids = cfg.get('token_ids')
        return cls(dim=int(cfg['dim']), depth=int(cfg['depth']), num_heads=int(cfg['num_heads']),
                   mlp_ratio=float(cfg.get('mlp_ratio', cls.mlp_ratio)), memory_dim=int(memory_dim),
                   vocab_size=int(cfg.get('vocab_size', cls.vocab_size)),
                   tokenizer=str(cfg.get('tokenizer', cls.tokenizer)),
                   coord_bins=int(cfg.get('coord_bins', cls.coord_bins)), max_len=max_len,
                   token_ids=dict(token_ids) if token_ids is not None else None, memory_registers=memory_registers)


class RoPE1D(nn.Module):
    """Rotary embedding over token positions, half-split: channel i is rotated with channel i + head_dim / 2.

    The frequencies stay float32 under module casts such as `.half()` or `.to(torch.bfloat16)`.
    """
    inv_freq: Tensor

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        half = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def _apply(self, fn, *args, **kwargs):
        # A token's angle is `position * inv_freq`. A module cast such as `.half()` or `.to(torch.bfloat16)` would
        # round the frequencies, and the angle error grows with the position (0.9 rad by position 2047 in bf16),
        # so they stay float32 and only follow the device.
        inv_freq = self.inv_freq
        super()._apply(fn, *args, **kwargs)
        if self.inv_freq.dtype != torch.float32:
            self.inv_freq = inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    def forward(self, positions: Tensor) -> Tuple[Tensor, Tensor]:
        """Integer positions (..., T) -> fp32 (cos, sin), each (..., T, head_dim / 2)."""
        freqs = positions.float().unsqueeze(-1) * self.inv_freq
        return freqs.cos(), freqs.sin()


def _fused_rotary_applies(x: Tensor, cos: Tensor) -> bool:
    """True when `apply_rope` runs flash-attn's fused rotary kernel:
    - the kernel is available (RADIO's guard in `vision_transformer_navit`) and x is on CUDA (the kernel is Triton);
    - x is (B, H, T, head_dim) with head_dim <= 256, the kernel's limit;
    - cos is one table of exactly T rows for the whole batch: (T, head_dim / 2), with any leading dimensions of size 1.
      The kernel takes no one-row table broadcast over T, reads only the first T rows of a longer one, and rotates only
      the first 2 * width channels of a narrower one.
    Otherwise `apply_rope` runs the manual path. All checks are on host-side shapes."""
    return (_navit._FUSED_ROTARY_AVAILABLE and x.is_cuda and x.dim() == 4 and x.shape[-1] <= 256
            and cos.dim() >= 2 and cos.shape[-2] == x.shape[-2] and 2 * cos.shape[-1] == x.shape[-1]
            and all(n == 1 for n in cos.shape[:-2]))


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotates x (B, H, T, head_dim) by `RoPE1D`'s half-dim cos/sin, which are first rounded to x's dtype.

    - On CUDA with flash-attn installed, and positions shared by the batch, flash-attn's fused rotary kernel rotates
      x, as the training code does: in fp32, rounded once to x's dtype.
    - Otherwise the half-split formula runs in x's dtype, the training code's fallback.
    """
    if _fused_rotary_applies(x, cos):
        # As RADIO's NaViT RoPE calls the kernel: x as (B, T, H, head_dim), cos and sin as (T, head_dim / 2).
        cos = cos.to(x.dtype).reshape(cos.shape[-2:])
        sin = sin.to(x.dtype).reshape(sin.shape[-2:])
        out = _navit._apply_rotary_emb_fused(x.transpose(-3, -2), cos, sin, interleaved=False)
        return out.transpose(-3, -2).to(x.dtype)
    cos = cos.to(x.dtype).tile(2)
    sin = sin.to(x.dtype).tile(2)
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def _attention(q: Tensor, k: Tensor, v: Tensor, attn_mask: Optional[Tensor], is_causal: bool,
               scale: float) -> Tensor:
    """Scaled dot-product attention on bfloat16 q, k and v; the output is cast back to q's dtype."""
    out = F.scaled_dot_product_attention(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
                                         attn_mask=attn_mask, is_causal=is_causal, scale=scale)
    return out.to(q.dtype)


class SelfAttention(nn.Module):
    """Causal multi-head self-attention with `RoPE1D` on q and k.

    `cache` is used by generation only: an object with `update(k, v, layer_idx) -> (k, v, attn_mask, is_causal)`
    that stores this call's keys and values and returns the ones to attend over (`generation.KVCache`). Without a
    cache, attention is causal over the call's T tokens.
    """

    def __init__(self, dim: int, num_heads: int, layer_idx: int = 0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.layer_idx = layer_idx
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: Optional[Any] = None) -> Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn_mask, is_causal = None, True
        if cache is not None:
            k, v, attn_mask, is_causal = cache.update(k, v, self.layer_idx)
        out = _attention(q, k, v, attn_mask, is_causal, self.scale)
        return self.proj(out.transpose(1, 2).reshape(B, T, -1))


class CrossAttention(nn.Module):
    """Multi-head attention from the text tokens to the memory, with K/V projected from `memory_dim`."""

    def __init__(self, dim: int, num_heads: int, memory_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(memory_dim, dim)
        self.v_proj = nn.Linear(memory_dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def memory_kv(self, memory: Tensor) -> Tuple[Tensor, Tensor]:
        """Normalized memory (B, M, memory_dim) -> (k, v), each (B, H, M, head_dim)."""
        B, M, _ = memory.shape
        k = self.k_proj(memory).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(memory).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, x: Tensor, k: Tensor, v: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        out = _attention(q, k, v, attn_mask, False, self.scale)
        return self.out_proj(out.transpose(1, 2).reshape(B, T, D))


class DecoderBlock(nn.Module):
    """Pre-LN block: causal self-attention, cross-attention to the memory, GELU MLP."""

    def __init__(self, dim: int, num_heads: int, memory_dim: int, mlp_ratio: float = 4.0, layer_idx: int = 0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.self_attn_norm = nn.LayerNorm(dim)
        self.self_attn = SelfAttention(dim, num_heads, layer_idx)
        self.cross_attn_norm = nn.LayerNorm(dim)
        self.cross_attn_mem_norm = nn.LayerNorm(memory_dim)
        self.cross_attn = CrossAttention(dim, num_heads, memory_dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def memory_kv(self, memory: Tensor) -> Tuple[Tensor, Tensor]:
        """Raw memory (B, M, memory_dim) -> this block's (k, v), each (B, H, M, head_dim). The memory is cast to the
        block's parameter dtype (a no-op for an fp32 block)."""
        memory = memory.to(self.cross_attn_mem_norm.weight.dtype)
        return self.cross_attn.memory_kv(self.cross_attn_mem_norm(memory))

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, memory_k: Tensor, memory_v: Tensor,
                cross_mask: Optional[Tensor] = None, cache: Optional[Any] = None) -> Tensor:
        """`cross_mask` is a (B, 1, 1, M) bool mask over the memory, True = attend."""
        x = x + self.self_attn(self.self_attn_norm(x), cos, sin, cache)
        x = x + self.cross_attn(self.cross_attn_norm(x), memory_k, memory_v, cross_mask)
        return x + self.mlp(self.mlp_norm(x))


class CaptionDecoder(nn.Module):
    """The caption decoder. See the module docstring for the architecture and numerics."""

    def __init__(self, config: CaptionDecoderConfig):
        super().__init__()
        if config.depth < 1 or config.dim % config.num_heads or (config.dim // config.num_heads) % 2:
            raise ValueError(f'caption decoder: need depth >= 1 and dim split by num_heads into an even head '
                             f'size, got depth={config.depth}, dim={config.dim}, num_heads={config.num_heads}')
        self.config = config
        # Row `vocab_size` is a training-only [MASK] embedding, kept so that checkpoints load strictly.
        self.embed = nn.Embedding(config.vocab_size + 1, config.dim)
        self.rope = RoPE1D(config.dim // config.num_heads, config.rope_base)
        self.blocks = nn.ModuleList([
            DecoderBlock(config.dim, config.num_heads, config.memory_dim, config.mlp_ratio, layer_idx=i)
            for i in range(config.depth)
        ])
        self.final_norm = nn.LayerNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        nn.init.trunc_normal_(self.embed.weight, std=0.02)
        nn.init.zeros_(self.lm_head.weight)

    def memory_kv(self, memory: Tensor) -> List[Tuple[Tensor, Tensor]]:
        """Memory (B, M, memory_dim) -> per block (k, v), each (B, H, M, head_dim).

        Computed once per image, they serve every prompt on that image (`generation.greedy_decode`).
        """
        return [block.memory_kv(memory) for block in self.blocks]

    def forward(self, memory: Tensor, input_ids: Tensor, memory_mask: Optional[Tensor] = None) -> Tensor:
        """Teacher-forced logits.

        - `memory`: (B, M, memory_dim) backbone tokens.
        - `input_ids`: (B, T) right-padded token ids; position j of every row is token position j.
          `logits[:, j]` predicts `input_ids[:, j + 1]`, and the logits at padding positions are meaningless.
        - `memory_mask`: optional (B, M) bool, True = valid token. Every row needs at least one valid token.

        Returns fp32 logits (B, T, vocab_size).
        """
        if memory_mask is not None and memory_mask.dtype != torch.bool:
            raise TypeError(f'memory_mask must be a bool tensor (True = valid), got {memory_mask.dtype}')
        x = self.embed(input_ids)
        cos, sin = self.rope(torch.arange(input_ids.shape[1], device=input_ids.device))
        cross_mask = None if memory_mask is None else memory_mask[:, None, None, :]
        for block in self.blocks:
            k, v = block.memory_kv(memory)
            x = block(x, cos, sin, k, v, cross_mask)
        h = self.final_norm(x)
        with torch.autocast(device_type=h.device.type, enabled=False):
            return F.linear(h.float(), self.lm_head.weight.float())

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Tensor], config: CaptionDecoderConfig,
                        prefix: str = 'caption_decoder.') -> 'CaptionDecoder':
        """Builds the decoder from the `prefix` keys of a checkpoint state dict (other keys are ignored); strict.

        Two layouts load:
        - plain weights: the EMA weights and the release files;
        - raw training weights, where every Linear except `lm_head` is spectral-reparametrized
          (`<linear>.parametrizations.weight.original` plus `_u`, `_v`, `_sn_version` and `scale` under
          `<linear>.parametrizations.weight.0.`). They are realized as in evaluation, with the stored u and v
          (no power iteration): `W = original * (softplus(scale[0, 0]) + 0.05) / (u . (original v) + 1e-6)`.
        """
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        decoder = cls(config)
        spectral = any('.parametrizations.weight.' in k for k in state)
        if spectral:
            children = [(name, module) for name, module in decoder.named_children() if name != 'lm_head']
            guidance = [{k[len(name) + 1:]: v for k, v in state.items() if k.startswith(f'{name}.')}
                        for name, _ in children]
            enable_spectral_reparam([module for _, module in children], init_norm_to_current=False,
                                    state_dict_guidance=guidance)
        decoder.load_state_dict(state)
        if spectral:
            training = decoder.training
            decoder.eval()  # eval mode: the stored u and v, no power-iteration update
            disable_spectral_reparam(decoder)
            decoder.train(training)
        return decoder
