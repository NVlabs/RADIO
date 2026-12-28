# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Greedy decoding for the caption decoder: a self-attention KV cache, and a CUDA-graph step on CUDA.

One prompt on one image per call. A prefill pass over the prompt fills the cache; every later pass feeds one
token. The memory K/V come from `CaptionDecoder.memory_kv`, computed once per image by the caller. Decoding runs
under the caller's autocast state, and the vocabulary head is `lm_head(h).float()`.
"""
import warnings
from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.nn.utils import parametrize

from .decoder import CaptionDecoder


class KVCache:
    """Self-attention keys and values of one sequence for every decoder block, stored after RoPE.

    Each block's buffers are (1, H, capacity, head_dim), in the dtype of the keys (bfloat16 under autocast).
    - Dynamic mode: `length` tokens are cached. `update` writes the new tokens after them, and the buffers grow to
      `max(needed, capacity, 2 * current)` when full. The caller advances `length` after each pass.
    - Static mode (`make_static`): single-token steps write slot `pos`, a (1,) int64 device tensor, and attend
      over the whole buffer with the slots after `pos` masked. A step reads no Python state, so it can be
      captured in a CUDA graph; the caller advances `pos`.
    """

    def __init__(self, num_blocks: int, capacity: int):
        self.k: List[Optional[Tensor]] = [None] * num_blocks
        self.v: List[Optional[Tensor]] = [None] * num_blocks
        self.length = 0
        self.capacity = int(capacity)
        self.pos: Optional[Tensor] = None
        self.slots: Optional[Tensor] = None

    def update(self, k: Tensor, v: Tensor, layer_idx: int) -> Tuple[Tensor, Tensor, Optional[Tensor], bool]:
        """Stores block `layer_idx`'s new k, v (1, H, T, head_dim). Returns the keys, values, bool attention mask
        and causal flag to attend with."""
        if self.pos is not None:
            assert k.shape[0] == 1 and k.shape[2] == 1, 'static KV-cache steps are single-token'
            self.k[layer_idx].index_copy_(2, self.pos, k)
            self.v[layer_idx].index_copy_(2, self.pos, v)
            mask = (self.slots <= self.pos)[None, None, None, :]
            return self.k[layer_idx], self.v[layer_idx], mask, False
        assert k.shape[0] == 1, 'KV-cache decoding is single-sequence'
        n_prev = self.length
        n_new = n_prev + k.shape[2]
        assert n_prev == 0 or k.shape[2] == 1, 'one new token per pass after the prefill'
        current = self.k[layer_idx]
        if current is None or current.shape[2] < n_new:
            cap = max(n_new, self.capacity, 2 * current.shape[2] if current is not None else 0)
            for store, new in ((self.k, k), (self.v, v)):
                buf = new.new_zeros(1, new.shape[1], cap, new.shape[3])
                if n_prev > 0:
                    buf[:, :, :n_prev] = store[layer_idx][:, :, :n_prev]
                store[layer_idx] = buf
        self.k[layer_idx][:, :, n_prev:n_new] = k
        self.v[layer_idx][:, :, n_prev:n_new] = v
        # The prefill is causal; a later single token attends to every cached key.
        return self.k[layer_idx][:, :, :n_new], self.v[layer_idx][:, :, :n_new], None, n_prev == 0

    def make_static(self) -> None:
        """Switches a prefilled cache to static mode: `pos` = the slot of the next token. Buffers keep their size."""
        device = self.k[0].device
        self.pos = torch.tensor([self.length], dtype=torch.int64, device=device)
        self.slots = torch.arange(self.k[0].shape[2], device=device)

    def make_dynamic(self) -> None:
        """Back to dynamic mode. Valid while `length` still counts the cached tokens (no static step has run)."""
        self.pos = None
        self.slots = None


def _forward(decoder: CaptionDecoder, ids: Tensor, positions: Tensor, memory_kv: List[Tuple[Tensor, Tensor]],
             cache: KVCache) -> Tensor:
    """ids (1, T) at `positions` through the stack against the cache -> the last token's (1, vocab) fp32 logits."""
    x = decoder.embed(ids)
    cos, sin = decoder.rope(positions)
    for block, (k, v) in zip(decoder.blocks, memory_kv):
        x = block(x, cos, sin, k, v, cache=cache)
    return decoder.lm_head(decoder.final_norm(x[:, -1])).float()


def _decode(decoder: CaptionDecoder, tokens: Sequence[int], memory_kv: List[Tuple[Tensor, Tensor]],
            cache: KVCache) -> Tensor:
    """Feeds `tokens` (the whole prompt first, one token per pass afterwards) at the positions that follow the
    cached ones, and caches their keys and values. Returns the last token's (vocab,) fp32 logits."""
    device = memory_kv[0][0].device
    ids = torch.tensor([list(tokens)], dtype=torch.int64, device=device)
    start = cache.length
    positions = torch.arange(start, start + ids.shape[1], device=device)[None]
    logits = _forward(decoder, ids, positions, memory_kv, cache)
    cache.length = start + ids.shape[1]
    return logits[0]


def _decode_static(decoder: CaptionDecoder, token: Tensor, memory_kv: List[Tuple[Tensor, Tensor]],
                   cache: KVCache) -> Tensor:
    """One pass of the (1,) int64 device tensor `token` at slot and position `cache.pos` on a static cache.
    Returns (1, vocab) fp32 logits; the caller advances `cache.pos`."""
    return _forward(decoder, token[None], cache.pos.view(1, 1), memory_kv, cache)


class _GraphedStep:
    """CUDA-graph replay of `_decode_static`. The argmax, the token feedback and `pos += 1` run inside the graph,
    so a step costs one replay and one host sync. Captured once per decode, after the prefill."""

    def __init__(self, decoder: CaptionDecoder, memory_kv: List[Tuple[Tensor, Tensor]], cache: KVCache,
                 first_token: int):
        device = cache.pos.device
        self.tok = torch.tensor([int(first_token)], dtype=torch.int64, device=device)
        self.next_tok = torch.zeros(1, dtype=torch.int64, device=device)
        self.pos = cache.pos
        # The step keeps the caller's autocast state. cache_enabled=False keeps autocast's cache of cast weights,
        # which is freed when the caller's autocast exits, out of the captured graph.
        enabled, dtype = torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda')

        def body():
            with torch.autocast('cuda', dtype=dtype, enabled=enabled, cache_enabled=False):
                logits = _decode_static(decoder, self.tok, memory_kv, cache)
            self.next_tok.copy_(logits.argmax(-1))
            self.pos.add_(1)
            self.tok.copy_(self.next_tok)

        pos0, tok0 = self.pos.clone(), self.tok.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(side):
                for _ in range(2):  # warm-up before capture (library handles, allocator)
                    body()
                    self.pos.copy_(pos0)
                    self.tok.copy_(tok0)
        finally:  # also after a failed warm-up: the eager fallback's cache writes follow the side stream's
            torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        # Capture on `side`, which is on the current device (the decoder's). torch.cuda.graph's default capture stream
        # is created once per process, on the device that was current at its first use.
        with torch.cuda.graph(self.graph, stream=side):
            body()
        self.pos.copy_(pos0)  # capture records the kernels without running them; keep the state exact
        self.tok.copy_(tok0)

    def step(self) -> int:
        self.graph.replay()
        return int(self.next_tok.item())


def _graphed_step_or_none(decoder: CaptionDecoder, memory_kv: List[Tuple[Tensor, Tensor]], cache: KVCache,
                          first_token: int) -> Optional[_GraphedStep]:
    """Captures the graph on a prefilled cache. On failure, warns and returns the cache to dynamic mode."""
    try:
        cache.make_static()
        return _GraphedStep(decoder, memory_kv, cache, first_token)
    except Exception as e:  # noqa: BLE001 -- eager decoding gives the same tokens up to near-ties
        # (its logits are not bitwise the static step's: attention over the cached length, not the masked buffer)
        warnings.warn(f'caption decoding: CUDA graph capture failed, decoding eagerly ({e!r})')
        cache.make_dynamic()
        return None


def _graph_capturable(t: Tensor) -> bool:
    """True when `t` is on the current CUDA device. `_GraphedStep` creates its warm-up and capture stream on the
    current device, so memory K/V on another device decode eagerly. A CPU tensor never queries the CUDA runtime."""
    return t.is_cuda and t.device.index == torch.cuda.current_device()


@torch.no_grad()
def greedy_decode(decoder: CaptionDecoder, memory_kv: List[Tuple[Tensor, Tensor]], prompt_ids: Sequence[int],
                  max_new_tokens: int, limit: Optional[int] = None, eos_id: int = 2,
                  use_cuda_graph: bool = True) -> List[int]:
    """Greedy (temperature 0) continuation of one prompt on one image.

    - `memory_kv`: `decoder.memory_kv(memory)` for the image's (1, M, memory_dim) memory.
    - `prompt_ids`: starts with BOS.
    - Stops after EOS (included in the output), after `max_new_tokens` tokens, or when
      `len(prompt_ids) + len(generated) >= limit`. `limit` defaults to `len(prompt_ids) + max_new_tokens`.
    - `use_cuda_graph`: replay the single-token step as a CUDA graph when the memory K/V are on the current CUDA
      device (`torch.cuda.current_device()`); decoding is eager otherwise. If the capture fails, a warning is raised
      and decoding continues eagerly.

    Returns the generated ids, without the prompt.
    """
    prompt = [int(t) for t in prompt_ids]
    if not prompt:
        raise ValueError('prompt_ids is empty; prompts start with BOS')
    if len(memory_kv) != len(decoder.blocks):
        raise ValueError(f'memory_kv must hold one (k, v) pair per decoder block: got {len(memory_kv)} pairs for '
                         f'{len(decoder.blocks)} blocks')
    if memory_kv[0][0].shape[0] != 1:
        raise ValueError('greedy_decode decodes one image: memory_kv must come from a (1, M, memory_dim) memory')
    budget = int(max_new_tokens)
    limit = int(limit) if limit is not None else len(prompt) + budget
    out: List[int] = []
    if budget < 1 or len(prompt) >= limit:
        return out
    cache = KVCache(len(decoder.blocks), capacity=limit)
    # Parametrized weights (if any) are evaluated once for the whole decode.
    with parametrize.cached():
        t = int(_decode(decoder, prompt, memory_kv, cache).argmax())
        out.append(t)
        if t == eos_id or len(prompt) + len(out) >= limit or budget == 1:
            return out
        stepper = None
        if use_cuda_graph and _graph_capturable(memory_kv[0][0]):
            stepper = _graphed_step_or_none(decoder, memory_kv, cache, t)
        for _ in range(1, budget):
            if stepper is not None:
                t = stepper.step()
            else:
                t = int(_decode(decoder, [t], memory_kv, cache).argmax())
            out.append(t)
            if t == eos_id or len(prompt) + len(out) >= limit:
                break
        del stepper  # release the graph before the parametrization cache it may read is cleared
    return out
