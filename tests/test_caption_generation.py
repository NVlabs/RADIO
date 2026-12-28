# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
import types
import warnings

import pytest
import torch
from torch.nn.utils import parametrize

from radio.caption import generation
from radio.caption.decoder import CaptionDecoder, CaptionDecoderConfig
from radio.caption.generation import KVCache, _decode, _decode_static, greedy_decode

DIM, HEADS, MEM, VOCAB = 32, 4, 48, 64


def _decoder(depth: int = 2, seed: int = 0) -> CaptionDecoder:
    """A tiny decoder with a random head (the default init zeroes it, which ties every logit)."""
    torch.manual_seed(seed)
    dec = CaptionDecoder(CaptionDecoderConfig(dim=DIM, depth=depth, num_heads=HEADS, memory_dim=MEM,
                                              vocab_size=VOCAB)).eval()
    with torch.no_grad():
        dec.lm_head.weight.normal_(0.0, 0.5)
    return dec


def _setup(depth: int = 2):
    dec = _decoder(depth)
    memory = torch.randn(1, 9, MEM)
    with torch.no_grad():
        return dec, memory, dec.memory_kv(memory)


def _always(dec: CaptionDecoder, token: int) -> None:
    """Every position predicts `token`: the final LayerNorm outputs ones and the head reads them into `token`."""
    with torch.no_grad():
        dec.final_norm.weight.zero_()
        dec.final_norm.bias.fill_(1.0)
        dec.lm_head.weight.zero_()
        dec.lm_head.weight[token] = 1.0


def test_cached_logits_match_the_full_recompute():
    dec, memory, mkv = _setup()
    tokens = [1, 5, 6, 7, 3, 9, 4]
    cache = KVCache(len(dec.blocks), capacity=4)   # smaller than the sequence: the buffers must grow
    with torch.no_grad():
        full = dec(memory, torch.tensor([tokens]))[0]            # row j: the logits after tokens[:j + 1]
        got = [_decode(dec, tokens[:3], mkv, cache)]             # prefill
        got += [_decode(dec, [t], mkv, cache) for t in tokens[3:]]
    assert cache.length == len(tokens) and cache.k[0].shape[2] == 8   # 4 slots, then doubled at the 5th token
    torch.testing.assert_close(torch.stack(got), full[2:], atol=2e-2, rtol=2e-2)


def test_static_step_matches_the_dynamic_step():
    """The graph-capturable step (slot from a device scalar, mask over the whole buffer) equals the eager step."""
    dec, _, mkv = _setup()
    dynamic, static = KVCache(len(dec.blocks), capacity=16), KVCache(len(dec.blocks), capacity=16)
    with torch.no_grad():
        _decode(dec, [1, 5, 6], mkv, dynamic)
        _decode(dec, [1, 5, 6], mkv, static)
        static.make_static()
        assert int(static.pos) == 3
        for t in (7, 3, 9, 4):
            expected = _decode(dec, [t], mkv, dynamic)                  # (vocab,)
            got = _decode_static(dec, torch.tensor([t]), mkv, static)   # (1, vocab)
            static.pos.add_(1)                                          # the graph advances it
            torch.testing.assert_close(got[0], expected, atol=2e-2, rtol=2e-2)
    assert int(static.pos) == dynamic.length == 7


def test_greedy_decode_equals_argmax_of_the_full_recompute():
    dec, memory, mkv = _setup()
    prompt = [1, 5, 6]
    got = greedy_decode(dec, mkv, prompt, max_new_tokens=8, eos_id=-1)
    seq = list(prompt)
    with torch.no_grad():
        for _ in range(8):
            seq.append(int(dec(memory, torch.tensor([seq]))[0, -1].argmax()))
    assert got == seq[len(prompt):] and len(got) == 8


def test_greedy_decode_stops_at_eos_budget_and_limit():
    dec, _, mkv = _setup(depth=1)
    passes = []
    dec.blocks[0].register_forward_hook(lambda *args: passes.append(1))

    def run(prompt, **kwargs):
        passes.clear()
        return greedy_decode(dec, mkv, prompt, **kwargs), len(passes)

    _always(dec, 2)   # EOS first: the prefill is the only pass
    assert run([1, 5], max_new_tokens=6, limit=32) == ([2], 1)
    _always(dec, 7)   # the budget: prefill + 5 steps, the last token is never fed back
    assert run([1, 5], max_new_tokens=6, limit=32) == ([7] * 6, 6)
    assert run([1, 5], max_new_tokens=3) == ([7] * 3, 3)                 # limit defaults to prompt + budget
    assert run([1, 5], max_new_tokens=6, limit=5) == ([7] * 3, 3)        # the limit counts the prompt
    assert run([1, 5], max_new_tokens=6, eos_id=7) == ([7], 1)
    assert run([1, 5, 7], max_new_tokens=6, limit=3) == ([], 0)          # nothing to generate: no pass
    assert run([1, 5], max_new_tokens=0) == ([], 0)
    with pytest.raises(ValueError, match='empty'):
        greedy_decode(dec, mkv, [], max_new_tokens=4)
    with pytest.raises(ValueError, match='one image'):
        greedy_decode(dec, dec.memory_kv(torch.randn(2, 9, MEM)), [1, 5], max_new_tokens=4)
    with pytest.raises(ValueError, match='per decoder block'):   # memory K/V of a 2-block decoder, for 1 block
        greedy_decode(dec, _decoder(depth=2).memory_kv(torch.randn(1, 9, MEM)), [1, 5], max_new_tokens=4)


def test_parametrized_weights_are_evaluated_once_per_decode():
    dec, _, mkv = _setup(depth=1)
    evaluations = []

    class Count(torch.nn.Module):
        def forward(self, w):
            evaluations.append(1)
            return w

    parametrize.register_parametrization(dec.blocks[0].mlp[0], 'weight', Count())
    evaluations.clear()   # registering evaluates it once
    _always(dec, 7)
    assert greedy_decode(dec, mkv, [1, 5], max_new_tokens=6) == [7] * 6   # prefill + 5 passes
    assert len(evaluations) == 1


def test_memory_kv_reuse_across_prompts_equals_per_prompt_computation():
    dec, memory, shared = _setup()
    before = [(k.clone(), v.clone()) for k, v in shared]
    prompts = ([1, 5, 6], [1, 9, 4, 4, 8])
    reused = [greedy_decode(dec, shared, p, max_new_tokens=8, eos_id=-1) for p in prompts]
    with torch.no_grad():
        fresh = [greedy_decode(dec, dec.memory_kv(memory), p, max_new_tokens=8, eos_id=-1) for p in prompts]
        first = [_decode(dec, prompts[1], kv, KVCache(len(dec.blocks), 8)) for kv in (shared, dec.memory_kv(memory))]
    assert reused == fresh
    assert torch.equal(first[0], first[1])
    assert all(torch.equal(k, k0) and torch.equal(v, v0) for (k, v), (k0, v0) in zip(shared, before))


def test_failed_graph_capture_warns_and_leaves_a_dynamic_cache(monkeypatch):
    """The capture fallback, on CPU: `_GraphedStep` raises, so the cache must return to dynamic mode intact."""
    class FailingCapture:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('capture failed')

    monkeypatch.setattr(generation, '_GraphedStep', FailingCapture)
    dec, _, mkv = _setup()
    reference, cache = KVCache(len(dec.blocks), 16), KVCache(len(dec.blocks), 16)
    with torch.no_grad():
        _decode(dec, [1, 5, 6], mkv, reference)
        _decode(dec, [1, 5, 6], mkv, cache)
        with pytest.warns(UserWarning, match='CUDA graph capture failed'):
            assert generation._graphed_step_or_none(dec, mkv, cache, 7) is None
        assert cache.pos is None and cache.length == 3
        torch.testing.assert_close(_decode(dec, [7], mkv, cache), _decode(dec, [7], mkv, reference), rtol=0, atol=0)


def test_failed_graph_capture_after_a_partial_warm_up_leaves_an_exact_dynamic_cache(monkeypatch):
    """A capture that fails after a warm-up step wrote slot `pos` and advanced it: the next dynamic pass rewrites
    that slot, so it equals a pass on a cache that never went static."""
    class FailingAfterWarmUp:
        def __init__(self, decoder, memory_kv, cache, first_token):
            _decode_static(decoder, torch.tensor([first_token]), memory_kv, cache)
            cache.pos.add_(1)
            raise RuntimeError('capture failed')

    monkeypatch.setattr(generation, '_GraphedStep', FailingAfterWarmUp)
    dec, _, mkv = _setup()
    reference, cache = KVCache(len(dec.blocks), 16), KVCache(len(dec.blocks), 16)
    with torch.no_grad():
        _decode(dec, [1, 5, 6], mkv, reference)
        _decode(dec, [1, 5, 6], mkv, cache)
        with pytest.warns(UserWarning, match='CUDA graph capture failed'):
            assert generation._graphed_step_or_none(dec, mkv, cache, 7) is None
        assert cache.pos is None and cache.length == 3
        torch.testing.assert_close(_decode(dec, [7], mkv, cache), _decode(dec, [7], mkv, reference), rtol=0, atol=0)


def test_graph_capture_needs_the_current_cuda_device(monkeypatch):
    """The graph step's streams and capture belong to the current CUDA device; memory K/V elsewhere decode eagerly."""
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    cuda0, cuda1 = (types.SimpleNamespace(is_cuda=True, device=torch.device('cuda', i)) for i in (0, 1))
    assert not generation._graph_capturable(cuda1)
    assert generation._graph_capturable(cuda0)
    assert not generation._graph_capturable(torch.zeros(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs need a GPU')
def test_cuda_graph_decode_matches_eager_decode():
    dec = _decoder().cuda()
    memory = torch.randn(1, 9, MEM, device='cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        mkv = dec.memory_kv(memory)
        with warnings.catch_warnings():
            warnings.simplefilter('error')   # a failed capture warns
            graphed = greedy_decode(dec, mkv, [1, 5, 6], max_new_tokens=12, eos_id=-1, use_cuda_graph=True)
        eager = greedy_decode(dec, mkv, [1, 5, 6], max_new_tokens=12, eos_id=-1, use_cuda_graph=False)
    assert graphed == eager and len(graphed) == 12


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_cuda_graph_decode_on_a_non_current_device_matches_eager_decode():
    """A decoder on cuda:1 while cuda:0 is current decodes eagerly: the same tokens, and no capture warning."""
    with torch.cuda.device(0):
        dec = _decoder().to('cuda:1')
        memory = torch.randn(1, 9, MEM, device='cuda:1')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            mkv = dec.memory_kv(memory)
            with warnings.catch_warnings():
                warnings.simplefilter('error')   # a failed capture warns
                graphed = greedy_decode(dec, mkv, [1, 5, 6], max_new_tokens=12, eos_id=-1, use_cuda_graph=True)
            eager = greedy_decode(dec, mkv, [1, 5, 6], max_new_tokens=12, eos_id=-1, use_cuda_graph=False)
    assert graphed == eager and len(graphed) == 12


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_cuda_graph_decode_on_a_second_device():
    """A graphed decode with cuda:0 current, then a decoder on cuda:1 with cuda:1 current. torch.cuda.graph's default
    capture stream is created on the device current at its first use, so the second capture must use its own stream
    on cuda:1: it equals the eager decode, with no capture warning."""
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        with torch.cuda.device(0):
            dec = _decoder().to('cuda:0')
            memory = torch.randn(1, 9, MEM, device='cuda:0')
            greedy_decode(dec, dec.memory_kv(memory), [1, 5, 6], max_new_tokens=12, eos_id=-1, use_cuda_graph=True)
        with torch.cuda.device(1):
            dec = _decoder().to('cuda:1')
            memory = torch.randn(1, 9, MEM, device='cuda:1')
            mkv = dec.memory_kv(memory)
            with warnings.catch_warnings():
                warnings.simplefilter('error')   # a failed or empty capture warns
                graphed = greedy_decode(dec, mkv, [1, 5, 6], max_new_tokens=12, eos_id=-1, use_cuda_graph=True)
            eager = greedy_decode(dec, mkv, [1, 5, 6], max_new_tokens=12, eos_id=-1, use_cuda_graph=False)
    assert graphed == eager and len(graphed) == 12
