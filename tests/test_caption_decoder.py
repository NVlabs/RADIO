# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
import copy
import types
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize

from radio import vision_transformer_navit as navit
from radio.caption import decoder as decoder_module
from radio.caption.decoder import (
    DEFAULT_MAX_LEN, CaptionDecoder, CaptionDecoderConfig, RoPE1D, apply_rope,
)
from radio.caption.generation import greedy_decode
from radio.enable_spectral_reparam import enable_spectral_reparam

DIM, HEADS, DEPTH, MEM, VOCAB = 32, 4, 2, 48, 64


def _config(**overrides) -> CaptionDecoderConfig:
    return CaptionDecoderConfig(**{**dict(dim=DIM, depth=DEPTH, num_heads=HEADS, memory_dim=MEM, vocab_size=VOCAB),
                                   **overrides})


def _decoder(seed: int = 0, **overrides) -> CaptionDecoder:
    """A tiny decoder with random LayerNorms and a random head (the default init zeroes the head)."""
    torch.manual_seed(seed)
    dec = CaptionDecoder(_config(**overrides))
    with torch.no_grad():
        for mod in dec.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.weight.normal_(1.0, 0.1)
                mod.bias.normal_(0.0, 0.1)
        dec.lm_head.weight.normal_(0.0, 0.5)
    return dec


def _layout(depth, dim, memory_dim, vocab, hidden):
    """The training checkpoints' `caption_decoder.*` keys (prefix removed) and shapes, in state-dict order."""
    keys = [('embed.weight', (vocab + 1, dim))]
    for i in range(depth):
        p = f'blocks.{i}.'
        keys += [
            (p + 'self_attn_norm.weight', (dim,)), (p + 'self_attn_norm.bias', (dim,)),
            (p + 'self_attn.qkv.weight', (3 * dim, dim)), (p + 'self_attn.qkv.bias', (3 * dim,)),
            (p + 'self_attn.proj.weight', (dim, dim)), (p + 'self_attn.proj.bias', (dim,)),
            (p + 'cross_attn_norm.weight', (dim,)), (p + 'cross_attn_norm.bias', (dim,)),
            (p + 'cross_attn_mem_norm.weight', (memory_dim,)), (p + 'cross_attn_mem_norm.bias', (memory_dim,)),
            (p + 'cross_attn.q_proj.weight', (dim, dim)), (p + 'cross_attn.q_proj.bias', (dim,)),
            (p + 'cross_attn.k_proj.weight', (dim, memory_dim)), (p + 'cross_attn.k_proj.bias', (dim,)),
            (p + 'cross_attn.v_proj.weight', (dim, memory_dim)), (p + 'cross_attn.v_proj.bias', (dim,)),
            (p + 'cross_attn.out_proj.weight', (dim, dim)), (p + 'cross_attn.out_proj.bias', (dim,)),
            (p + 'mlp_norm.weight', (dim,)), (p + 'mlp_norm.bias', (dim,)),
            (p + 'mlp.0.weight', (hidden, dim)), (p + 'mlp.0.bias', (hidden,)),
            (p + 'mlp.2.weight', (dim, hidden)), (p + 'mlp.2.bias', (dim,)),
        ]
    return keys + [('final_norm.weight', (dim,)), ('final_norm.bias', (dim,)), ('lm_head.weight', (vocab, dim))]


def _shapes(module):
    return [(k, tuple(v.shape)) for k, v in module.state_dict().items()]


def test_state_dict_matches_the_training_layout():
    assert _shapes(_decoder()) == _layout(DEPTH, DIM, MEM, VOCAB, 4 * DIM)
    with torch.device('meta'):  # the release size, without allocating it
        full = CaptionDecoder(CaptionDecoderConfig())
    assert _shapes(full) == _layout(12, 768, 1280, 32000, 3072)
    assert len(full.state_dict()) == 292 and sum(p.numel() for p in full.parameters()) == 172_043_520


@pytest.mark.parametrize('overrides', [dict(depth=0), dict(num_heads=3), dict(dim=30, num_heads=6)],
                         ids=['depth_0', 'dim_not_divisible_by_heads', 'odd_head_size'])
def test_constructor_rejects_unusable_shapes(overrides):
    with pytest.raises(ValueError, match='caption decoder'):
        CaptionDecoder(_config(**overrides))


def test_rope_rotates_channel_i_with_channel_i_plus_half():
    rope = RoPE1D(8)
    torch.testing.assert_close(rope.inv_freq, torch.tensor([10000.0 ** (-i / 4) for i in range(4)]))
    x = torch.randn(2, 3, 5, 8)
    cos, sin = rope(torch.arange(5))
    angle = torch.arange(5.0)[:, None] * rope.inv_freq
    y = apply_rope(x, cos, sin)
    x1, x2 = x[..., :4], x[..., 4:]
    torch.testing.assert_close(y[..., :4], x1 * angle.cos() - x2 * angle.sin())
    torch.testing.assert_close(y[..., 4:], x2 * angle.cos() + x1 * angle.sin())
    assert apply_rope(x.bfloat16(), cos, sin).dtype == torch.bfloat16
    # in bf16, cos and sin are rounded to bf16 first and the rotation runs in bf16
    xb, cb, sb = x.bfloat16(), cos.bfloat16(), sin.bfloat16()
    yb = apply_rope(xb, cos, sin)
    torch.testing.assert_close(yb[..., :4], xb[..., :4] * cb - xb[..., 4:] * sb, rtol=0, atol=0)
    torch.testing.assert_close(yb[..., 4:], xb[..., 4:] * cb + xb[..., :4] * sb, rtol=0, atol=0)


def test_rope_frequencies_stay_fp32_under_module_casts():
    """A module cast leaves the frequencies, and so every angle, bitwise those of the float32 module."""
    positions = torch.arange(16384)
    ref = RoPE1D(64)
    ref_cos, ref_sin = ref(positions)
    for name, cast in (('.to(torch.bfloat16)', lambda m: m.to(torch.bfloat16)), ('.half()', lambda m: m.half())):
        rope = cast(RoPE1D(64))
        assert rope.inv_freq.dtype == torch.float32, name
        torch.testing.assert_close(rope.inv_freq, ref.inv_freq, rtol=0, atol=0)
        cos, sin = rope(positions)
        torch.testing.assert_close(cos, ref_cos, rtol=0, atol=0)
        torch.testing.assert_close(sin, ref_sin, rtol=0, atol=0)
    bf16_dec = _decoder().to(torch.bfloat16)
    assert bf16_dec.embed.weight.dtype == torch.bfloat16
    assert bf16_dec.rope.inv_freq.dtype == torch.float32
    torch.testing.assert_close(bf16_dec.rope.inv_freq, _decoder().rope.inv_freq, rtol=0, atol=0)


def _fused_stub(*args, **kwargs):
    raise AssertionError('fused rotary kernel called with CPU tensors')


def test_rope_never_calls_the_fused_kernel_on_cpu(monkeypatch):
    """With flash_attn's fused rotary kernel flagged available, CPU tensors still take the manual path, bitwise:
    `apply_rope` on the cos/sin shapes the decoder produces, the teacher-forced forward and greedy decoding."""
    torch.manual_seed(0)
    rope, dec = RoPE1D(8), _decoder()
    tables = [rope(torch.arange(5)), rope(torch.arange(2, 7)[None])]   # forward's (T, 4), generation's (1, T, 4)
    xs = [torch.randn(2, 3, 5, 8), torch.randn(1, 3, 5, 8)]
    memory, ids = torch.randn(1, 9, MEM), torch.tensor([[1, 5, 6, 7]])

    def run():
        with torch.no_grad():
            rotated = [apply_rope(x.to(dtype), cos, sin) for dtype in (torch.float32, torch.bfloat16)
                       for x, (cos, sin) in zip(xs, tables)]
            return rotated, dec(memory, ids), greedy_decode(dec, dec.memory_kv(memory), [1, 5, 6], 6, eos_id=-1)

    monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', False)
    manual_rotated, manual_logits, manual_tokens = run()
    monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', True)
    monkeypatch.setattr(navit, '_apply_rotary_emb_fused', _fused_stub)
    rotated, logits, tokens = run()
    for got, expected in zip(rotated, manual_rotated):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits, manual_logits, rtol=0, atol=0)
    assert tokens == manual_tokens


def _cpu_rotary_kernel(calls):
    """A CPU stand-in for flash_attn's `apply_rotary_emb` that does what its kernel does: x is (B, T, H, D) and cos,
    sin are (T, D / 2); the half-split rotation runs in fp32 and is cast once to x's dtype. Records each call."""
    def apply_rotary_emb(x, cos, sin, interleaved=False):
        calls.append(dict(x=tuple(x.shape), cos=tuple(cos.shape), sin=tuple(sin.shape),
                          dtypes={x.dtype, cos.dtype, sin.dtype}, interleaved=interleaved))
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        c, s = cos.float()[:, None], sin.float()[:, None]   # (T, 1, D / 2): the same angle for every head
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)
    return apply_rotary_emb


def _rotation(x, cos, sin):
    """The half-split rotation of x (B, H, T, D) in fp32, token t by row t of cos, sin (1, ..., 1, T, D / 2)."""
    c, s = cos.float().reshape(cos.shape[-2:]), sin.float().reshape(sin.shape[-2:])
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


def _bf16_step(t):
    """The spacing of bfloat16 numbers at |t| (8 significant bits)."""
    return torch.exp2(torch.floor(torch.log2(t.abs())) - 7)


def _force_cuda_condition(monkeypatch):
    """The fused-RoPE predicate becomes the real one called on a stand-in for x that reports `is_cuda=True` and passes
    x's `dim()` and `shape` through: only the CUDA condition is forced."""
    applies = decoder_module._fused_rotary_applies
    monkeypatch.setattr(decoder_module, '_fused_rotary_applies',
                        lambda x, cos: applies(types.SimpleNamespace(is_cuda=True, dim=x.dim, shape=x.shape), cos))


def test_fused_rope_layout(monkeypatch):
    """The fused branch, forced on CPU with a stand-in kernel. x reaches the kernel as (B, T, H, D) with one (T, D / 2)
    table in x's dtype, and the result is the half-split rotation with row t on token t: exact in fp32, within one
    bf16 step in bf16. Shapes the kernel does not take run the manual path."""
    calls = []
    monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', True)
    monkeypatch.setattr(navit, '_apply_rotary_emb_fused', _cpu_rotary_kernel(calls))
    _force_cuda_condition(monkeypatch)
    torch.manual_seed(0)
    rope = RoPE1D(8)
    cases = [  # (x, positions): forward's (T,), the prefill's (1, T), a cached step's (1, 1), and a (1, 1, T) table
        (torch.randn(2, 3, 5, 8), torch.arange(5)),
        (torch.randn(1, 3, 5, 8), torch.arange(4, 9)[None]),
        (torch.randn(1, 3, 1, 8), torch.tensor([[11]])),
        (torch.randn(2, 3, 5, 8), torch.arange(2, 7)[None, None]),
    ]
    for x, positions in cases:
        cos, sin = rope(positions)
        B, H, T, D = x.shape
        for dtype in (torch.float32, torch.bfloat16):
            calls.clear()
            out = apply_rope(x.to(dtype), cos, sin)
            assert calls == [dict(x=(B, T, H, D), cos=(T, D // 2), sin=(T, D // 2), dtypes={dtype}, interleaved=False)]
            assert out.shape == x.shape and out.dtype == dtype
            reference = _rotation(x.to(dtype), cos.to(dtype), sin.to(dtype))   # the inputs as the kernel gets them
            if dtype == torch.float32:
                torch.testing.assert_close(out, reference, rtol=0, atol=0)
            else:
                assert bool(((out.float() - reference).abs() <= _bf16_step(reference)).all())
    # shapes the kernel does not take run the manual path, with no kernel call
    x = torch.randn(2, 3, 5, 8)
    manual_cases = [
        (x, rope(torch.stack([torch.arange(5), torch.arange(3, 8)]))),   # positions per row: cos (B, T, D / 2)
        (x[0], rope(torch.arange(5))),                                   # a 3-D x, (H, T, D)
        (x, rope(torch.tensor([4]))),                                    # one row of cos, broadcast over T = 5
        (torch.randn(1, 3, 5, 258), RoPE1D(258)(torch.arange(5))),       # head_dim 258, above the kernel's 256
    ]
    for x_, (cos, sin) in manual_cases:
        monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', True)
        calls.clear()
        out = apply_rope(x_, cos, sin)
        assert calls == []
        monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', False)
        torch.testing.assert_close(out, apply_rope(x_, cos, sin), rtol=0, atol=0)
    # tables the manual path rejects, as the flag-off path does: a cos longer than T (the kernel would read its first T
    # rows) and a narrow cos, (5, 2) for head_dim 8 (the kernel would rotate only the first 4 channels)
    for cos, sin in (rope(torch.arange(7)), RoPE1D(4)(torch.arange(5))):
        for flag in (True, False):
            monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', flag)
            calls.clear()
            with pytest.raises(RuntimeError, match='must match the size'):
                apply_rope(x, cos, sin)
            assert calls == []


def test_fused_rope_needs_the_flag(monkeypatch):
    """With the CUDA condition forced and a shared (T, D / 2) table, the fused branch still needs flash-attn's flag."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)
    cos, sin = RoPE1D(8)(torch.arange(5))
    manual = apply_rope(x, cos, sin)   # CPU tensors: the manual path
    calls = []
    monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', False)
    monkeypatch.setattr(navit, '_apply_rotary_emb_fused', _cpu_rotary_kernel(calls))
    _force_cuda_condition(monkeypatch)
    out = apply_rope(x, cos, sin)
    assert calls == []
    torch.testing.assert_close(out, manual, rtol=0, atol=0)


@pytest.mark.skipif(not (torch.cuda.is_available() and navit._FUSED_ROTARY_AVAILABLE),
                    reason="needs CUDA and flash_attn's fused rotary kernel")
def test_fused_rope_on_cuda(monkeypatch):
    """flash_attn's kernel on CUDA. Under bf16 autocast the forward and greedy decoding (with its CUDA-graph step) call
    it, and the forward's logits agree with the manual path's within bf16 tolerance. In fp32, `apply_rope`'s fused
    result is within 1e-6 of the manual one."""
    kernel, seq_lens = navit._apply_rotary_emb_fused, []

    def spy(x, *args, **kwargs):
        seq_lens.append(x.shape[1])   # x is (B, T, H, D)
        return kernel(x, *args, **kwargs)

    monkeypatch.setattr(navit, '_apply_rotary_emb_fused', spy)
    dec = _decoder().cuda()
    memory, ids = torch.randn(2, 9, MEM, device='cuda'), torch.randint(0, VOCAB, (2, 6), device='cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        fused = dec(memory, ids)
        assert len(seq_lens) == 2 * DEPTH   # q and k in every block
        with warnings.catch_warnings():
            warnings.simplefilter('error')   # a failed graph capture warns
            tokens = greedy_decode(dec, dec.memory_kv(memory[:1]), [1, 5, 6], max_new_tokens=8, eos_id=-1)
        # The prefill has T = 3. T = 1 comes only from the graphed step's warm-up and capture: an eager step would
        # follow a capture warning, which raises here.
        assert len(tokens) == 8 and 1 in seq_lens[2 * DEPTH:]
        monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', False)
        n = len(seq_lens)
        manual = dec(memory, ids)
        assert len(seq_lens) == n
    torch.testing.assert_close(fused, manual, atol=2e-2, rtol=2e-2)

    x = torch.randn(2, HEADS, 7, DIM // HEADS, device='cuda')
    cos, sin = dec.rope(torch.arange(3, 10, device='cuda')[None])
    manual32 = apply_rope(x, cos, sin)
    monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', True)
    fused32 = apply_rope(x, cos, sin)
    assert len(seq_lens) == n + 1 and fused32.dtype == torch.float32
    torch.testing.assert_close(fused32, manual32, rtol=0, atol=1e-6)


def test_memory_kv_is_per_block():
    kv = _decoder().memory_kv(torch.randn(2, 9, MEM))
    assert len(kv) == DEPTH
    assert all(k.shape == v.shape == (2, HEADS, 9, DIM // HEADS) for k, v in kv)


def test_forward_is_causal():
    dec = _decoder()
    memory = torch.randn(1, 9, MEM)
    ids = torch.tensor([[1, 5, 6, 7, 8]])
    changed = ids.clone()
    changed[0, 3:] = torch.tensor([30, 31])
    with torch.no_grad():
        a, b = dec(memory, ids), dec(memory, changed)
    torch.testing.assert_close(a[0, :3], b[0, :3], rtol=0, atol=0)
    assert not torch.allclose(a[0, 3:], b[0, 3:], atol=1e-2)


def test_padded_batch_matches_each_row_alone():
    """Right-padded ids and padded memory: each row's logits equal that row run alone, unpadded."""
    dec = _decoder()
    rows = [[1, 5, 6, 2], [1, 5, 7, 8, 9, 10, 11]]
    memories = [torch.randn(1, 6, MEM), torch.randn(1, 9, MEM)]
    ids = torch.randint(0, VOCAB, (2, 7))       # padding positions hold arbitrary tokens
    memory = 10 * torch.randn(2, 9, MEM)        # padding tokens hold arbitrary features
    mask = torch.zeros(2, 9, dtype=torch.bool)
    for r, (row, mem) in enumerate(zip(rows, memories)):
        ids[r, :len(row)] = torch.tensor(row)
        memory[r, :mem.shape[1]] = mem[0]
        mask[r, :mem.shape[1]] = True
    with torch.no_grad():
        batched = dec(memory, ids, memory_mask=mask)
        unmasked = dec(memory, ids)
        alone = [dec(mem, torch.tensor([row]))[0] for row, mem in zip(rows, memories)]
    for r, row in enumerate(rows):
        torch.testing.assert_close(batched[r, :len(row)], alone[r], atol=2e-2, rtol=2e-2)
    # without the mask, row 0 attends to its padding tokens, and the comparison above detects it
    assert not torch.allclose(unmasked[0, :4], alone[0], atol=2e-2, rtol=2e-2)
    with pytest.raises(TypeError, match='bool'):
        dec(memory, ids, memory_mask=mask.float())


def test_head_is_fp32_with_autocast_off():
    dec = _decoder()
    memory, ids = torch.randn(2, 9, MEM), torch.randint(0, VOCAB, (2, 6))
    hidden = {}
    dec.final_norm.register_forward_hook(lambda mod, args, out: hidden.update(h=out))
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        logits = dec(memory, ids)
        autocast_head = dec.lm_head(hidden['h']).float()
    assert logits.dtype == torch.float32
    torch.testing.assert_close(logits, F.linear(hidden['h'].float(), dec.lm_head.weight), rtol=0, atol=0)
    assert not torch.allclose(logits, autocast_head, rtol=0, atol=1e-4)


def test_autograd_reaches_every_parameter_and_the_memory():
    dec = _decoder()
    memory = torch.randn(2, 9, MEM, requires_grad=True)
    ids = torch.randint(0, VOCAB, (2, 6))
    logits = dec(memory, ids)
    F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)).backward()
    assert memory.grad is not None and float(memory.grad.abs().sum()) > 0
    for name, p in dec.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), name


def _to_training_layout(src: CaptionDecoder) -> None:
    """Spectral-reparametrizes every Linear except lm_head, as training does, then moves u and v off the singular
    vectors and the scales off their initial value. Afterwards a training-mode forward (one power-iteration
    update of u and v) and an eval-mode forward use different weights."""
    enable_spectral_reparam([m for n, m in src.named_children() if n != 'lm_head'], init_norm_to_current=True)
    with torch.no_grad():
        for mod in src.modules():
            if parametrize.is_parametrized(mod):
                sn = mod.parametrizations.weight[0]
                for vec in (sn._u, sn._v):
                    vec.copy_(F.normalize(vec + 0.3 * torch.randn_like(vec), dim=0))
                sn.scale.add_(0.5 * torch.randn_like(sn.scale))
    src.eval()


def test_spectral_and_plain_layouts_load_to_the_same_decoder():
    cfg = _config()
    src = _decoder()
    _to_training_layout(src)
    spectral = {f'caption_decoder.{k}': v.clone() for k, v in src.state_dict().items()}
    assert 'caption_decoder.blocks.0.mlp.0.parametrizations.weight.original' in spectral
    assert 'caption_decoder.blocks.0.mlp.0.weight' not in spectral and 'caption_decoder.lm_head.weight' in spectral

    dec = CaptionDecoder.from_state_dict(spectral, cfg)
    realized = dec.state_dict()
    n = 0
    for key, original in spectral.items():
        if key.endswith('.parametrizations.weight.original'):
            base = key[:-len('parametrizations.weight.original')]
            u, v = spectral[base + 'parametrizations.weight.0._u'], spectral[base + 'parametrizations.weight.0._v']
            scale = spectral[base + 'parametrizations.weight.0.scale']
            expected = original * ((F.softplus(scale[0, 0]) + 0.05) / (torch.dot(u, original @ v) + 1e-6))
            torch.testing.assert_close(realized[base[len('caption_decoder.'):] + 'weight'], expected)
            n += 1
    assert n == 8 * DEPTH
    # realizing in training mode would update u and v first and give other weights
    trained = copy.deepcopy(src).train()
    assert not torch.allclose(trained.blocks[0].mlp[0].weight, dec.blocks[0].mlp[0].weight, rtol=1e-4, atol=1e-4)

    plain = CaptionDecoder.from_state_dict({f'caption_decoder.{k}': v for k, v in realized.items()}, cfg)
    assert plain.state_dict().keys() == realized.keys()
    assert all(torch.equal(v, realized[k]) for k, v in plain.state_dict().items())
    memory, ids = torch.randn(2, 9, MEM), torch.randint(0, VOCAB, (2, 6))
    with torch.no_grad():
        reference = src(memory, ids)
        torch.testing.assert_close(dec(memory, ids), reference, rtol=0, atol=0)
        torch.testing.assert_close(plain(memory, ids), reference, rtol=0, atol=0)


def test_from_state_dict_is_strict_and_reads_only_its_prefix():
    cfg = _config()
    state = {f'caption_decoder.{k}': v for k, v in _decoder().state_dict().items()}
    others = {'base_model.blocks.0.attn.qkv.weight': torch.zeros(3), 'sam_decoder.neck.0.weight': torch.zeros(2)}
    dec = CaptionDecoder.from_state_dict({**state, **others}, cfg)
    assert all(torch.equal(dec.state_dict()[k[len('caption_decoder.'):]], v) for k, v in state.items())
    missing = dict(state)
    del missing['caption_decoder.blocks.1.mlp.2.bias']
    with pytest.raises(RuntimeError, match='Missing key'):
        CaptionDecoder.from_state_dict(missing, cfg)
    with pytest.raises(RuntimeError, match='Unexpected key'):
        CaptionDecoder.from_state_dict({**state, 'caption_decoder.memory_bridge.weight': torch.zeros(DIM, MEM)}, cfg)
    with pytest.raises(RuntimeError, match='size mismatch'):
        CaptionDecoder.from_state_dict(state, _config(memory_dim=40))


# A checkpoint's `args.caption_decoder` as training writes it: decoder keys plus training-only keys.
TRAINING_BLOCK = {
    'enabled': True, 'neck': 'default', 'weight': 0.1, 'tokenizer': 'mistralai/Mistral-7B-v0.1', 'vocab_size': 32000,
    'depth': 12, 'dim': 768, 'num_heads': 12, 'heterogeneous_memory': True,
    'max_len': {'cap': 16384, 'aref': 2048, 'gcap': 4096, 'alt': 256, 'det': 16384, 'cdet': 4096},
    'type_dropout': 0.3, 'tasks': {'cap': True, 'det': True}, 'parallel_fraction': 0.0, 'coord_bins': 500,
    'coord_loss': 'soft_ntl', 'prior': {'enabled': True, 'alpha': 1.0}, 'digit_token_ids': None,
}


def test_from_checkpoint_config_reads_the_training_block():
    cfg = CaptionDecoderConfig.from_checkpoint_config(TRAINING_BLOCK, memory_dim=1280)
    # kpt and kdet are not in this block's max_len: they take DEFAULT_MAX_LEN
    assert cfg == CaptionDecoderConfig(max_len={**DEFAULT_MAX_LEN, 'alt': 256})
    assert (cfg.mlp_ratio, cfg.rope_base, cfg.token_ids) == (4.0, 10000.0, None)
    ids = {'bos': 1, 'eos': 2, 'digits': [5, 6]}
    tiny = CaptionDecoderConfig.from_checkpoint_config(
        {**TRAINING_BLOCK, 'dim': DIM, 'depth': DEPTH, 'num_heads': HEADS, 'vocab_size': VOCAB, 'token_ids': ids,
         'max_len': {'cap': 100}}, memory_dim=MEM)
    assert tiny == _config(token_ids=ids, max_len={**DEFAULT_MAX_LEN, 'cap': 100})


def test_from_checkpoint_config_reads_memory_registers():
    # evfm's `caption_decoder.memory_registers`: the decoder's memory is the backbone's register tokens, then the patch
    # tokens. Absent, it is false, as in training.
    assert CaptionDecoderConfig.from_checkpoint_config(TRAINING_BLOCK, memory_dim=1280).memory_registers is False
    cfg = CaptionDecoderConfig.from_checkpoint_config({**TRAINING_BLOCK, 'memory_registers': True}, memory_dim=1280)
    assert cfg == CaptionDecoderConfig(max_len={**DEFAULT_MAX_LEN, 'alt': 256}, memory_registers=True)
    cfg = CaptionDecoderConfig.from_checkpoint_config({**TRAINING_BLOCK, 'memory_registers': False}, memory_dim=1280)
    assert cfg.memory_registers is False


@pytest.mark.parametrize('change, match', [
    ({'heterogeneous_memory': False}, 'heterogeneous_memory'),
    ({'heterogeneous_memory': None}, 'heterogeneous_memory'),  # absent: the training default is false
    ({'rope_fraction': 0.5}, 'rope_fraction'),
    ({'depth': None}, 'depth'),
    ({'memory_registers': 1}, 'memory_registers'),       # training takes true or false only
    ({'memory_registers': 'true'}, 'memory_registers'),
])
def test_from_checkpoint_config_rejects_unsupported_blocks(change, match):
    block = {k: v for k, v in {**TRAINING_BLOCK, **change}.items() if v is not None}  # None removes the key
    with pytest.raises(ValueError, match=match):
        CaptionDecoderConfig.from_checkpoint_config(block, memory_dim=1280)
