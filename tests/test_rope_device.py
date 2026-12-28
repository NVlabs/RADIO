"""RoPE2D takes the manual rotate-half path on CPU tensors, even where flash_attn's fused kernel imports."""
import pytest
import torch

from radio import vision_transformer_navit as navit
from radio.adaptor_attn import AttnFDHeadRoPE


def _fused_stub(*args, **kwargs):
    raise AssertionError('fused rotary kernel called with CPU tensors')


def _positions(h, w):
    rows, cols = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing='ij')
    return torch.stack([rows.flatten(), cols.flatten()], dim=-1)  # (h * w, 2)


def _run_both(monkeypatch, fn):
    """Run `fn` with the fused kernel unavailable, then with it available but raising if called."""
    monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', False)
    ref = fn()
    monkeypatch.setattr(navit, '_FUSED_ROTARY_AVAILABLE', True)
    monkeypatch.setattr(navit, '_apply_rotary_emb_fused', _fused_stub)
    return ref, fn()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('batched', [True, False])
def test_rope2d_cpu_uses_manual_path(monkeypatch, batched, dtype):
    torch.manual_seed(0)
    rope = navit.RoPE2D(32)
    pos = _positions(3, 4)
    if batched:  # (B, heads, S, D) with per-image positions (B, S, 2)
        q, k = torch.randn(2, 2, 4, 12, 32, dtype=dtype).unbind(0)
        pos = pos.unsqueeze(0).expand(2, -1, -1)
    else:  # varlen layout: (heads, S, D) with positions (S, 2)
        q, k = torch.randn(2, 4, 12, 32, dtype=dtype).unbind(0)
    ref, out = _run_both(monkeypatch, lambda: rope(q, k, pos))
    for o, r in zip(out, ref):
        assert torch.equal(o, r)


def test_rope_head_cpu_uses_manual_path(monkeypatch):
    torch.manual_seed(0)
    head = AttnFDHeadRoPE(128, 256, 32).eval()
    x = torch.randn(2, 12, 128)
    images = torch.zeros(2, 3, 48, 64)  # 3 x 4 patches at patch size 16
    with torch.no_grad():
        ref, out = _run_both(monkeypatch, lambda: head(x, images=images, patch_size=16))
    torch.testing.assert_close(out, ref)
