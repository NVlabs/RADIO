import copy

import pytest
import torch
import torch.nn.functional as F

from radio.adaptor_attn import AttnFDHead, AttnFDHeadRoPE
from radio.adaptor_module_factory import create_mlp_from_state
from radio.vision_transformer_navit import RoPE2D

CASTS = {'half': (lambda m: m.half(), torch.float16), 'bfloat16': (lambda m: m.to(torch.bfloat16), torch.bfloat16)}


def _state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def test_attn_state_with_rope_keys_builds_rope_head():
    from radio.adaptor_attn import AttnFDHeadRoPE
    torch.manual_seed(0)
    src = AttnFDHeadRoPE(128, 256, 32).eval()
    head = create_mlp_from_state('attn', _state(src), is_summary=False).eval()
    assert isinstance(head, AttnFDHeadRoPE)
    x = torch.randn(2, 12, 128)
    images = torch.zeros(2, 3, 48, 64)  # 3 x 4 patches at patch size 16
    y = head(x, images=images, patch_size=16)
    assert y.shape == (2, 12, 32)
    torch.testing.assert_close(y, src(x, images=images, patch_size=16))


def test_attn_state_with_timm_keys_builds_timm_head():
    torch.manual_seed(0)
    src = AttnFDHead(128, 256, 32)
    head = create_mlp_from_state('attn', _state(src), is_summary=False)
    assert type(head) is AttnFDHead


def test_rope_head_infers_square_grid_and_rejects_ragged():
    from radio.adaptor_attn import AttnFDHeadRoPE
    head = AttnFDHeadRoPE(128, 256, 32).eval()
    assert head(torch.randn(1, 16, 128)).shape == (1, 16, 32)
    with pytest.raises(ValueError):
        head(torch.randn(1, 15, 128))


def _positions(h, w):
    rows, cols = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                                indexing='ij')
    return torch.stack([rows.flatten(), cols.flatten()], dim=-1)  # (h * w, 2), row-major


@pytest.mark.parametrize('cast', CASTS)
def test_rope2d_tables_stay_fp32_under_module_casts(cast):
    """A module cast leaves `inv_freq` float32 and `rope_mask` bool, also after `reset_buffers`. Outside autocast, the
    cast module rotates 16-bit q and k exactly as the float32 module does: angles in fp32, cos / sin cast to q's
    dtype."""
    to, dtype = CASTS[cast]
    ref = RoPE2D(16, rope_fraction=0.75)
    rope = to(RoPE2D(16, rope_fraction=0.75))
    for module in (rope, to(RoPE2D(16, rope_fraction=0.75)).cpu()):
        assert module.inv_freq.dtype == torch.float32 and torch.equal(module.inv_freq, ref.inv_freq)
        assert module.rope_mask.dtype == torch.bool and torch.equal(module.rope_mask, ref.rope_mask)
    rope.reset_buffers()
    assert rope.inv_freq.dtype == torch.float32 and torch.equal(rope.inv_freq, ref.inv_freq)
    torch.manual_seed(0)
    q, k = torch.randn(2, 2, 4, 12, 16).to(dtype).unbind(0)  # (B, heads, S, D) with per-image positions (B, S, 2)
    pos = _positions(3, 4).expand(2, -1, -1)
    with torch.no_grad():
        for got, want in zip(rope(q, k, pos), ref(q, k, pos)):
            assert got.dtype == dtype and torch.equal(got, want)


@pytest.mark.parametrize('cast', CASTS)
def test_rope_head_runs_after_module_casts(cast):
    """An AttnFDHeadRoPE after `.half()` / `.to(torch.bfloat16)` keeps its RoPE tables float32 and runs on CPU, close
    to the float32 head: cosine >= 0.99 per token."""
    to, dtype = CASTS[cast]
    torch.manual_seed(0)
    # head_dim 32: six RoPE frequencies, most of them inexact in 16 bits. LayerScale 1: the attention shows in the
    # output.
    ref = AttnFDHeadRoPE(128, 256, 32, num_heads=4, init_values=1.0).eval()
    head = to(copy.deepcopy(ref))
    assert head.rope.inv_freq.dtype == torch.float32 and head.blocks[0].attn.qkv.weight.dtype == dtype
    x = torch.randn(2, 12, 128)
    images = torch.zeros(2, 3, 48, 64)  # 3 x 4 patches at patch size 16
    with torch.no_grad():
        want = ref(x, images=images, patch_size=16)
        got = head(x.to(dtype), images=images, patch_size=16)  # as GenericAdaptor feeds it: in the head's dtype
    cos = F.cosine_similarity(got.float(), want.float(), dim=-1)
    assert got.shape == want.shape and float(cos.min()) >= 0.99, cos
