import math

import pytest
import torch
import torch.nn.functional as F

from radio.vit_patch_generator import ViTPatchGenerator

R = 16  # canvas cells per side: max_input_dims 256 / patch 16


def _gen():
    torch.manual_seed(0)
    g = ViTPatchGenerator(patch_size=16, embed_dim=8, input_dims=64, max_input_dims=256)
    g.pos_embed.data.normal_()
    return g.eval()


def _canvas(g):
    return g.pos_embed.reshape(1, R, R, -1).permute(0, 3, 1, 2)


def _ref_resize_eval(canvas, input_dims):
    """The eval path of `_get_pos_embeddings` before this change (cpe_mode)."""
    max_dim = max(input_dims)
    pe = F.interpolate(canvas.float(), size=(max_dim, max_dim), align_corners=False, mode='bilinear')
    if input_dims[0] < pe.shape[-2]:
        pe = pe[..., :input_dims[0], :]
    if input_dims[1] < pe.shape[-1]:
        pe = pe[..., :, :input_dims[1]]
    if pe.shape[-2:] != input_dims:
        pe = F.interpolate(pe.float(), size=input_dims, align_corners=False, mode='bilinear')
    return pe


def _ref_crop_eval(canvas, input_dims):
    """evfm vit_patch_generator.py `_get_pos_embeddings`, non-training branch."""
    Ih, Iw = input_dims
    num_rows, num_cols = canvas.shape[-2:]
    if Ih > num_rows or Iw > num_cols:
        max_dim = max(Ih, Iw)
        crop_rows = max(1, round(num_rows * Ih / max_dim))
        crop_cols = max(1, round(num_cols * Iw / max_dim))
        pe = canvas[..., :crop_rows, :crop_cols]
        pe = F.interpolate(pe, size=input_dims, mode='bilinear', align_corners=True)
    else:
        pe = canvas[..., :Ih, :Iw]
    if pe.shape[-2:] != input_dims:
        pe = F.interpolate(pe, size=input_dims, align_corners=True, mode='bilinear')
    return pe


DIMS = [(4, 4), (4, 7), (3, 16), (20, 12), (17, 30)]


@pytest.mark.parametrize('dims', DIMS)
def test_resize_matches_previous_behaviour(dims):
    g = _gen()
    got = g._get_pos_embeddings(1, dims, flatten=False)
    torch.testing.assert_close(got, _ref_resize_eval(_canvas(g), dims))


@pytest.mark.parametrize('dims', DIMS)
def test_crop_eval_matches_evfm(dims):
    g = _gen()
    g.pos_embed_mode = 'crop'
    got = g._get_pos_embeddings(1, dims, flatten=False)
    torch.testing.assert_close(got, _ref_crop_eval(_canvas(g), dims))


def test_canvas_sized_grid_returns_canvas_in_both_modes():
    for mode in ('resize', 'crop'):
        g = _gen()
        g.pos_embed_mode = mode
        torch.testing.assert_close(g._get_pos_embeddings(1, (R, R)), g.pos_embed)


def test_crop_training_windows_are_exact_and_counted():
    g = _gen().train()
    g.pos_embed_mode = 'crop'
    canvas = _canvas(g)[0]
    out = g._get_pos_embeddings(3, (4, 5), flatten=False)
    assert out.shape == (3, 8, 4, 5)
    for b in range(3):
        assert any(torch.equal(out[b], canvas[:, r:r + 4, c:c + 5]) for r in range(R - 3) for c in range(R - 4))
    assert g.pos_usage.sum().item() == 3 * 4 * 5


def test_crop_training_covers_canvas():
    torch.manual_seed(0)
    g = _gen().train()
    g.pos_embed_mode = 'crop'
    for _ in range(200):
        g._get_pos_embeddings(1, (4, 4))
    assert bool((g.pos_usage > 0).all())


def test_pos_usage_loads_and_old_checkpoints_need_no_key():
    g = _gen()
    g.pos_usage.fill_(3.0)
    sd = g.state_dict()
    assert 'pos_usage' in sd
    g2 = _gen()
    g2.load_state_dict(sd, strict=True)
    assert g2.pos_usage.sum().item() == 3.0 * R * R
    old = {k: v for k, v in sd.items() if k != 'pos_usage'}
    g3 = _gen()
    g3.load_state_dict(old, strict=True)
    assert g3.pos_usage.sum().item() == 0.0


# The largest per-cell count in the stage-5 checkpoint. bf16 spaces values near it 2,048 apart, so
# `+= 1` is lost; fp16 overflows it to inf.
COUNT = 314831.0
CASTS = {'to_bf16': lambda g: g.to(torch.bfloat16), 'half': lambda g: g.half()}


@pytest.mark.parametrize('cast', CASTS.values(), ids=CASTS.keys())
def test_pos_usage_stays_fp32_under_module_casts(cast):
    g = _gen()
    g.pos_usage.fill_(COUNT)
    cast(g)
    assert g.pos_embed.dtype != torch.float32
    assert g.pos_usage.dtype == torch.float32
    assert bool((g.pos_usage == COUNT).all())
    assert g.state_dict()['pos_usage'].dtype == torch.float32


@pytest.mark.parametrize('cast', CASTS.values(), ids=CASTS.keys())
def test_crop_training_step_counts_exactly_after_cast(cast):
    g = _gen()
    g.pos_embed_mode = 'crop'
    g.pos_usage.fill_(COUNT)
    cast(g).train()
    g(torch.rand(2, 3, 64, 80, dtype=g.pos_embed.dtype))  # two 4 x 5 windows
    assert g.pos_usage.dtype == torch.float32
    assert g.pos_usage.double().sum().item() == COUNT * R * R + 2 * 4 * 5


def test_pos_usage_device_moves_still_apply():
    g = _gen()
    g.pos_usage.copy_(torch.arange(R * R, dtype=torch.float32).reshape(R, R) + COUNT)
    before = g.pos_usage.clone()
    g.to('cpu')
    assert torch.equal(g.pos_usage, before)
    g.to(device='meta', dtype=torch.bfloat16)
    assert g.pos_embed.device.type == 'meta' and g.pos_embed.dtype == torch.bfloat16
    assert g.pos_usage.device.type == 'meta' and g.pos_usage.dtype == torch.float32


@pytest.mark.parametrize('assign', [False, True], ids=['copy', 'assign'])
@pytest.mark.parametrize('src_dtype', [torch.float16, torch.float32], ids=['fp16', 'fp32'])
def test_pos_usage_loads_from_half_or_float(src_dtype, assign):
    sd = _gen().state_dict()
    sd['pos_usage'] = torch.full((R, R), 1000.0, dtype=src_dtype)
    g = _gen().half()
    g.load_state_dict(sd, strict=True, assign=assign)
    assert g.pos_usage.dtype == torch.float32
    assert bool((g.pos_usage == 1000.0).all())


def test_vis_cond_keys_are_ignored():
    g = _gen()
    sd = g.state_dict()
    sd['_vis_cond.norm_mean'] = torch.zeros(3, 1, 1)
    sd['_vis_cond.norm_std'] = torch.ones(3, 1, 1)
    _gen().load_state_dict(sd, strict=True)


def test_set_pos_embed_mode():
    from radio.vit_patch_generator import set_pos_embed_mode
    g = _gen()
    assert set_pos_embed_mode(g, 'crop') == 1
    assert g.pos_embed_mode == 'crop'
    with pytest.raises(ValueError, match='resize'):
        set_pos_embed_mode(g, 'stretch')
