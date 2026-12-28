import copy

import pytest
import torch

from radio.radseg import (NARadioAttention, RADSeg, ReplacedAttentionBlock, build_naradio, resolve_preset,
                          sliding_window, spatial_prior)
from radseg_fixtures import EMBED_DIM, head_per_token, last_block_input, stub_text_adaptor, tiny_radio
from radseg_reference import GaussKernelAttn, single_inference, sliding_inference, spatial_prior as ref_spatial_prior

NUM_PREFIX = 5  # tiny_radio: 1 CLS token + 4 registers


@pytest.mark.parametrize('legacy', [False, True])
def test_prior_matches_reference(legacy):
    torch.testing.assert_close(spatial_prior(3, 5, 7.0, NUM_PREFIX, legacy_grid_order=legacy),
                               ref_spatial_prior(3, 5, 7.0, NUM_PREFIX, 'cpu', legacy=legacy))


def test_prior_layout():
    prior = spatial_prior(3, 5, 2.0, NUM_PREFIX)
    assert prior.shape == (NUM_PREFIX + 15, NUM_PREFIX + 15)
    assert prior[:NUM_PREFIX].abs().sum() == 0 and prior[:, :NUM_PREFIX].abs().sum() == 0
    torch.testing.assert_close(prior[NUM_PREFIX:, NUM_PREFIX:].diagonal(), torch.ones(15))
    assert not torch.equal(prior, spatial_prior(3, 5, 2.0, NUM_PREFIX, legacy_grid_order=True))
    torch.testing.assert_close(spatial_prior(4, 4, 2.0, NUM_PREFIX), spatial_prior(4, 4, 2.0, NUM_PREFIX, legacy_grid_order=True))


def _reference_block(block, size, **flags):
    ref = copy.deepcopy(block)
    ref.attn = GaussKernelAttn(ref.attn, size, 7.0, 'cpu', dim=EMBED_DIM, num_prefix_tokens=NUM_PREFIX, **flags)
    return ref


def _reference_radio(radio, size, **flags):
    ref = copy.deepcopy(radio)
    blk = ref.model.blocks[-1]
    blk.attn = GaussKernelAttn(blk.attn, size, 7.0, 'cpu', dim=EMBED_DIM, num_prefix_tokens=NUM_PREFIX, **flags)
    return ref


def _out(module, *args):
    with torch.no_grad():
        return module(*args)


@pytest.mark.parametrize('attn,legacy,gauss', [('kk', True, True), ('kk', False, True), ('qk', True, True), ('kk', True, False)])
def test_matches_rayfronts(attn, legacy, gauss):
    radio = tiny_radio()
    block = radio.model.blocks[-1]
    t = last_block_input(radio, torch.rand(2, 3, 48, 80))
    ref = _reference_block(block, (48, 80), keep_qk=attn == 'qk', fix_gauss=not legacy, no_gauss_add=not gauss)
    mod = build_naradio(block, attn=attn, gauss_std=7.0, gauss=gauss, legacy_grid_order=legacy)
    torch.testing.assert_close(_out(mod, t, (3, 5)), _out(ref, t), rtol=1e-5, atol=1e-5)


def test_accepts_attention_without_norm():
    # timm 0.9.x's `Attention` has no `norm` module.
    radio = tiny_radio()
    block = radio.model.blocks[-1]
    t = last_block_input(radio, torch.rand(2, 3, 48, 80))
    del block.attn.norm
    ref = _reference_block(block, (48, 80), fix_gauss=True)
    torch.testing.assert_close(_out(build_naradio(block), t, (3, 5)), _out(ref, t), rtol=1e-5, atol=1e-5)


def test_prior_follows_grid_changes():
    # Review Focus 4: one NARADIO model at several input sizes, full frame and in 32 x 32 sliding windows. The prior
    # follows the patch grid of each input the backbone sees.
    radio, lang = tiny_radio(), stub_text_adaptor()
    ref, ref_lang = _reference_radio(radio, (48, 80)), copy.deepcopy(lang)
    model = RADSeg(radio, lang, **resolve_preset('naradio', modifier_kwargs={'legacy_grid_order': True}))
    single = lambda img: single_inference(ref, img)
    for size, window in [((48, 80), None), ((64, 32), None), ((40, 72), 32), ((48, 80), None), ((64, 48), 32)]:
        ref.model.blocks[-1].attn.update_input_resolution(size if window is None else (window, window))
        x = torch.rand(1, 3, *size)
        if window is None:
            got, expected = _out(model.encode_image, x), _out(single, x)
        else:
            got = _out(sliding_window, model, x, window, 16)
            expected = _out(lambda: head_per_token(ref_lang, sliding_inference(single, x, 16, window)))
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('name,value', [('gauss_std', 2.0), ('legacy_grid_order', True)])
def test_prior_follows_setting_changes(name, value):
    # A setting changed after a forward rebuilds the cached prior, although the grid stays the same.
    radio = tiny_radio()
    block = radio.model.blocks[-1]
    mod, fresh = build_naradio(block), build_naradio(block, **{name: value})
    # A 3x5 grid: the legacy order changes the prior only on non-square grids.
    t = last_block_input(radio, torch.rand(1, 3, 48, 80))
    _out(mod, t, (3, 5))
    setattr(mod.attn, name, value)
    assert torch.equal(_out(mod, t, (3, 5)), _out(fresh, t, (3, 5)))


def test_one_cached_prior_per_device():
    radio = tiny_radio()
    block = radio.model.blocks[-1]
    mod = build_naradio(block)
    _out(mod, last_block_input(radio, torch.rand(1, 3, 48, 80)), (3, 5))
    t = last_block_input(radio, torch.rand(1, 3, 64, 32))
    torch.testing.assert_close(_out(mod, t, (4, 2)), _out(_reference_block(block, (64, 32), fix_gauss=True), t),
                               rtol=1e-5, atol=1e-5)
    assert len(mod.attn._priors) == 1


def test_shares_the_block_and_checks_attn_type():
    radio = tiny_radio()
    block = radio.model.blocks[-1]
    modules = list(block.modules())
    mod = build_naradio(block)
    assert isinstance(mod, ReplacedAttentionBlock) and isinstance(mod.attn, NARadioAttention)
    # The block's own parameters, under the block's names: nothing is copied, and nothing is hooked.
    params, block_params = mod.state_dict(keep_vars=True), block.state_dict(keep_vars=True)
    assert list(params) == list(block_params) and all(params[k] is block_params[k] for k in params)
    assert list(block.modules()) == modules and not radio.model.patch_generator._forward_pre_hooks
    with pytest.raises(ValueError, match="'kk' or 'qk'"):
        build_naradio(block, attn='vv')


def test_builtin_presets():
    assert resolve_preset('2d') == dict(modifier='scra_c', modifier_kwargs=dict(tau=10.0),
                                        aggregator='scga', aggregator_kwargs=dict(tau=10.0))
    assert resolve_preset('3d') == dict(modifier='scra_p', modifier_kwargs=dict(tau=10.0),
                                        aggregator=None, aggregator_kwargs=dict())
    assert resolve_preset('naradio') == dict(modifier='naradio', modifier_kwargs=dict(attn='kk', gauss_std=7.0),
                                             aggregator=None, aggregator_kwargs=dict())
