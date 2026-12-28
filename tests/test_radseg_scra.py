import copy

import pytest
import torch

from radio.radseg import ReplacedAttentionBlock, SCRAAttention, SCRAPaperBlock, build_scra
from radseg_fixtures import EMBED_DIM, last_block_input, tiny_radio
from radseg_reference import ReferenceSCRAPaperBlock, SelfCorrelatingRecursiveAttn

GRID = (3, 5)  # the patch grid of the 48 x 80 inputs below


def _setup(**arg_overrides):
    """The last block, a copy of it for the reference, and the tokens entering it for a 2 x 3 x 48 x 80 input."""
    radio = tiny_radio(**arg_overrides)
    block = radio.model.blocks[-1]
    return block, copy.deepcopy(block), last_block_input(radio, torch.rand(2, 3, 48, 80))


def _reference_c(block, tau=10.0):
    block.attn = SelfCorrelatingRecursiveAttn(block.attn, dim=EMBED_DIM, scra_scaling=tau)
    return block


def _out(module, *args):
    with torch.no_grad():
        return module(*args)


def test_scra_c_matches_reference():
    block, ref, t = _setup()
    torch.testing.assert_close(_out(build_scra(block, 'c'), t, GRID), _out(_reference_c(ref), t),
                               rtol=1e-5, atol=1e-5)


def test_scra_c_accepts_attention_without_norm():
    # timm 0.9.x's `Attention` has no `norm` module.
    block, ref, t = _setup()
    del block.attn.norm, ref.attn.norm
    torch.testing.assert_close(_out(build_scra(block, 'c'), t, GRID), _out(_reference_c(ref), t),
                               rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('init_values', [None, 0.5])
def test_scra_p_matches_reference(init_values):
    kwargs = {'depth': 2} if init_values is None else {'depth': 2, 'init_values': init_values}
    block, ref, t = _setup(model_kwargs=kwargs)
    torch.testing.assert_close(_out(build_scra(block, 'p'), t, GRID), _out(ReferenceSCRAPaperBlock(ref, tau=10.0), t),
                               rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('variant', ['c', 'p'])
def test_scra_matches_reference_at_another_tau(variant):
    block, ref, t = _setup()
    ref = _reference_c(ref, tau=3.0) if variant == 'c' else ReferenceSCRAPaperBlock(ref, tau=3.0)
    torch.testing.assert_close(_out(build_scra(block, variant, tau=3.0), t, GRID), _out(ref, t), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('variant,cls', [('c', ReplacedAttentionBlock), ('p', SCRAPaperBlock)])
def test_scra_shares_the_block_and_leaves_it_unchanged(variant, cls):
    block, _, t = _setup(model_kwargs={'depth': 2, 'init_values': 0.5})
    modules, native = list(block.modules()), _out(block, t)
    mod = build_scra(block, variant)
    again = build_scra(block, variant)  # a second build from the same block works as well
    assert isinstance(mod, cls) and (variant == 'p' or isinstance(mod.attn, SCRAAttention))
    # The block's own parameters, under the block's names: nothing is copied.
    params, block_params = mod.state_dict(keep_vars=True), block.state_dict(keep_vars=True)
    assert list(params) == list(block_params) and all(params[k] is block_params[k] for k in params)
    assert list(block.modules()) == modules and torch.equal(_out(block, t), native)
    assert torch.equal(_out(mod, t, GRID), _out(again, t, GRID))
    assert not torch.allclose(_out(mod, t, GRID), native, atol=1e-3)


def test_unknown_variant_raises():
    with pytest.raises(ValueError, match="'c' or 'p'"):
        build_scra(tiny_radio().model.blocks[-1], 'v3')
