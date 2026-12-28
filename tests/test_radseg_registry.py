import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from radio.radseg import RADSeg, registry
from radio.radseg.backbone import timm_vit_backbone, unmodified_last_block
from radseg_fixtures import EMBED_DIM, stub_text_adaptor, tiny_radio


@pytest.fixture
def temp_components(monkeypatch):
    """Two modifiers, an aggregator and a preset in fresh registries (the real ones are restored after)."""
    monkeypatch.setattr(registry, '_MODIFIERS', dict())
    monkeypatch.setattr(registry, '_AGGREGATORS', dict())
    monkeypatch.setattr(registry, '_PRESETS', dict())
    registry.register_last_block_modifier('mod_a')(lambda block, tau=1.0: None)
    registry.register_last_block_modifier('mod_b')(lambda block, gamma=1.0: None)
    registry.register_feature_aggregator('agg')(lambda feats, tau=1.0: feats)
    registry.register_preset('p', 'mod_a', dict(tau=2.0), 'agg', dict(tau=3.0))


def test_resolve_returns_a_copy(temp_components):
    cfg = registry.resolve_preset('p')
    assert cfg == dict(modifier='mod_a', modifier_kwargs=dict(tau=2.0), aggregator='agg', aggregator_kwargs=dict(tau=3.0))
    cfg['modifier_kwargs']['tau'] = 9.0
    assert registry.resolve_preset('p')['modifier_kwargs'] == dict(tau=2.0)


def test_register_deep_copies_kwargs(temp_components):
    mod_kwargs, agg_kwargs = dict(tau=[2.0]), dict(tau=[3.0])
    registry.register_preset('q', 'mod_a', mod_kwargs, 'agg', agg_kwargs)
    mod_kwargs['tau'].append(9.0)
    agg_kwargs['tau'].append(9.0)
    cfg = registry.resolve_preset('q')
    assert cfg['modifier_kwargs'] == dict(tau=[2.0]) and cfg['aggregator_kwargs'] == dict(tau=[3.0])


def test_kwargs_overrides_merge(temp_components):
    cfg = registry.resolve_preset('p', modifier_kwargs=dict(extra=1), aggregator_kwargs=dict(tau=4.0))
    assert cfg['modifier_kwargs'] == dict(tau=2.0, extra=1) and cfg['aggregator_kwargs'] == dict(tau=4.0)


def test_new_component_starts_from_empty_kwargs(temp_components):
    cfg = registry.resolve_preset('p', modifier='mod_b', aggregator=None)
    assert cfg == dict(modifier='mod_b', modifier_kwargs=dict(), aggregator=None, aggregator_kwargs=dict())


def test_same_component_keeps_its_kwargs(temp_components):
    assert registry.resolve_preset('p', modifier='mod_a')['modifier_kwargs'] == dict(tau=2.0)
    assert registry.resolve_preset('p', aggregator='agg')['aggregator_kwargs'] == dict(tau=3.0)


@pytest.mark.parametrize('kwargs', [
    dict(name='nope'),
    dict(name='p', modifier='nope'),
    dict(name='p', aggregator='nope'),
    dict(name='p', foo=1),
    dict(name='p', aggregator=None, aggregator_kwargs=dict(tau=5.0)),
])
def test_invalid_settings_raise(temp_components, kwargs):
    with pytest.raises(ValueError):
        registry.resolve_preset(**kwargs)


def test_duplicate_names_raise(temp_components):
    with pytest.raises(ValueError, match='already registered'):
        registry.register_last_block_modifier('mod_a')(lambda block: None)
    with pytest.raises(ValueError, match='already registered'):
        registry.register_feature_aggregator('agg')(lambda feats: feats)
    with pytest.raises(ValueError, match='already registered'):
        registry.register_preset('p', 'mod_a')


def test_backbone_checks():
    radio = tiny_radio()
    assert timm_vit_backbone(radio) is radio.model
    assert unmodified_last_block(radio) is radio.model.blocks[-1]
    with pytest.raises(ValueError, match='timm ViT'):
        timm_vit_backbone(SimpleNamespace(model=nn.Linear(2, 2), window_size=None))
    with pytest.raises(ValueError, match='timm ViT'):
        timm_vit_backbone(tiny_radio(cpe_max_size=None))
    with pytest.raises(ValueError, match='ViTDet'):
        timm_vit_backbone(tiny_radio(window_size=2))


def test_extension_api_is_exported():
    # What a new last-block modifier builds on is importable from the package.
    import radio.radseg as radseg
    from radio.radseg import backbone, model
    for name in ('timm_vit_backbone', 'unmodified_last_block', 'AttentionReplacement', 'ReplacedAttentionBlock',
                 'LastBlockHead'):
        assert getattr(radseg, name, None) is getattr(backbone, name)
    assert radseg.check_sliding_window is model.check_sliding_window


class _Scaled(nn.Module):
    """A custom modifier's module: the block's output times `scale`. It records the arguments of each call."""

    def __init__(self, block, scale):
        super().__init__()
        self.block, self.scale, self.calls = block, scale, []

    def forward(self, x, patch_grid):
        self.calls.append((tuple(x.shape), patch_grid))
        return self.block(x) * self.scale


def test_custom_modifier_runs_in_radseg(temp_components):
    # A modifier registered with the `build(block, **kwargs)` contract: RADSeg builds it from the last block and
    # calls it with the tokens entering that block and the input's patch grid.
    registry.register_last_block_modifier('scaled')(lambda block, scale=1.0: _Scaled(block, scale))
    radio, lang = tiny_radio(), stub_text_adaptor()
    block = radio.model.blocks[-1]
    plain = RADSeg(copy.deepcopy(radio), copy.deepcopy(lang), modifier=None, aggregator=None)
    same = RADSeg(copy.deepcopy(radio), copy.deepcopy(lang), modifier='scaled', aggregator=None)
    doubled = RADSeg(radio, lang, modifier='scaled', modifier_kwargs=dict(scale=2.0), aggregator=None)
    x = torch.rand(2, 3, 48, 80)
    with torch.no_grad():
        assert torch.equal(same.encode_image(x), plain.encode_image(x))
        assert not torch.allclose(doubled.encode_image(x), plain.encode_image(x), atol=1e-3)
    assert same.head.block.calls == [((2, 5 + 15, EMBED_DIM), (3, 5))]  # 5 prefix tokens, a 3x5 grid
    assert doubled.head.block.block is block and radio.model.blocks[-1] is block


@pytest.mark.parametrize('old,new', [('scra_v1', 'scra_c'), ('scra_v2', 'scra_p')])
def test_old_scra_names_still_work(old, new):
    # SCRA v1 and v2 became SCRA-c (RADSeg's released code) and SCRA-p (the RADSeg paper's equations) on 2026-11-18.
    with pytest.warns(FutureWarning, match=f"'{old}' is now '{new}'"):
        assert registry.get_last_block_modifier(old) is registry.get_last_block_modifier(new)
    with pytest.warns(FutureWarning):
        model = RADSeg(tiny_radio(), stub_text_adaptor(), modifier=old, aggregator=None)
    assert model.modifier_name == new


def test_an_old_scra_name_keeps_the_presets_kwargs():
    # 'scra_v1' names the '2d' preset's own modifier, so its tau=10 stays (a different modifier would start empty).
    with pytest.warns(FutureWarning):
        assert registry.resolve_preset('2d', modifier='scra_v1') == registry.resolve_preset('2d')
    with pytest.warns(FutureWarning):
        assert registry.resolve_preset('3d', modifier='scra_v2', modifier_kwargs=dict(tau=3.0)) == \
            registry.resolve_preset('3d', modifier_kwargs=dict(tau=3.0))


def test_old_scra_variants_and_class_names_still_work():
    from radio.radseg import SCRAPaperBlock, SCRAv2Block, build_scra
    from radio.radseg.scra import build_scra_p, build_scra_v2
    assert SCRAv2Block is SCRAPaperBlock and build_scra_v2 is build_scra_p
    block = tiny_radio().model.blocks[-1]
    with pytest.warns(FutureWarning, match="'v2' is now 'p'"):
        assert isinstance(build_scra(block, 'v2'), SCRAPaperBlock)
