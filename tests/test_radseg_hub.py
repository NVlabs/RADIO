import pytest
import torch
from timm.models.vision_transformer import Attention

import hubconf
from radio.adaptor_registry import adaptor_registry
from radio.radseg import NARadioAttention, RADSeg, SCRAAttention
from radseg_fixtures import StubTextAdaptor, fake_load_state_dict_from_url, tiny_checkpoint

TEACHERS = [
    {'name': 'clip', 'type': 'open_clip', 'model': 'ViT-H-14-378-quickgelu'},
    {'name': 'siglip2', 'type': 'siglip2', 'model': 'siglip2-so400m'},
    {'name': 'sam', 'type': 'sam', 'use_summary': False},
]


@pytest.fixture
def stub_text(monkeypatch):
    for t in ('siglip2', 'open_clip'):
        monkeypatch.setitem(adaptor_registry._registry, t, StubTextAdaptor)


@pytest.fixture
def path(tmp_path, stub_text):
    return tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS)


def test_default_preset_and_adaptor(path):
    model = hubconf.radseg_model(path)
    assert isinstance(model, RADSeg) and not model.training
    assert model.lang_adaptor is not None and len(model.radio.adaptors) == 0
    assert isinstance(model.head.block.attn, SCRAAttention) and isinstance(model.radio.model.blocks[-1].attn, Attention)
    assert model.modifier_name == 'scra_c' and model.aggregator_name == 'scga'
    out = model.segment(torch.rand(1, 3, 40, 56), ['cat', 'dog'])
    assert out.probs.shape == (1, 2, 40, 56)


def test_explicit_adaptor_matches_its_summary_head(path):
    model = hubconf.radseg_model(path, adaptor_name='clip')
    radio = hubconf.radio_model(path, adaptor_names=['clip'])
    torch.testing.assert_close(model.lang_adaptor.head_mlp.state_dict(), radio.adaptors['clip'].head_mlp.state_dict())


def test_default_adaptor_is_siglip2(path):
    model = hubconf.radseg_model(path)
    radio = hubconf.radio_model(path, adaptor_names=['siglip2'])
    torch.testing.assert_close(model.lang_adaptor.head_mlp.state_dict(), radio.adaptors['siglip2'].head_mlp.state_dict())


@pytest.mark.parametrize('kwargs,match', [
    (dict(adaptor_name='nope'), 'Known names'),
    (dict(adaptor_name='sam'), 'use_summary'),
    (dict(vitdet_window_size=2), 'does not accept'),
    (dict(adaptor_names=['clip']), 'does not accept'),
    (dict(foo=1), 'Unknown keyword'),
    (dict(sliding_window=(32, 16)), 'Unknown keyword'),  # the `radio.radseg.sliding_window` function's job
    (dict(preset='nope'), 'Unknown preset'),
])
def test_invalid_arguments_raise(path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        hubconf.radseg_model(path, **kwargs)


@pytest.fixture
def adaptor_calls(monkeypatch):
    """The adaptor names `hubconf._create_adaptor` is called with (it builds the text tower)."""
    calls = []
    create = hubconf._create_adaptor

    def record(args, state_dict, adaptor_name, *rest, **kwargs):
        calls.append(adaptor_name)
        return create(args, state_dict, adaptor_name, *rest, **kwargs)

    monkeypatch.setattr(hubconf, '_create_adaptor', record)
    return calls


def test_backbone_check_runs_before_the_text_tower(path, tmp_path, adaptor_calls):
    with pytest.raises(ValueError, match='timm ViT'):
        hubconf.radseg_model(tiny_checkpoint(tmp_path / 'no_cpe.pth.tar', TEACHERS, cpe_max_size=None))
    assert adaptor_calls == []
    hubconf.radseg_model(path)
    assert adaptor_calls == ['siglip2']


def test_use_ema_selects_the_same_language_head_as_radio_model(tmp_path, stub_text):
    path = tiny_checkpoint(tmp_path / 'ema.pth.tar', TEACHERS, ema_head_offset=1.0)
    heads = dict()
    for use_ema in (True, False):
        heads[use_ema] = hubconf.radseg_model(path, use_ema=use_ema).lang_adaptor.head_mlp.state_dict()
        radio = hubconf.radio_model(path, adaptor_names=['siglip2'], use_ema=use_ema)
        torch.testing.assert_close(heads[use_ema], radio.adaptors['siglip2'].head_mlp.state_dict(), rtol=0, atol=0)
    # The EMA and raw heads differ, so the comparison above can fail.
    assert any(not torch.equal(heads[True][k], heads[False][k]) for k in heads[True])


def test_overrides_reach_their_targets(path):
    model = hubconf.radseg_model(path, preset='naradio', modifier_kwargs=dict(legacy_grid_order=True),
                                 ignore_thresh=0.2, pos_embed_mode='crop')
    attn = model.head.block.attn
    assert isinstance(attn, NARadioAttention) and attn.legacy_grid_order and attn.attn_type == 'kk'
    assert model.ignore_thresh == 0.2 and model.aggregator_name is None
    assert model.radio.model.patch_generator.pos_embed_mode == 'crop'


def test_radio_model_adaptors_unchanged(path):
    radio = hubconf.radio_model(path, adaptor_names=['siglip2', 'sam'])
    assert isinstance(radio.adaptors['siglip2'], StubTextAdaptor) and radio.adaptors['sam'].head_mlp is None
    assert radio.adaptors['siglip2'].head_idx == 0


def test_default_version_is_v5(tmp_path, stub_text, monkeypatch):
    # The checkpoint args say 'resize', so 'crop' can only come from the resource entry.
    path = tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS, pos_embed_mode='resize')
    urls = fake_load_state_dict_from_url(monkeypatch, path)
    model = hubconf.radseg_model()
    assert urls == [hubconf.RESOURCE_MAP['c-radio_v5-h'].url]
    assert model.radio.model.patch_generator.pos_embed_mode == 'crop'


@pytest.fixture
def v5b(tmp_path, stub_text, monkeypatch):
    """`c-radio_v5-b` by name, its download replaced by a tiny checkpoint: only the resource entry's settings matter."""
    fake_load_state_dict_from_url(monkeypatch, tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS))
    return 'c-radio_v5-b'


def test_resource_presets_are_raw(v5b, capsys):
    model = hubconf.radseg_model(v5b)  # '2d': the raw last-block features, no SCRA and no SCGA
    assert model.modifier_name is None and isinstance(model.radio.model.blocks[-1].attn, Attention)
    assert model.aggregator_name is None
    assert ("preset '2d' with the settings of c-radio_v5-b: modifier=None, aggregator=None"
            in capsys.readouterr().out)
    model = hubconf.radseg_model(v5b, preset='3d')
    assert model.modifier_name is None and model.aggregator_name is None
    out = model.segment(torch.rand(1, 3, 40, 56), ['cat', 'dog'])
    assert out.probs.shape == (1, 2, 40, 56)


@pytest.mark.parametrize('kwargs', [dict(modifier='scra_c'), dict(modifier_kwargs=dict(tau=5.0))])
def test_caller_modifier_settings_replace_the_resource_presets(v5b, kwargs):
    # Either modifier setting keeps the shared preset's SCRA-c, with the caller's settings applied; the aggregator,
    # which the caller leaves alone, is the resource entry's (none).
    model = hubconf.radseg_model(v5b, **kwargs)
    assert model.modifier_name == 'scra_c' and isinstance(model.head.block.attn, SCRAAttention)
    assert model.head.block.attn.tau == kwargs.get('modifier_kwargs', dict(tau=10.0))['tau']
    assert model.aggregator_name is None


def test_resource_presets_leave_other_presets_and_models(v5b, tmp_path, monkeypatch):
    model = hubconf.radseg_model(v5b, preset='naradio')
    assert isinstance(model.head.block.attn, NARadioAttention)
    model = hubconf.radseg_model('c-radio_v5-h')  # its entry has no radseg_presets
    assert model.modifier_name == 'scra_c' and model.aggregator_name == 'scga'
