import warnings
from argparse import Namespace

import pytest
import torch

import hubconf
from radio.common import RadioResource, resolve_pos_embed_mode
from radio.input_conditioner import get_default_conditioner
from radio.radio_model import create_model_from_args


def _args(**overrides):
    a = Namespace(
        model='vit_tiny_patch16_224', model_kwargs={'depth': 2}, pretrained=False, in_chans=None,
        input_size=None, num_classes=0, drop=0.0, drop_path=None, drop_block=None, gp='token',
        bn_momentum=None, bn_eps=None, torchscript=False, initial_checkpoint=None, model_norm=False,
        cpe_max_size=128, cls_token_per_teacher=False, register_multiple=None, cpe_num_registers=None,
        teachers=[{'name': 't', 'type': 'generic', 'use_summary': True}],
        spectral_reparam=False, damp=None, dtype=torch.float32, mlp_version='v2',
    )
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


def _checkpoint(tmp_path, usage=None, vis_cond=False, **arg_overrides):
    args = _args(**arg_overrides)
    model = create_model_from_args(_args(**arg_overrides))
    sd = {f'base_model.{k}': v for k, v in model.state_dict().items()}
    sd.pop('base_model.patch_generator.pos_usage', None)  # public checkpoints have no pos_usage
    if usage is not None:
        sd['base_model.patch_generator.pos_usage'] = torch.full((8, 8), float(usage))
    if vis_cond:
        sd['base_model.patch_generator._vis_cond.norm_mean'] = torch.zeros(3, 1, 1)
        sd['base_model.patch_generator._vis_cond.norm_std'] = torch.ones(3, 1, 1)
    sd.update({f'input_conditioner.{k}': v for k, v in get_default_conditioner().state_dict().items()})
    path = tmp_path / 'chk.pth.tar'
    torch.save({'args': args, 'state_dict': sd}, path)
    return str(path)


def _load(path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = hubconf.radio_model(version=path, **kwargs)
    key_warnings = [str(w.message) for w in caught if 'keys in state dict' in str(w.message)]
    return model, key_warnings


def test_checkpoint_without_pos_usage_has_no_warnings(tmp_path):
    model, key_warnings = _load(_checkpoint(tmp_path))
    assert key_warnings == []
    assert model.model.patch_generator.pos_embed_mode == 'resize'


def test_nonzero_pos_usage_stays_resize(tmp_path):
    # Nonzero pos_usage counts alone do not select 'crop'.
    model, key_warnings = _load(_checkpoint(tmp_path, usage=1, vis_cond=True))
    assert key_warnings == []
    assert model.model.patch_generator.pos_embed_mode == 'resize'


def test_args_field_selects_crop(tmp_path):
    model, _ = _load(_checkpoint(tmp_path, usage=1, pos_embed_mode='crop'))
    assert model.model.patch_generator.pos_embed_mode == 'crop'


def test_navit_checkpoint_loads_with_crop(tmp_path):
    # A checkpoint trained with a `navit:` config read its position table as exact top-left cell windows.
    model, _ = _load(_checkpoint(tmp_path, usage=1, navit=True))
    assert model.model.patch_generator.pos_embed_mode == 'crop'


def test_explicit_argument_beats_args(tmp_path):
    model, _ = _load(_checkpoint(tmp_path, pos_embed_mode='resize'), pos_embed_mode='crop')
    assert model.model.patch_generator.pos_embed_mode == 'crop'


def test_invalid_mode_raises(tmp_path):
    with pytest.raises(ValueError, match='resize'):
        _load(_checkpoint(tmp_path), pos_embed_mode='stretch')


def _mode_warnings(path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = hubconf.radio_model(version=path, **kwargs)
    return model, [str(w.message) for w in caught if 'pos_embed_mode' in str(w.message)]


def test_mode_without_patch_generator_warns(tmp_path):
    # Without CPE, the timm ViT keeps its own position embedding and has no ViTPatchGenerator.
    model, msgs = _mode_warnings(_checkpoint(tmp_path, cpe_max_size=None), pos_embed_mode='crop')
    assert getattr(model.model, 'patch_generator', None) is None
    assert len(msgs) == 1
    assert 'not applied' in msgs[0] and '(from argument)' in msgs[0] and 'ViTPatchGenerator' in msgs[0]


@pytest.mark.parametrize('in_args', [dict(), dict(pos_embed_mode='crop'), dict(navit=True)],
                         ids=['default', 'checkpoint args', 'checkpoint navit'])
def test_mode_without_patch_generator_is_silent_unless_asked_for(tmp_path, in_args):
    # A mode from the checkpoint's own args is not a request: a NaViT release file carries the `navit` flag of its
    # training config and has no position table to apply it to.
    _, msgs = _mode_warnings(_checkpoint(tmp_path, cpe_max_size=None, **in_args))
    assert msgs == []


def test_bf16_checkpoint_keeps_fp32_pos_usage(tmp_path):
    # hubconf casts the model to `args.dtype` after loading; the counts must survive it exactly.
    model, _ = _load(_checkpoint(tmp_path, usage=314831, dtype=torch.bfloat16))
    pg = model.model.patch_generator
    assert pg.pos_embed.dtype == torch.bfloat16
    assert pg.pos_usage.dtype == torch.float32
    assert bool((pg.pos_usage == 314831.0).all())


def test_resolution_order():
    res = RadioResource('url', patch_size=16, max_resolution=2192, preferred_resolution=None, pos_embed_mode='crop')
    args = Namespace(pos_embed_mode='resize')
    assert resolve_pos_embed_mode('resize', res, args) == ('resize', 'argument')
    assert resolve_pos_embed_mode(None, res, args) == ('crop', 'resource')
    assert resolve_pos_embed_mode(None, None, args) == ('resize', 'checkpoint args')
    assert resolve_pos_embed_mode(None, None, Namespace()) == ('resize', 'default')


def test_navit_falls_back_to_crop():
    # `navit` in the checkpoint args (the training config, or a release file's flag) means 'crop', after an explicit
    # mode, the resource entry and a stored `pos_embed_mode`; `navit: false` (pre-NaViT runs) keeps the default.
    assert resolve_pos_embed_mode(None, None, Namespace(navit=True)) == ('crop', 'checkpoint navit')
    navit_config = Namespace(navit={'batch_token_budget': 16384})
    assert resolve_pos_embed_mode(None, None, navit_config) == ('crop', 'checkpoint navit')
    assert resolve_pos_embed_mode(None, None, Namespace(navit=False)) == ('resize', 'default')
    stored = Namespace(navit=True, pos_embed_mode='resize')
    assert resolve_pos_embed_mode(None, None, stored) == ('resize', 'checkpoint args')
    res = RadioResource('url', patch_size=16, max_resolution=2192, preferred_resolution=None, pos_embed_mode='resize')
    assert resolve_pos_embed_mode(None, res, Namespace(navit=True)) == ('resize', 'resource')
    assert resolve_pos_embed_mode('resize', None, Namespace(navit=True)) == ('resize', 'argument')


def test_checkpoint_without_spectral_reparam_field_loads(tmp_path):
    # radio_v1-era checkpoints predate args.spectral_reparam and carry no EMA weights.
    path = _checkpoint(tmp_path)
    chk = torch.load(path, weights_only=False)
    del chk['args'].spectral_reparam
    torch.save(chk, path)
    model, key_warnings = _load(path)
    assert key_warnings == []
    with torch.no_grad():
        out = model(torch.rand(1, 3, 32, 32))
    assert torch.isfinite(out.features).all()
