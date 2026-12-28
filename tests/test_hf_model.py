# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""The pieces of the HF model that v5 needs: the shared summary_idxs rule, per-head MLP versions and optional summary
heads in config-built adaptors, recomputable RoPE tables, the HF config's position-embedding mode, the HF forward's
arguments, and a code bundle without absolute `radio` imports. CPU, tiny models."""
import math
from argparse import Namespace
from pathlib import Path

import pytest
import torch

import hubconf
from radio.adaptor_attn import AttnFDHeadRoPE
from radio.adaptor_base import AdaptorInput
from radio.adaptor_generic import GenericAdaptor
from radio.radio_model import summary_idxs_from_args
from radio.vision_transformer_navit import RoPE2D
from radseg_fixtures import EMBED_DIM, tiny_args, tiny_checkpoint

GENERIC = {'type': 'generic'}


def test_summary_idxs_from_args():
    teachers = [dict(GENERIC, name='a'), dict(GENERIC, name='b', use_summary=False), dict(GENERIC, name='c'),
                dict(GENERIC, name='a')]
    per_teacher = Namespace(teachers=teachers, cls_token_per_teacher=True)
    assert summary_idxs_from_args(per_teacher).tolist() == [0, 2]
    shared = Namespace(teachers=teachers, cls_token_per_teacher=False)
    assert summary_idxs_from_args(shared).tolist() == [0]
    assert summary_idxs_from_args(Namespace(teachers=teachers)).tolist() == [0, 2]  # per-teacher is the default


def test_hubconf_uses_the_shared_rule(tmp_path, monkeypatch):
    teachers = [dict(GENERIC, name='a'), dict(GENERIC, name='b')]
    path = tiny_checkpoint(tmp_path / 'chk.pth.tar', teachers, cls_token_per_teacher=False)
    calls = []

    def rule(args):
        calls.append(args.teachers)
        return summary_idxs_from_args(args)

    monkeypatch.setattr(hubconf, 'summary_idxs_from_args', rule)
    assert hubconf.radio_model(path).summary_idxs.tolist() == [0]
    assert calls == [teachers]


def _mlp_config(with_summary=True, feature_version='v2'):
    cfg = {'feature': {'input_dim': EMBED_DIM, 'hidden_dim': 64, 'output_dim': 16, 'num_inner': 0,
                       'version': feature_version, 'upsample_factor': 1, 'upsample_rank': None},
           'head_idx': 0}
    if with_summary:
        cfg['summary'] = {'input_dim': EMBED_DIM, 'hidden_dim': 64, 'output_dim': 32, 'num_inner': 0, 'version': 'v2'}
    return cfg


def test_mlp_config_reads_per_head_versions():
    ada = GenericAdaptor(Namespace(mlp_version='v2'), None, None, _mlp_config(feature_version='attn_rope'))
    assert isinstance(ada.feat_mlp, AttnFDHeadRoPE)
    # Without a stored version, the checkpoint's mlp_version applies, as before.
    cfg = _mlp_config()
    del cfg['feature']['version'], cfg['summary']['version']
    ada = GenericAdaptor(Namespace(mlp_version='v2'), None, None, cfg)
    assert type(ada.feat_mlp).__name__ == 'MLP2' and type(ada.head_mlp).__name__ == 'MLP2'


def test_mlp_config_reads_the_summary_version():
    # The summary head's stored version comes before the checkpoint's mlp_version, as the feature head's does.
    cfg = _mlp_config()
    cfg['summary']['version'] = 'v1'
    ada = GenericAdaptor(Namespace(mlp_version='v2'), None, None, cfg)
    assert type(ada.head_mlp).__name__ == 'MLP' and type(ada.feat_mlp).__name__ == 'MLP2'


def test_mlp_config_without_summary():
    ada = GenericAdaptor(Namespace(mlp_version='v2'), None, None, _mlp_config(with_summary=False))
    assert ada.head_mlp is None
    out = ada(AdaptorInput(images=torch.zeros(1, 3, 32, 48), summary=torch.randn(1, EMBED_DIM),
                           features=torch.randn(1, 6, EMBED_DIM), feature_fmt='NLC', patch_size=16))
    assert out.summary is None and out.features.shape == (1, 6, 16)


def test_rope_tables_formula():
    rope = RoPE2D(16, base=10000.0, rope_fraction=0.75)  # quarter_dim 4: 3 RoPE frequencies, 1 NoPE
    expected = 1.0 / (10000.0 ** (torch.arange(0, 3, dtype=torch.float32) / 4))
    assert torch.equal(rope.inv_freq, torch.cat([expected, torch.zeros(1)]))
    assert rope.rope_mask.tolist() == [True, True, True, False] * 4
    assert (rope.num_rope_dims, rope.num_nope_dims) == (12, 4)


def test_rope_reset_buffers_restores_the_tables():
    rope = RoPE2D(12, rope_fraction=0.75)
    inv_freq, rope_mask = rope.inv_freq.clone(), rope.rope_mask.clone()
    rope.inv_freq.fill_(math.nan)
    rope.rope_mask.fill_(False)
    rope.reset_buffers()
    assert torch.equal(rope.inv_freq, inv_freq) and torch.equal(rope.rope_mask, rope_mask)
    assert rope.inv_freq.dtype == torch.float32


@pytest.fixture
def hf():
    """radio.hf_model, which imports transformers; the test is skipped without it."""
    pytest.importorskip('transformers')
    from radio import hf_model
    return hf_model


def _hf_model(hf, version='c-radio_v5-h', pos_embed_mode=None, args_mode='crop'):
    args = vars(tiny_args(teachers=[dict(GENERIC, name='t')], pos_embed_mode=args_mode))
    return hf.RADIOModel(hf.RADIOConfig(args, version=version, pos_embed_mode=pos_embed_mode)).eval()


@pytest.mark.parametrize('version,config_mode,expected', [
    ('c-radio_v5-h', None, 'crop'),         # the resource entry comes before the args' 'resize'
    ('c-radio_v5-h', 'resize', 'resize'),   # the config value comes first
    ('no-such-entry', None, 'resize'),      # no entry: the checkpoint args
])
def test_hf_pos_embed_mode_order(hf, version, config_mode, expected):
    model = _hf_model(hf, version, config_mode, args_mode='resize')
    assert model.model.patch_generator.pos_embed_mode == expected


def test_hf_forward_passes_feature_fmt_and_lists(hf):
    model = _hf_model(hf)
    with torch.no_grad():
        summary, feats = model(torch.rand(1, 3, 32, 48), feature_fmt='NCHW')
        assert feats.shape == (1, EMBED_DIM, 2, 3)
        summary, feats = model([torch.rand(3, 32, 48), torch.rand(3, 16, 32)])
    assert summary.shape[0] == 2 and [f.shape for f in feats] == [(6, EMBED_DIM), (2, EMBED_DIM)]


def test_hf_forward_passes_num_tokens(hf, monkeypatch):
    model = _hf_model(hf)
    calls = []
    forward_features = model.model.forward_features

    def spy(x, **kwargs):
        calls.append(kwargs)
        return forward_features(x)

    monkeypatch.setattr(model.model, 'forward_features', spy)
    with torch.no_grad():
        model(torch.rand(1, 3, 32, 48), num_tokens=4)
        model(torch.rand(1, 3, 32, 48))
        with pytest.raises(ValueError, match='not supported with list input'):
            model([torch.rand(3, 32, 48)], num_tokens=4)
    assert calls == [dict(num_tokens=4), dict()]


def test_bundle_has_no_absolute_radio_import(hf):
    from transformers.dynamic_module_utils import get_imports, get_relative_import_files
    hf_model = Path(hf.__file__)
    files = [str(hf_model)] + get_relative_import_files(str(hf_model))
    assert any(f.endswith('vision_transformer_navit.py') for f in files)
    for f in files:
        imports = set(get_imports(f))
        assert not imports & {'radio', 'hubconf', 'internal'}, (f, imports & {'radio', 'hubconf', 'internal'})
