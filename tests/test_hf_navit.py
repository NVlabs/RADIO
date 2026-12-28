# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""hf_hub on a tiny NaViT checkpoint shaped like the C-RADIOv5-B release file: a NaViT backbone with RoPE-2D and no
position table, the `navit` flag and `pos_embed_mode='crop'` that evfm's export writes, and three adaptors (a summary
head, an attn_rope feature head with RoPE keys, a feature-only head). The HF model equals torch.hub for tensor and list
inputs, also after save_pretrained and a trust_remote_code load through transformers. transformers >= 5 builds the
model on the meta device, so NaViT's non-persistent buffers get their values from `reset_non_persistent_buffers`.
CPU, no network."""
import importlib
import shutil
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip('transformers')

import hf_hub  # noqa: E402
import hubconf  # noqa: E402
import radio  # noqa: E402
from radio.adaptor_attn import AttnFDHeadRoPE  # noqa: E402
from radio.radio_model import create_model_from_args  # noqa: E402
from radio.vision_transformer_navit import NaViT, is_flash_attn_available  # noqa: E402
from radseg_fixtures import EMBED_DIM, navit_overrides, tiny_args, tiny_checkpoint  # noqa: E402

# A trust_remote_code load runs the bundle again as transformers_modules.*, so its timm models register again.
pytestmark = pytest.mark.filterwarnings('ignore:Overwriting .* in registry')

TEACHERS = [
    {'name': 'a', 'type': 'generic', 'use_summary': True},
    {'name': 'rope', 'type': 'generic', 'use_summary': True, 'spatial_mlp_version': 'attn'},
    {'name': 'feat', 'type': 'generic', 'use_summary': False},
]
ADAPTORS = ['a', 'rope', 'feat']
VERSION = 'c-radio_v5-b'
NAVIT_BUFFERS = ('prefix_pos', '_zero_int32', '_prefix_len_int32', '_cls_patch_order')


def _checkpoint(tmp_path):
    """tiny_checkpoint on the NaViT, with the 'rope' teacher's feature head replaced by an AttnFDHeadRoPE whose
    LayerScale is 1, and the args' `navit` flag and `pos_embed_mode='crop'`."""
    path = tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS, cls_token_per_teacher=False, **navit_overrides())
    chk = torch.load(path, map_location='cpu', weights_only=False)
    chk['args'].navit = True
    chk['args'].pos_embed_mode = 'crop'
    sd = chk['state_dict']
    for k in [k for k in sd if k.startswith('_feature_projections.1.')]:
        del sd[k]
    torch.manual_seed(5)
    head = AttnFDHeadRoPE(EMBED_DIM, 64, 16, init_values=1.0)
    sd.update({f'_feature_projections.1.{k}': v for k, v in head.state_dict().items()})
    torch.save(chk, path)
    return path


def _assert_equal(rows):
    assert rows and all(r['same_shape'] and r['max_abs'] < 1e-6 for r in rows), rows


def test_navit_reset_buffers_restores_the_constructor_values():
    navit = create_model_from_args(tiny_args(**navit_overrides()))
    assert isinstance(navit, NaViT) and navit.num_prefix_tokens == 5
    fresh = {name: getattr(navit, name).clone() for name in NAVIT_BUFFERS}
    for name in NAVIT_BUFFERS:
        getattr(navit, name).fill_(7)
    navit.reset_buffers()
    for name, value in fresh.items():
        buffer = getattr(navit, name)
        assert buffer.dtype == value.dtype and torch.equal(buffer, value), name


def test_hf_model_matches_hub(tmp_path):
    path = _checkpoint(tmp_path)
    model = hf_hub.build_hf_model(path, VERSION, ADAPTORS)
    assert isinstance(model.model, NaViT)
    _assert_equal(hf_hub.compare_with_hub(model, path, ADAPTORS, [(48, 80), (64, 64)], 'cpu'))


def test_round_trip_through_transformers(tmp_path):
    path = _checkpoint(tmp_path)
    model = hf_hub.build_hf_model(path, VERSION, ADAPTORS)
    out = tmp_path / 'hf'
    hf_hub.save_hf_model(model, str(out))
    config = transformers.AutoConfig.from_pretrained(str(out), trust_remote_code=True)
    config.adaptor_names = ADAPTORS
    loaded = transformers.AutoModel.from_pretrained(str(out), config=config, trust_remote_code=True).eval()
    assert type(loaded).__module__.startswith('transformers_modules')  # the bundle's classes, not radio's
    for name in NAVIT_BUFFERS:
        assert torch.equal(getattr(loaded.model, name), getattr(model.model, name)), name
    hub = hubconf.radio_model(version=path, adaptor_names=ADAPTORS).eval()
    x = torch.rand(2, 3, 48, 80)
    images = [torch.rand(3, 48, 80), torch.rand(3, 64, 32)]
    with torch.no_grad():
        _assert_equal(hf_hub.compare_outputs(loaded(x), hub(x)))
        _assert_equal(hf_hub.compare_outputs(loaded(images), hub(images)))


def _record_inputs(module, calls):
    """Record the type of every `forward_features` input of `module` in `calls`, then run it."""
    forward_features = module.forward_features

    def spy(x, *args, **kwargs):
        calls.append(type(x).__name__)
        return forward_features(x, *args, **kwargs)
    module.forward_features = spy


def test_list_input_asks_the_backbone_whether_it_packs(tmp_path):
    hub = hubconf.radio_model(version=_checkpoint(tmp_path), adaptor_names=ADAPTORS).eval()
    assert hub.model.supports_packed_list('cpu') is False  # the packed path needs CUDA and flash-attn
    asked, calls = [], []
    hub.model.supports_packed_list = lambda device: asked.append(device) or False
    _record_inputs(hub.model, calls)
    with torch.no_grad():
        hub([torch.rand(3, 48, 80), torch.rand(3, 64, 32)])
    assert asked == [torch.device('cpu')] and calls == ['Tensor', 'Tensor']  # asked once, then image by image


@pytest.mark.skipif(not (torch.cuda.is_available() and is_flash_attn_available()),
                    reason='the packed path needs CUDA and flash-attn')
def test_a_navit_from_another_copy_of_its_module_still_packs(tmp_path, monkeypatch):
    """A NaViT whose class comes from another copy of radio's code runs a list as one packed sequence, with the outputs
    of radio's own NaViT. An HF code bundle makes such a copy: in a process's first trust_remote_code load it
    re-registers `navit_*` with timm, and a torch.hub model built afterwards gets the bundle's class."""
    path = _checkpoint(tmp_path)
    ref = hubconf.radio_model(version=path, adaptor_names=ADAPTORS).cuda().eval()
    shutil.copytree(Path(radio.__file__).parent, tmp_path / 'radio_copy',
                    ignore=shutil.ignore_patterns('__pycache__'))
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module('radio_copy.vision_transformer_navit')  # its @register_model replaces navit_*
    other = hubconf.radio_model(version=path, adaptor_names=ADAPTORS).cuda().eval()
    assert type(other.model).__module__ == 'radio_copy.vision_transformer_navit'
    assert isinstance(ref.model, NaViT) and not isinstance(other.model, NaViT)
    calls = []
    _record_inputs(ref.model, calls)
    _record_inputs(other.model, calls)
    images = [torch.rand(3, 48, 80, device='cuda'), torch.rand(3, 64, 32, device='cuda')]
    with torch.no_grad():
        _assert_equal(hf_hub.compare_outputs(other(images), ref(images)))
    assert calls == ['list', 'list']  # one call per model, with the whole list
