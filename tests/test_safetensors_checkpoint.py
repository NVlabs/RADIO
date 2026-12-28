# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""Checkpoints stored as safetensors (`radio.safetensors_checkpoint`), and `hubconf` building models from them, from a
local path or a RESOURCE_MAP URL, the same as from the checkpoint's .pth.tar. Nothing is downloaded."""
import shutil
from argparse import Namespace

import pytest
import torch

import hubconf
from caption_fixtures import tiny_captioner_checkpoint
from radio.common import RESOURCE_MAP, RadioResource
from radio.radio_model import Resolution
from radio.safetensors_checkpoint import load_checkpoint, save_checkpoint
from radseg_fixtures import navit_overrides, tiny_checkpoint
from test_caption_hub import loads, transformers_found  # noqa: F401 -- fixtures: the stub tokenizer loads

TEACHERS = [{'name': 't', 'type': 'generic', 'use_summary': True}]


def bits(t: torch.Tensor) -> torch.Tensor:
    """A tensor's bytes, for bitwise comparisons (-0.0 and NaN included)."""
    return t.contiguous().reshape(-1).view(torch.uint8)


def same_state(a: dict, b: dict) -> bool:
    """The same keys in the same order, and every tensor with the same dtype, shape and bits."""
    return list(a) == list(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                      and torch.equal(bits(a[k]), bits(b[k])) for k in a)


def converted(pth: str, path) -> str:
    save_checkpoint(torch.load(pth, map_location='cpu', weights_only=False), str(path))
    return str(path)


def test_round_trip_keeps_the_tensors_their_order_the_args_and_the_other_entries(tmp_path):
    state = {
        'z.half': torch.tensor([1.5, -0.0, float('nan')], dtype=torch.float16),
        'a.transposed': torch.arange(6, dtype=torch.float32).reshape(2, 3).t(),  # not contiguous
        'm.bf16': torch.tensor([0.25], dtype=torch.bfloat16),
        'b.count': torch.tensor(7),
        'c.mask': torch.tensor([True, False]),
    }
    args = Namespace(dtype=torch.float32, input_size=(3, 224, 224), initial_checkpoint=None, navit=True,
                     rope_fraction=0.75, teachers=[{'name': 't', 'dims': [4, 8], 'pair': ('a', 1)}],
                     caption_decoder={'max_len': {'cap': 64}, 'token_ids': {'digits': [1, 2, 3]}},
                     **{'enable-cudnn-attention': False})
    path = tmp_path / 'chk.safetensors'
    save_checkpoint({'args': args, 'state_dict': state, 'arch': 'vit_tiny', 'version': 2}, str(path))

    got = load_checkpoint(str(path))

    assert set(got) == {'args', 'state_dict', 'arch', 'version'}
    assert list(got['state_dict']) == ['z.half', 'a.transposed', 'm.bf16', 'b.count', 'c.mask']
    assert same_state(got['state_dict'], state)
    assert got['state_dict']['a.transposed'].tolist() == [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]
    assert isinstance(got['args'], Namespace) and vars(got['args']) == vars(args)
    assert got['args'].dtype is torch.float32
    assert type(got['args'].input_size) is tuple and type(got['args'].teachers[0]['pair']) is tuple
    assert type(got['args'].teachers[0]['dims']) is list
    assert (got['arch'], got['version']) == ('vit_tiny', 2)


@pytest.mark.parametrize('entries, match', [
    (dict(state_dict={'w': torch.zeros(1), 'step': 3}), "state_dict entry 'step'"),
    (dict(state_dict_ema={'w': torch.zeros(1)}), 'state_dict_ema'),
    (dict(args=Namespace(max_len={1: 64})), 'max_len'),
    (dict(args=Namespace(hook=print)), 'hook'),
], ids=['non-tensor-in-the-state-dict', 'second-state-dict', 'int-dict-key', 'function'])
def test_content_the_file_cannot_hold_as_it_is_raises_before_writing(tmp_path, entries, match):
    chk = {'state_dict': {'w': torch.zeros(1)}, 'args': Namespace(), **entries}
    path = tmp_path / 'chk.safetensors'
    with pytest.raises((TypeError, ValueError), match=match):
        save_checkpoint(chk, str(path))
    assert not path.exists()


def outputs(model, x):
    with torch.no_grad():
        return model.eval()(x)


@pytest.mark.parametrize('overrides', [dict(pos_embed_mode='crop'),
                                       dict(navit=True, pos_embed_mode='crop', **navit_overrides())],
                         ids=['vit', 'navit'])
def test_radio_model_builds_the_same_model_from_a_local_safetensors_file(tmp_path, overrides):
    pth = tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS, **overrides)
    st = converted(pth, tmp_path / 'chk.safetensors')

    ref, ref_chk = hubconf.radio_model(version=pth, return_checkpoint=True)
    got, got_chk = hubconf.radio_model(version=st, return_checkpoint=True)

    assert same_state(got.state_dict(), ref.state_dict())
    assert vars(got_chk['args']) == vars(ref_chk['args'])
    # A 4x6 patch grid: 'crop' (from the args) and the default 'resize' give different features on the ViT.
    x = torch.rand(1, 3, 64, 96, generator=torch.Generator().manual_seed(0))
    (r_summary, r_features), (g_summary, g_features) = outputs(ref, x), outputs(got, x)
    assert torch.equal(g_summary, r_summary) and torch.equal(g_features, r_features)


def test_a_safetensors_url_is_downloaded_once_into_the_hub_cache(tmp_path, monkeypatch):
    pth = tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS)
    st = converted(pth, tmp_path / 'chk.safetensors')
    url = 'https://huggingface.co/nvidia/Tiny/resolve/main/tiny_half.safetensors?download=true'
    monkeypatch.setitem(RESOURCE_MAP, 'tiny', RadioResource(url, patch_size=16, max_resolution=2048,
                                                            preferred_resolution=Resolution(224, 224)))
    monkeypatch.setattr(torch.hub, '_hub_dir', str(tmp_path / 'hub'))
    downloads = []

    def download(source, destination, *args, **kwargs):
        downloads.append((source, destination))
        shutil.copyfile(st, destination)

    monkeypatch.setattr(hubconf, 'download_url_to_file', download)

    first = hubconf.radio_model('tiny')
    second = hubconf.radio_model('tiny')

    assert downloads == [(url, str(tmp_path / 'hub' / 'checkpoints' / 'tiny_half.safetensors'))]
    ref = hubconf.radio_model(version=pth)
    assert same_state(first.state_dict(), ref.state_dict()) and same_state(second.state_dict(), ref.state_dict())


def test_radio_captioner_builds_the_same_captioner_from_a_safetensors_file(tmp_path, loads):
    pth = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', segmentation=True)
    st = converted(pth, tmp_path / 'chk.safetensors')

    ref = hubconf.radio_captioner(pth, segmentation=True)
    got = hubconf.radio_captioner(st, segmentation=True)

    assert same_state(got.state_dict(), ref.state_dict())
    assert got.decoder.config == ref.decoder.config
