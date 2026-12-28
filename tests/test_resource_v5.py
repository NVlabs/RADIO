# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""The c-radio_v5-h and c-radio_v5-b resource entries and the default version, on tiny checkpoints. Nothing is
downloaded: hubconf's downloads are replaced (`fake_load_state_dict_from_url`)."""
import pytest

import hubconf
from radio.common import DEFAULT_VERSION, RESOURCE_MAP
from radseg_fixtures import fake_load_state_dict_from_url, navit_overrides, tiny_checkpoint

TEACHERS = [{'name': 't', 'type': 'generic', 'use_summary': True}]
V5_URL = 'https://huggingface.co/nvidia/C-RADIOv5-H/resolve/main/c-radio_v5-h_half.safetensors?download=true'
V5B_URL = 'https://huggingface.co/nvidia/C-RADIOv5-B/resolve/main/c-radio_v5-b_half.safetensors?download=true'


@pytest.fixture
def fetched(tmp_path, monkeypatch):
    """`hubconf.load_state_dict_from_url` returns a tiny checkpoint whose args say pos_embed_mode='resize'. The returned
    list holds the requested URLs."""
    path = tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS, pos_embed_mode='resize')
    return fake_load_state_dict_from_url(monkeypatch, path)


def test_v5_entry_and_default_version():
    assert DEFAULT_VERSION == 'c-radio_v5-h'
    r = RESOURCE_MAP['c-radio_v5-h']
    assert r.url == V5_URL
    assert (r.patch_size, r.max_resolution, tuple(r.preferred_resolution)) == (16, 2192, (512, 512))
    assert r.pos_embed_mode == 'crop'
    assert r.vitdet_num_windowed is None and r.vitdet_num_global is None
    assert r.radseg_presets is None  # the shared RADSeg presets


def test_default_load_reads_the_v5_entry(fetched, capsys):
    model = hubconf.radio_model()
    assert fetched == [V5_URL]
    assert (model.patch_size, model.max_resolution, tuple(model.preferred_resolution)) == (16, 2192, (512, 512))
    # The entry's 'crop' comes before the checkpoint args' 'resize'.
    assert model.model.patch_generator.pos_embed_mode == 'crop'
    assert "pos_embed_mode='crop' (from resource)" in capsys.readouterr().out


def test_an_explicit_mode_comes_before_the_entry(fetched):
    model = hubconf.radio_model('c-radio_v5-h', pos_embed_mode='resize')
    assert model.model.patch_generator.pos_embed_mode == 'resize'


def test_vitdet_flag_is_checked_before_the_download(fetched):
    assert not RESOURCE_MAP['c-radio_v5-h'].supports_vitdet
    with pytest.raises(ValueError, match='vitdet_window_size is not supported for c-radio_v5-h'):
        hubconf.radio_model(vitdet_window_size=2)
    assert fetched == []


def test_v3_vitdet_check_comes_first(fetched):
    assert not RESOURCE_MAP['c-radio_v3-h'].supports_vitdet
    with pytest.raises(ValueError, match='vitdet_window_size is not supported for c-radio_v3-h'):
        hubconf.radio_model('c-radio_v3-h', vitdet_window_size=2)
    assert fetched == []


@pytest.fixture
def fetched_navit(tmp_path, monkeypatch):
    """`hubconf.load_state_dict_from_url` returns a tiny NaViT checkpoint whose args carry the `navit` flag and
    pos_embed_mode='crop', as evfm's export writes them for C-RADIOv5-B. The returned list holds the requested URLs."""
    path = tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS, navit=True, pos_embed_mode='crop', **navit_overrides())
    return fake_load_state_dict_from_url(monkeypatch, path)


def test_v5b_entry():
    r = RESOURCE_MAP['c-radio_v5-b']
    assert r.url == V5B_URL
    assert (r.patch_size, r.max_resolution, tuple(r.preferred_resolution)) == (16, 2048, (512, 512))
    assert not r.supports_vitdet and r.pos_embed_mode is None
    # RADSeg on the raw last-block features in '2d' and '3d': no SCRA, and no SCGA in '2d'.
    assert r.radseg_presets == {'2d': dict(modifier=None, aggregator=None), '3d': dict(modifier=None)}


def test_v5b_load_reads_its_entry_without_a_pos_embed_warning(fetched_navit, recwarn):
    model = hubconf.radio_model('c-radio_v5-b')
    assert fetched_navit == [V5B_URL]
    assert (model.patch_size, model.max_resolution, tuple(model.preferred_resolution)) == (16, 2048, (512, 512))
    # A NaViT has no position table: the mode in the checkpoint's args has nothing to apply to, and nobody asked for it.
    assert not [w for w in recwarn if 'pos_embed_mode' in str(w.message)]


def test_an_explicit_mode_on_a_navit_warns(fetched_navit):
    with pytest.warns(UserWarning, match=r"pos_embed_mode='crop' \(from argument\) was not applied"):
        hubconf.radio_model('c-radio_v5-b', pos_embed_mode='crop')


def test_v5b_vitdet_flag_is_checked_before_the_download(fetched_navit):
    with pytest.raises(ValueError, match='vitdet_window_size is not supported for c-radio_v5-b'):
        hubconf.radio_model('c-radio_v5-b', vitdet_window_size=2)
    assert fetched_navit == []
