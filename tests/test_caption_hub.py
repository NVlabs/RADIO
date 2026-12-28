# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""hubconf.radio_captioner on tiny checkpoints, and the radio.caption exports. Nothing is downloaded:
`CaptionTokenizer.from_pretrained` returns the stub tokenizer."""
import importlib.machinery
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import hubconf
import radio.caption
from caption_fixtures import (STUB_TOKEN_IDS, real_tokenizer, stub_tokenizer, tiny_caption_decoder,
                              tiny_captioner_checkpoint, tiny_sam_decoder)
from radio.adaptor_generic import GenericAdaptor
from radio.caption import (DEFAULT_MAX_LEN, TOKENIZER_NAME, CaptionTokenizer, RADIOCaptioner, captioner, decoder,
                           generation, losses, parsers, tasks, tokenizer)
from radio.vit_patch_generator import ViTPatchGenerator
from radseg_fixtures import EMBED_DIM, fake_load_state_dict_from_url, navit_overrides


@pytest.fixture
def transformers_found(monkeypatch):
    """`radio_captioner`'s `transformers` check passes, also where transformers is not installed: these tests stub
    the tokenizer load. Every other name goes to `importlib.util.find_spec`."""
    find_spec = importlib.util.find_spec

    def found(name, *args, **kwargs):
        if name == 'transformers':
            return importlib.machinery.ModuleSpec(name, None)
        return find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, 'find_spec', found)


@pytest.fixture
def loads(monkeypatch, transformers_found):
    """The names `CaptionTokenizer.from_pretrained` is called with. It returns the stub tokenizer, and the
    `transformers` check passes (`transformers_found`)."""
    names = []

    def from_pretrained(cls, name=TOKENIZER_NAME, **kwargs):
        names.append(name)
        return stub_tokenizer()

    monkeypatch.setattr(CaptionTokenizer, 'from_pretrained', classmethod(from_pretrained))
    return names


def _edit(path, change):
    chk = torch.load(path, map_location='cpu', weights_only=False)
    change(chk)
    torch.save(chk, path)


def test_loads_the_decoder_without_segmentation(tmp_path, loads):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', segmentation=False)
    cap = hubconf.radio_captioner(path)
    assert isinstance(cap, RADIOCaptioner) and not cap.training and loads == [TOKENIZER_NAME]
    assert cap.sam_adaptor is None and cap.sam_decoder is None and len(cap.radio.adaptors) == 0
    torch.testing.assert_close(cap.decoder.state_dict(), tiny_caption_decoder().state_dict(), rtol=0, atol=0)
    assert cap.decoder.config.memory_dim == cap.radio.embed_dim
    assert cap.decoder.config.max_len == {**DEFAULT_MAX_LEN, 'cap': 64, 'kpt': 40}
    [text] = cap(torch.rand(1, 3, 32, 48), 'caption', max_new_tokens=4)
    assert isinstance(text, str)


def test_loads_the_sam_parts_with_segmentation(tmp_path, loads, monkeypatch):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar')
    cap = hubconf.radio_captioner(path, segmentation=True)
    assert isinstance(cap.sam_adaptor, GenericAdaptor) and cap.sam_adaptor.head_mlp is None
    assert len(cap.radio.adaptors) == 0  # the backbone pass does not run the sam head
    radio = hubconf.radio_model(path, adaptor_names=['sam'])
    torch.testing.assert_close(cap.sam_adaptor.state_dict(), radio.adaptors['sam'].state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(cap.sam_decoder.state_dict(), tiny_sam_decoder().state_dict(), rtol=0, atol=0)
    tok = cap.tokenizer
    row = tasks.detect_phrase_row(tok, 'cat', [(0.1, 0.2, 0.5, 0.6)])
    answer = row.ids[len(tasks.detect_phrase_prompt(tok, 'cat')):]
    monkeypatch.setattr(captioner, 'greedy_decode', lambda *args, **kwargs: list(answer))
    [[box]] = cap(torch.rand(1, 3, 32, 48), 'detect_phrase', segment=True, query='cat')
    assert box.mask.shape == (32, 48) and box.mask.dtype == torch.bool


def test_stored_token_ids_are_checked(tmp_path, loads):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', token_ids={**STUB_TOKEN_IDS, 'det_sep': 31150})
    with pytest.raises(ValueError, match='det_sep'):
        hubconf.radio_captioner(path)


def test_without_stored_ids_the_mistral_ids_apply(tmp_path, loads):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', token_ids=None)
    with pytest.raises(ValueError, match='det_sep'):  # the stub tokenizer does not have Mistral's ids
        hubconf.radio_captioner(path)
    assert loads == [TOKENIZER_NAME]


def test_without_stored_ids_the_mistral_tokenizer_passes(tmp_path, monkeypatch, transformers_found):
    tok = real_tokenizer()
    monkeypatch.setattr(CaptionTokenizer, 'from_pretrained', classmethod(lambda cls, name, **kwargs: tok))
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', token_ids=None)
    assert hubconf.radio_captioner(path).tokenizer is tok


def test_an_unknown_tokenizer_needs_stored_ids(tmp_path, loads):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', token_ids=None, tokenizer='acme/tokenizer')
    with pytest.raises(ValueError, match='acme/tokenizer'):
        hubconf.radio_captioner(path)
    assert loads == []


def _drop_decoder_weights(chk):
    chk['state_dict'] = {k: v for k, v in chk['state_dict'].items() if not k.startswith('caption_decoder.')}


def _drop_decoder_config(chk):
    del chk['args'].caption_decoder


def _drop_sam_teacher(chk):
    chk['args'].teachers = chk['args'].teachers[:1]


def _add_feature_normalizer(chk):
    chk['state_dict'].update({'_feature_normalizer.mean': torch.zeros(EMBED_DIM),
                              '_feature_normalizer.tx': torch.eye(EMBED_DIM)})


def _not_heterogeneous(chk):
    chk['args'].caption_decoder['heterogeneous_memory'] = False


@pytest.mark.parametrize('with_sam_decoder,change,match', [
    (True, _drop_decoder_weights, 'no caption decoder'),
    (True, _drop_decoder_config, 'no caption decoder'),
    (False, None, 'sam_decoder'),
    (True, _drop_sam_teacher, 'Known names'),
    (True, _add_feature_normalizer, 'normalizes'),
    (True, _not_heterogeneous, 'heterogeneous_memory'),
])
def test_missing_parts_raise_before_the_tokenizer_loads(tmp_path, loads, with_sam_decoder, change, match):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', segmentation=with_sam_decoder)
    if change is not None:
        _edit(path, change)
    with pytest.raises(ValueError, match=match):
        hubconf.radio_captioner(path, segmentation=True)
    assert loads == []


@pytest.mark.parametrize('kwargs,match', [
    (dict(adaptor_names=['sam']), 'does not accept'),
    (dict(neck_name='x'), 'does not accept'),
    (dict(vitdet_window_size=2), 'does not accept'),
    (dict(return_checkpoint=True), 'does not accept'),
    (dict(foo=1), 'Unknown keyword'),
    (dict(kwargs={}), 'Unknown keyword'),  # the name of radio_model's **kwargs is not a keyword
])
def test_invalid_keywords_raise_before_loading(tmp_path, loads, kwargs, match):
    with pytest.raises(ValueError, match=match):  # a missing file: the check runs before any load
        hubconf.radio_captioner(str(tmp_path / 'missing.pth.tar'), **kwargs)


def test_the_unknown_keyword_message_lists_only_the_keywords_passed_on(tmp_path, loads):
    with pytest.raises(ValueError, match='Unknown keyword') as info:
        hubconf.radio_captioner(str(tmp_path / 'missing.pth.tar'), foo=1)
    message = str(info.value)
    assert all(name in message for name in ('progress', 'use_ema', 'pos_embed_mode'))
    assert not any(name in message for name in ('version',) + hubconf._CAPTIONER_FORBIDDEN_RADIO_KWARGS)


def test_transformers_is_checked_before_any_load(tmp_path, loads, monkeypatch):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar')
    find_spec, torch_load, checkpoint_loads = importlib.util.find_spec, torch.load, []

    def without_transformers(name, *args, **kwargs):
        return None if name == 'transformers' else find_spec(name, *args, **kwargs)

    def load(*args, **kwargs):
        checkpoint_loads.append(args)
        return torch_load(*args, **kwargs)

    monkeypatch.setattr(importlib.util, 'find_spec', without_transformers)
    monkeypatch.setattr(torch, 'load', load)
    with pytest.raises(ImportError, match='transformers'):
        hubconf.radio_captioner(path)
    assert checkpoint_loads == [] and loads == []


def test_coord_bins_are_checked_before_the_tokenizer_loads(tmp_path, loads):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', coord_bins=1000)
    with pytest.raises(ValueError, match='coordinate bins'):
        hubconf.radio_captioner(path)
    assert loads == []


def test_use_ema_selects_the_decoder_weights(tmp_path, loads):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', ema=True)
    raw = tiny_caption_decoder().state_dict()
    for kwargs, offset in ((dict(), 1.0), (dict(use_ema=True), 1.0), (dict(use_ema=False), 0.0)):
        got = hubconf.radio_captioner(path, **kwargs).decoder.state_dict()
        torch.testing.assert_close(got, {k: v + offset for k, v in raw.items()}, rtol=0, atol=0)


@pytest.mark.parametrize('kwargs,mode', [
    (dict(), 'crop'),                           # the mode the caption decoder was trained and evaluated with
    (dict(pos_embed_mode='resize'), 'resize'),  # an explicit mode is used as given
    (dict(pos_embed_mode='crop'), 'crop'),
    (dict(pos_embed_mode=None), 'crop'),        # None means not given
], ids=['default', 'explicit_resize', 'explicit_crop', 'explicit_none'])
def test_pos_embed_mode_defaults_to_crop(tmp_path, loads, kwargs, mode):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', segmentation=False)
    radio = hubconf.radio_captioner(path, **kwargs).radio
    modes = [m.pos_embed_mode for m in radio.modules() if isinstance(m, ViTPatchGenerator)]
    assert modes == [mode]  # tiny_radio has one patch generator


def _pos_embed_warnings(recwarn):
    return [str(w.message) for w in recwarn if 'pos_embed_mode' in str(w.message)]


def test_crop_default_over_checkpoint_args_without_a_warning(tmp_path, loads, recwarn):
    # A ViT whose args say 'resize' still gets the caption decoder's 'crop', as C-RADIOv5-H does.
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', segmentation=False,
                                     checkpoint_args=dict(pos_embed_mode='resize'))
    radio = hubconf.radio_captioner(path).radio
    assert [m.pos_embed_mode for m in radio.modules() if isinstance(m, ViTPatchGenerator)] == ['crop']
    assert _pos_embed_warnings(recwarn) == []


def test_navit_gets_no_pos_embed_mode_and_no_warning(tmp_path, loads, recwarn):
    # C-RADIOv5-B's backbone has no position-embedding table: nothing to set, and nothing warns, also with the
    # `navit` flag and the 'crop' that evfm's export writes into its args.
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', segmentation=False,
                                     checkpoint_args=dict(navit=True, pos_embed_mode='crop', **navit_overrides()))
    cap = hubconf.radio_captioner(path)
    assert type(cap.radio.model).__name__ == 'NaViT'
    assert not [m for m in cap.radio.modules() if isinstance(m, ViTPatchGenerator)]
    assert _pos_embed_warnings(recwarn) == []


def test_memory_registers_reaches_the_captioner(tmp_path, loads):
    # A decoder trained with `memory_registers` (its memory: the backbone's register tokens, then the patch tokens).
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar', segmentation=False, memory_registers=True,
                                     checkpoint_args=navit_overrides())
    cap = hubconf.radio_captioner(path)
    assert cap.decoder.config.memory_registers is True
    [ctx] = cap.encode(torch.rand(1, 3, 32, 48))
    assert ctx.registers.shape == (4, EMBED_DIM) and ctx.memory.shape == (6, EMBED_DIM)
    plain = hubconf.radio_captioner(tiny_captioner_checkpoint(tmp_path / 'plain.pth.tar', segmentation=False,
                                                              checkpoint_args=navit_overrides()))
    assert plain.decoder.config.memory_registers is False


def test_the_package_exports_every_public_name():
    missing = object()  # not None: a public name whose value is None must still be exported
    for module in (tokenizer, tasks, parsers, decoder, generation, losses, captioner):
        for name, value in vars(module).items():
            if name.startswith('_') or isinstance(value, types.ModuleType):
                continue
            if getattr(value, '__module__', module.__name__) != module.__name__:
                continue  # imported from another module
            assert getattr(radio.caption, name, missing) is value, f'radio.caption does not export {name}'


def test_hubconf_imports_no_new_dependencies():
    assert hubconf.dependencies == ['torch', 'timm', 'einops']
    code = 'import sys, hubconf; print(sorted({"transformers", "segment_anything"} & set(sys.modules)))'
    out = subprocess.run([sys.executable, '-c', code], cwd=Path(hubconf.__file__).parent, capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == '[]'


def test_default_version_is_v5(tmp_path, loads, monkeypatch):
    path = tiny_captioner_checkpoint(tmp_path / 'chk.pth.tar')
    urls = fake_load_state_dict_from_url(monkeypatch, path)
    cap = hubconf.radio_captioner()
    assert urls == [hubconf.RESOURCE_MAP['c-radio_v5-h'].url]
    modes = [m.pos_embed_mode for m in cap.radio.modules() if isinstance(m, ViTPatchGenerator)]
    assert modes == ['crop']  # the tiny backbone has one patch generator
