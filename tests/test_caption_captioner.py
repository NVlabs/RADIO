# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""RADIOCaptioner on tiny CPU models."""
import pytest
import torch

import radio.caption.captioner as captioner_module
from caption_fixtures import (TASK_CHECKS, segment_requests, stub_tokenizer, tiny_caption_decoder, tiny_sam_adaptor,
                              tiny_sam_decoder)
from radio.caption import tasks
from radio.caption.captioner import Box, Detection, ImageContext, Person, RADIOCaptioner, RegionCaption
from radio.caption.decoder import DEFAULT_MAX_LEN
from radio.caption.generation import greedy_decode
from radio.caption.parsers import parse_text
from radio.caption.tasks import (
    MAX_NEW_TOKENS, TASK_MAX_LEN_KEY, caption_prompt, caption_row, detect_keypoints_prompt, detect_keypoints_row,
    detect_phrase_prompt, detect_phrase_row, detect_prompt, detect_row, ground_prompt, ground_row, keypoints_prompt,
    keypoints_row, region_caption_prompt, region_caption_row,
)
from radio.feature_normalizer import FeatureNormalizer
from radseg_fixtures import EMBED_DIM, navit_overrides, stub_text_adaptor, tiny_radio

H, W = 32, 64  # landscape: unit coordinates are pixels / 64 on both axes


def _captioner(decoder=None, **kwargs) -> RADIOCaptioner:
    """tiny_radio and the stub tokenizer with `decoder` (default `tiny_caption_decoder()`); `kwargs` go to
    RADIOCaptioner."""
    decoder = tiny_caption_decoder() if decoder is None else decoder
    return RADIOCaptioner(tiny_radio(), decoder, stub_tokenizer(), **kwargs).eval()


def _image(h=H, w=W, seed=0):
    return torch.rand(1, 3, h, w, generator=torch.Generator().manual_seed(seed))


# ---- encoding ------------------------------------------------------------------------------------------------

def test_encode_keeps_fp32_memory_and_its_kv_per_image():
    cap = _captioner()
    passes = []
    cap.radio.register_forward_hook(lambda *_: passes.append(1))
    images = [torch.rand(3, 32, 64), torch.rand(3, 48, 32)]  # 8 and 6 patch tokens
    contexts = cap.encode(images)
    assert passes == [1]  # one backbone pass for the list
    assert [(c.index, c.image_hw) for c in contexts] == [(0, (32, 64)), (1, (48, 32))]
    for ctx, image in zip(contexts, images):
        assert isinstance(ctx, ImageContext) and ctx.memory.dtype == torch.float32
        torch.testing.assert_close(ctx.memory, cap.radio(image[None]).features[0], rtol=0, atol=0)
        want = cap.decoder.memory_kv(ctx.memory[None])
        assert len(ctx.memory_kv) == len(want)
        for (k, v), (k_want, v_want) in zip(ctx.memory_kv, want):
            assert torch.equal(k, k_want) and torch.equal(v, v_want)
    passes.clear()
    assert [c.memory.shape for c in cap.encode(torch.rand(2, 3, 32, 64))] == [(8, EMBED_DIM)] * 2
    assert passes == [1]  # one backbone pass for the tensor batch


def test_encode_reads_the_backbone_output_when_other_adaptors_are_attached():
    cap = _captioner()
    images, batch = [torch.rand(3, 32, 64), torch.rand(3, 48, 32)], torch.rand(2, 3, 32, 64)
    plain = cap.encode(images) + cap.encode(batch)
    cap.radio.adaptors['siglip2'] = stub_text_adaptor()
    assert isinstance(cap.radio(batch), dict)  # the backbone pass now returns a dict
    for ctx, want in zip(cap.encode(images) + cap.encode(batch), plain):
        assert torch.equal(ctx.memory, want.memory)
        for (k, v), (k_want, v_want) in zip(ctx.memory_kv, want.memory_kv):
            assert torch.equal(k, k_want) and torch.equal(v, v_want)


def test_no_autocast_off_cuda():
    cap = _captioner()
    [plain] = cap.encode(_image())
    with torch.autocast('cpu', dtype=torch.bfloat16):  # the captioner disables it for the backbone and the K/V
        [ctx] = cap.encode(_image())
    torch.testing.assert_close(ctx.memory, plain.memory, rtol=0, atol=0)
    assert all(k.dtype == torch.float32 and v.dtype == torch.float32 for k, v in ctx.memory_kv)


def test_image_checks():
    cap = _captioner()
    passes = []
    cap.radio.register_forward_hook(lambda *_: passes.append(1))
    with pytest.raises(ValueError, match='Image 0 is 40x64'):
        cap.encode(torch.rand(1, 3, 40, 64))
    with pytest.raises(ValueError, match='Image 1 is 32x50'):
        cap.encode([torch.rand(3, 32, 32), torch.rand(3, 32, 50)])
    with pytest.raises(TypeError, match='list of'):
        cap.encode(torch.rand(3, 32, 32))  # one image still needs the batch dimension
    with pytest.raises(ValueError, match='no image'):
        cap.encode([])
    with pytest.raises(ValueError, match='channels'):
        cap.encode(torch.rand(1, 1, 32, 32))
    with pytest.raises(ValueError, match='Image 0 is 0x32'):
        cap.encode(torch.rand(1, 3, 0, 32))  # 0 is a multiple of the patch size, which RADIO's own check accepts
    assert passes == []


def test_constructor_and_backbone_checks():
    tok = stub_tokenizer()
    normalized = tiny_radio()
    normalized.feature_normalizer = FeatureNormalizer(EMBED_DIM)
    with pytest.raises(ValueError, match='normalizes'):
        RADIOCaptioner(normalized, tiny_caption_decoder(), tok)
    with pytest.raises(ValueError, match='memory tokens'):
        RADIOCaptioner(tiny_radio(), tiny_caption_decoder(memory_dim=48), tok)
    with pytest.raises(ValueError, match='coordinate bins'):
        RADIOCaptioner(tiny_radio(), tiny_caption_decoder(coord_bins=1000), tok)
    cap = _captioner()
    cap.radio.feature_normalizer = FeatureNormalizer(EMBED_DIM)  # replaced after construction
    with pytest.raises(ValueError, match='normalizes'):
        cap.encode(_image())


# ---- a decoder trained with `memory_registers` ---------------------------------------------------------------

NUM_CLS, NUM_REGS = 1, 4  # navit_overrides() and tiny_args()


def _navit_captioner(memory_registers=True) -> RADIOCaptioner:
    """The tiny C-RADIOv5-B-like NaViT (1 CLS token, 4 registers) with a decoder trained with or without
    `memory_registers`."""
    return RADIOCaptioner(tiny_radio(**navit_overrides()), tiny_caption_decoder(memory_registers=memory_registers),
                          stub_tokenizer()).eval()


def _cpe_captioner(memory_registers=True) -> RADIOCaptioner:
    """The tiny C-RADIOv5-H-like CPE ViT (1 CLS token, 4 registers), with a final LayerNorm (random parameters), and a
    decoder trained with or without `memory_registers`."""
    radio = tiny_radio()
    g = torch.Generator().manual_seed(3)
    radio.model.norm = torch.nn.LayerNorm(EMBED_DIM, eps=1e-6)
    with torch.no_grad():
        radio.model.norm.weight.copy_(1 + 0.3 * torch.randn(EMBED_DIM, generator=g))
        radio.model.norm.bias.copy_(0.2 * torch.randn(EMBED_DIM, generator=g))
    return RADIOCaptioner(radio, tiny_caption_decoder(memory_registers=memory_registers), stub_tokenizer()).eval()


def _final_outputs(cap: RADIOCaptioner) -> list:
    """A list that collects the backbone's final outputs (no matryoshka, no ViTDet): a NaViT's `norm_post`, a CPE
    ViT's `norm`."""
    outputs = []
    backbone = cap.radio.model
    final = backbone.norm_post if hasattr(backbone, 'norm_post') else backbone.norm
    final.register_forward_hook(lambda module, inputs, output: outputs.append(output))
    return outputs


_REGISTER_BACKBONES = pytest.mark.parametrize('make', [_navit_captioner, _cpe_captioner], ids=['navit', 'cpe_vit'])


@_REGISTER_BACKBONES
def test_encode_puts_the_register_tokens_ahead_of_the_patch_tokens(make):
    # evfm's Student._caption_memory: each image's memory is its register tokens, the rows of the final backbone
    # output after its CLS token, then its patch tokens. `memory` stays the patch tokens, which the SAM side reads.
    cap = make()
    outputs = _final_outputs(cap)
    contexts = cap.encode([torch.rand(3, 32, 64), torch.rand(3, 48, 32)])
    assert len(outputs) == 2  # off CUDA the list runs image by image
    for ctx, x in zip(contexts, outputs):
        registers, patches = x[0, NUM_CLS:NUM_CLS + NUM_REGS].float(), x[0, NUM_CLS + NUM_REGS:].float()
        assert torch.equal(ctx.registers, registers) and torch.equal(ctx.memory, patches)
        want = cap.decoder.memory_kv(torch.cat([registers, patches])[None])
        assert len(ctx.memory_kv) == len(want)
        for (k, v), (k_want, v_want) in zip(ctx.memory_kv, want):
            assert torch.equal(k, k_want) and torch.equal(v, v_want)
    outputs.clear()
    contexts = cap.encode(torch.rand(2, 3, 32, 64))
    [x] = outputs  # one batched pass
    for i, ctx in enumerate(contexts):
        assert torch.equal(ctx.registers, x[i, NUM_CLS:NUM_CLS + NUM_REGS].float())
    # The backbone records only during `encode`.
    assert cap.radio.model.record_register_tokens is False and cap.radio.model.recorded_register_tokens is None


@_REGISTER_BACKBONES
def test_without_memory_registers_the_memory_is_the_patch_tokens(make):
    cap = make(memory_registers=False)
    outputs = _final_outputs(cap)
    [ctx] = cap.encode(_image())
    [x] = outputs
    assert ctx.registers is None and torch.equal(ctx.memory, x[0, NUM_CLS + NUM_REGS:].float())
    for (k, v), (k_want, v_want) in zip(ctx.memory_kv, cap.decoder.memory_kv(ctx.memory[None])):
        assert torch.equal(k, k_want) and torch.equal(v, v_want)
    assert cap.radio.model.recorded_register_tokens is None


def test_recording_stops_when_the_backbone_pass_raises(monkeypatch):
    cap = _navit_captioner()
    navit = cap.radio.model

    def broken(*args, **kwargs):
        raise RuntimeError('broken backbone')

    monkeypatch.setattr(navit, 'forward', broken)
    with pytest.raises(RuntimeError, match='broken backbone'):
        cap.encode(_image())
    assert navit.record_register_tokens is False and navit.recorded_register_tokens is None


def test_cpe_vit_recording_stops_when_the_backbone_pass_raises(monkeypatch):
    cap = _cpe_captioner()
    vit = cap.radio.model

    def broken(*args, **kwargs):
        raise RuntimeError('broken backbone')

    monkeypatch.setattr(vit, 'forward_features', broken)
    with pytest.raises(RuntimeError, match='broken backbone'):
        cap.encode(_image())
    assert vit.record_register_tokens is False and vit.recorded_register_tokens is None


def test_memory_registers_needs_a_backbone_with_registers():
    tok = stub_tokenizer()
    RADIOCaptioner(tiny_radio(), tiny_caption_decoder(memory_registers=True), tok)  # a CPE ViT with 4 registers
    with pytest.raises(ValueError, match='register tokens'):
        RADIOCaptioner(tiny_radio(cpe_num_registers=None), tiny_caption_decoder(memory_registers=True), tok)
    no_registers = navit_overrides()
    no_registers['model_kwargs']['num_registers'] = 0
    with pytest.raises(ValueError, match='register tokens'):
        RADIOCaptioner(tiny_radio(**no_registers), tiny_caption_decoder(memory_registers=True), tok)


# ---- every task, with scripted answers -----------------------------------------------------------------------
# These tests replace the captioner's `greedy_decode` with answers built from the training-row builders, so every
# answer is known. The end-to-end tests run the tiny decoder.

TOK = stub_tokenizer()
NAN = float('nan')


def _unit(*bins):
    """Bin centres: unit coordinates that survive binning and parsing exactly."""
    return tuple((b + 0.5) / 500 for b in bins)


def _px(unit, image_hw=(H, W)):
    return pytest.approx(tuple(u * max(image_hw) for u in unit))


def _points(shift=0, absent=()):
    """19 unit points at bin centres; the points listed in `absent` are NaN."""
    points = torch.tensor([_unit(10 * i + shift, 20 * i + shift) for i in range(19)])
    points[list(absent)] = NAN
    return points


def _answer(row, prompt):
    """The ids the decoder generates after `prompt` to reproduce the training row."""
    assert row.ids[:len(prompt)] == prompt
    return row.ids[len(prompt):]


def _cut(answer, n):
    """`answer` up to `n` ids into its second item, without EOS: the token budget ran out mid-item."""
    return answer[:answer.index(TOK.det_sep_id) + 1 + n]


class _Script:
    """Stands in for the captioner's greedy_decode: records each call and returns the next scripted answer. Its
    options have no defaults, so a call that leaves one out raises TypeError."""

    def __init__(self):
        self.answers, self.calls = [], []

    def __call__(self, decoder, memory_kv, prompt_ids, max_new_tokens, *, limit, eos_id, use_cuda_graph):
        self.calls.append(dict(prompt=list(prompt_ids), max_new_tokens=max_new_tokens, limit=limit, eos_id=eos_id,
                               use_cuda_graph=use_cuda_graph))
        return list(self.answers.pop(0))


@pytest.fixture
def script(monkeypatch):
    s = _Script()
    monkeypatch.setattr(captioner_module, 'greedy_decode', s)
    return s


def _scripted(script, cap, task, answer, **args):
    """`task` on one H x W image, with `answer` as the decoder output -> (result, the decode call)."""
    script.answers.append(answer)
    [result] = cap(_image(), task, **args)
    return result, script.calls[-1]


def _check_call(call, cap, task, prompt, budget=None):
    budget = MAX_NEW_TOKENS[task] if budget is None else budget
    assert call['prompt'] == prompt
    assert call['max_new_tokens'] == budget and call['eos_id'] == TOK.eos_id
    assert call['limit'] == min(cap.decoder.config.max_len[TASK_MAX_LEN_KEY[task]], len(prompt) + budget)


def test_caption(script):
    cap = _captioner()
    text, call = _scripted(script, cap, 'caption', _answer(caption_row(TOK, 'A cat on a mat.'), caption_prompt(TOK)))
    assert text == 'A cat on a mat.'
    _check_call(call, cap, 'caption', caption_prompt(TOK))
    assert call['use_cuda_graph'] is True
    cap.use_cuda_graph = False
    text, call = _scripted(script, cap, 'caption', TOK.encode(' A cat'), max_new_tokens=6)  # the budget ran out
    assert text == 'A cat' and call['use_cuda_graph'] is False
    _check_call(call, cap, 'caption', caption_prompt(TOK), budget=6)


def test_ground(script):
    cap = _captioner()
    unit = _unit(10, 20, 300, 400)
    prompt = ground_prompt(TOK, 'the cat', 'Object')
    box, call = _scripted(script, cap, 'ground', _answer(ground_row(TOK, 'the cat', unit, 'Object'), prompt),
                          phrase='the cat', kind='Object')
    assert isinstance(box, Box) and box.xyxy == _px(unit)
    _check_call(call, cap, 'ground', prompt)
    box, _ = _scripted(script, cap, 'ground', TOK.encode(' 010 020') + [TOK.eos_id], phrase='the cat')
    assert box is None


def test_region_caption(script):
    cap = _captioner()
    box = (8.0, 4.0, 40.0, 30.0)
    unit = tasks.to_unit(box, (H, W))
    for kind, typed in (('Text', True), (None, False)):
        prompt = region_caption_prompt(TOK, unit, kind)
        answer = _answer(region_caption_row(TOK, unit, 'EXIT', 'Text', typed=typed), prompt)
        result, call = _scripted(script, cap, 'region_caption', answer, box=box, kind=kind)
        assert result == RegionCaption('EXIT', 'Text')  # untyped: the kind the answer states
        _check_call(call, cap, 'region_caption', prompt)
    result, _ = _scripted(script, cap, 'region_caption', TOK.encode(' EXIT') + [TOK.eos_id], box=box)
    assert result == RegionCaption('EXIT', None)
    result, _ = _scripted(script, cap, 'region_caption', TOK.encode(' Object : EXIT') + [TOK.eos_id], box=box,
                          kind='Text')
    assert result == RegionCaption('Object : EXIT', 'Text')  # a typed answer is the text alone
    for odd_box, bins in (((-10.0, 6.0, 80.0, 30.0), '000 046 499 234'),  # partly outside the image: clamped
                          ((40.0, 30.0, 8.0, 4.0), '312 234 062 031')):   # x0 > x1: not reordered
        _, call = _scripted(script, cap, 'region_caption', [TOK.eos_id], box=odd_box)
        assert call['prompt'] == [TOK.bos_id] + TOK.encode('GCap:') + TOK.encode(f'{bins} :')


def test_detect(script):
    cap = _captioner()
    items = [(_unit(1, 2, 30, 40), 'Object', 'a cat'), (_unit(100, 50, 200, 450), 'Text', 'EXIT')]
    dets, call = _scripted(script, cap, 'detect', _answer(detect_row(TOK, items), detect_prompt(TOK)))
    assert [(d.kind, d.phrase) for d in dets] == [('Object', 'a cat'), ('Text', 'EXIT')]
    for det, (unit, _, _) in zip(dets, items):
        assert isinstance(det, Detection) and det.box.xyxy == _px(unit)
    _check_call(call, cap, 'detect', detect_prompt(TOK))


def test_detect_phrase(script):
    cap = _captioner(tiny_caption_decoder(max_len={**DEFAULT_MAX_LEN, 'cdet': 30}))
    units = [_unit(5, 5, 50, 50), _unit(60, 70, 80, 90)]
    prompt = detect_phrase_prompt(TOK, 'cat', 'Object')
    boxes, call = _scripted(script, cap, 'detect_phrase', _answer(detect_phrase_row(TOK, 'cat', units, 'Object'),
                                                                  prompt), query='cat', kind='Object')
    assert [b.xyxy for b in boxes] == [_px(u) for u in units]
    _check_call(call, cap, 'detect_phrase', prompt)
    assert call['limit'] == 30  # the decoder's max_len['cdet'], below len(prompt) + 1024
    boxes, _ = _scripted(script, cap, 'detect_phrase', [TOK.eos_id], query='dog')  # no match: EOS alone
    assert boxes == []
    answer = _answer(detect_phrase_row(TOK, 'cat', units), detect_phrase_prompt(TOK, 'cat'))
    noisy = answer[:-1] + [TOK.det_noise_id, TOK.eos_id]  # box SEP box NOISE EOS
    boxes, _ = _scripted(script, cap, 'detect_phrase', noisy, query='cat')
    assert [b.xyxy for b in boxes] == [_px(units[0])]  # the item with the noise label is dropped


def test_keypoints(script):
    cap = _captioner()
    points = _points(absent=(3, 4))
    prompt = keypoints_prompt(TOK, 'the man')
    person, call = _scripted(script, cap, 'keypoints', _answer(keypoints_row(TOK, points, 'the man'), prompt),
                             query='the man')
    torch.testing.assert_close(person.points, points * max(H, W), equal_nan=True)
    present = person.points[[i for i in range(19) if i not in (3, 4)]]
    assert person.box == pytest.approx((*present.min(0).values.tolist(), *present.max(0).values.tolist()))
    _check_call(call, cap, 'keypoints', prompt)  # the limit is max_len['kpt'], 256
    person, call = _scripted(script, cap, 'keypoints', TOK.encode(' 010 020') + [TOK.eos_id])
    assert person is None
    _check_call(call, cap, 'keypoints', keypoints_prompt(TOK))
    two = _answer(detect_keypoints_row(TOK, [_points(), _points(shift=3)]), detect_keypoints_prompt(TOK))
    person, _ = _scripted(script, cap, 'keypoints', two)  # an answer with two persons: the first
    torch.testing.assert_close(person.points, _points() * max(H, W))


def test_detect_keypoints(script):
    cap = _captioner()
    persons = [_points(absent=(0,)), _points(shift=100)]  # two people, far apart: the default filter keeps both
    prompt = detect_keypoints_prompt(TOK)
    got, call = _scripted(script, cap, 'detect_keypoints', _answer(detect_keypoints_row(TOK, persons), prompt))
    assert len(got) == 2 and all(isinstance(p, Person) for p in got)
    for person, points in zip(got, persons):
        torch.testing.assert_close(person.points, points * max(H, W), equal_nan=True)
    _check_call(call, cap, 'detect_keypoints', prompt)


@pytest.mark.parametrize('query', [None, 'man'])
def test_detect_keypoints_drops_later_duplicates(script, query):
    # The second person repeats the first one bin over; the third is elsewhere.
    cap = _captioner()
    persons = [_points(), _points(shift=1), _points(shift=100)]
    prompt = detect_keypoints_prompt(TOK, query)
    answer = _answer(detect_keypoints_row(TOK, persons, query), prompt)
    args = {} if query is None else dict(query=query)
    got, _ = _scripted(script, cap, 'detect_keypoints', answer, dedup_oks=None, **args)
    assert len(got) == 3
    got, call = _scripted(script, cap, 'detect_keypoints', answer, dedup_oks=0.8, **args)
    assert len(got) == 2
    default, _ = _scripted(script, cap, 'detect_keypoints', answer, **args)  # tasks.DEDUP_OKS
    assert [p.points.tolist() for p in default] == [p.points.tolist() for p in got]
    torch.testing.assert_close(got[0].points, persons[0] * max(H, W))
    torch.testing.assert_close(got[1].points, persons[2] * max(H, W))
    _check_call(call, cap, 'detect_keypoints', prompt)


def test_dedup_oks_is_checked(script):
    cap = _captioner()
    with pytest.raises(TypeError, match='dedup_oks'):
        cap(_image(), 'keypoints', dedup_oks=0.8)  # one person: nothing to filter
    for bad in (0, 1.5, -0.1, float('nan'), 'high', True):
        with pytest.raises(ValueError, match='dedup_oks'):
            cap(_image(), 'detect_keypoints', dedup_oks=bad)
    assert script.calls == []  # the arguments are checked before the backbone runs


@pytest.mark.parametrize('make', [_captioner, _navit_captioner, _cpe_captioner],
                         ids=['vit', 'navit_memory_registers', 'cpe_vit_memory_registers'])
def test_every_task_end_to_end(make):
    cap = make()
    images = [torch.rand(3, 32, 64), torch.rand(3, 48, 32)]
    checks = [
        ('caption', {}, lambda r: isinstance(r, str)),
        ('ground', dict(phrase='the cat'), lambda r: r is None or isinstance(r, Box)),
        ('region_caption', dict(box=(4.0, 4.0, 20.0, 30.0)),
         lambda r: isinstance(r, RegionCaption) and isinstance(r.text, str)),
        ('detect', {}, lambda r: isinstance(r, list) and all(isinstance(d, Detection) for d in r)),
        ('detect_phrase', dict(query='cat'), lambda r: isinstance(r, list) and all(isinstance(b, Box) for b in r)),
        ('keypoints', dict(query='man'), lambda r: r is None or isinstance(r, Person)),
        ('detect_keypoints', {}, lambda r: isinstance(r, list) and all(isinstance(p, Person) for p in r)),
    ]
    for task, args, well_typed in checks:
        results = cap(images, task, max_new_tokens=12, **args)
        assert len(results) == 2 and all(well_typed(r) for r in results), (task, results)


def test_caption_equals_a_direct_decode_of_the_backbone_tokens():
    cap = _captioner()
    images = [torch.rand(3, 32, 64), torch.rand(3, 48, 32)]
    prompt = caption_prompt(TOK)
    texts = cap(images, 'caption', max_new_tokens=16)
    for text, image in zip(texts, images):
        memory = cap.radio(image[None]).features.float()
        ids = greedy_decode(cap.decoder, cap.decoder.memory_kv(memory), prompt, 16, limit=len(prompt) + 16,
                            eos_id=TOK.eos_id)
        assert text == parse_text(ids, TOK)
    with torch.autocast('cpu', dtype=torch.bfloat16):  # off CUDA the captioner decodes without autocast
        assert cap(images, 'caption', max_new_tokens=16) == texts


def test_encode_once_run_many(monkeypatch):
    cap = _captioner()
    shapes = []
    memory_kv = cap.decoder.memory_kv
    monkeypatch.setattr(cap.decoder, 'memory_kv', lambda mem: shapes.append(tuple(mem.shape)) or memory_kv(mem))
    [ctx] = cap.encode(_image())
    first = cap.run(ctx, 'caption', max_new_tokens=8)
    cap.run(ctx, 'detect', max_new_tokens=8)
    assert shapes == [(1, 8, EMBED_DIM)]
    assert cap.run(ctx, 'caption', max_new_tokens=8) == first  # decoding leaves the context unchanged
    with pytest.raises(TypeError, match='ImageContext'):
        cap.run(_image(), 'caption')


def test_sides_must_be_multiples_of_the_patch_size(script):
    cap = _captioner()
    passes = []
    cap.radio.register_forward_hook(lambda *_: passes.append(1))
    with pytest.raises(ValueError, match='Image 0 is 40x64'):
        cap(torch.rand(1, 3, 40, 64), 'caption')
    with pytest.raises(ValueError, match='Image 1 is 32x50'):
        cap([torch.rand(3, 32, 32), torch.rand(3, 32, 50)], 'detect')
    assert passes == [] and script.calls == []


def test_list_input_is_one_backbone_pass_with_per_image_coordinates(monkeypatch):
    cap = _captioner()
    passes, prompts, answers = [], [], {}
    cap.radio.register_forward_hook(lambda *_: passes.append(1))
    images = [torch.rand(3, 32, 64), torch.rand(3, 48, 32)]  # 8 and 6 patch tokens; max(H, W) 64 and 48
    sizes = {8: (32, 64), 6: (48, 32)}
    units = {8: _unit(10, 20, 300, 400), 6: _unit(30, 40, 200, 100)}
    points = {8: _points(), 6: _points(shift=3)}

    def decode(decoder, memory_kv, prompt_ids, max_new_tokens, **kwargs):
        prompts.append(list(prompt_ids))
        return answers[memory_kv[0][0].shape[2]]  # the answer for the image this memory came from

    monkeypatch.setattr(captioner_module, 'greedy_decode', decode)
    answers.update({n: _answer(ground_row(TOK, 'cat', u), ground_prompt(TOK, 'cat')) for n, u in units.items()})
    boxes = cap(images, 'ground', phrase='cat')
    answers.update({n: _answer(keypoints_row(TOK, p), keypoints_prompt(TOK)) for n, p in points.items()})
    persons = cap(images, 'keypoints')
    answers.update({n: [TOK.eos_id] for n in sizes})
    cap(images, 'region_caption', box=(16.0, 16.0, 32.0, 32.0))
    assert passes == [1, 1, 1]  # one backbone pass per call
    for n, box, person in zip((8, 6), boxes, persons):  # input order, each scaled by its own max(H, W)
        assert box.xyxy == _px(units[n], sizes[n])
        torch.testing.assert_close(person.points, points[n] * max(sizes[n]))
    # region_caption: the same pixel box, in each image's unit coordinates
    assert prompts[-2:] == [region_caption_prompt(TOK, tasks.to_unit((16.0, 16.0, 32.0, 32.0), sizes[n]))
                            for n in (8, 6)]


def test_a_budget_cut_keeps_the_complete_items(script):
    cap = _captioner()
    items = [(_unit(1, 2, 30, 40), 'Object', 'a cat'), (_unit(100, 50, 200, 450), 'Text', 'EXIT')]
    dets, _ = _scripted(script, cap, 'detect', _cut(_answer(detect_row(TOK, items), detect_prompt(TOK)), 5))
    assert [(d.box.xyxy, d.kind, d.phrase) for d in dets] == [(_px(items[0][0]), 'Object', 'a cat')]
    units = [_unit(5, 5, 50, 50), _unit(60, 70, 80, 90)]
    answer = _answer(detect_phrase_row(TOK, 'cat', units), detect_phrase_prompt(TOK, 'cat'))
    boxes, _ = _scripted(script, cap, 'detect_phrase', _cut(answer, 5), query='cat')
    assert [b.xyxy for b in boxes] == [_px(units[0])]
    persons = [_points(), _points(shift=3)]
    answer = _answer(detect_keypoints_row(TOK, persons), detect_keypoints_prompt(TOK))
    got, _ = _scripted(script, cap, 'detect_keypoints', _cut(answer, 20))
    assert len(got) == 1
    torch.testing.assert_close(got[0].points, persons[0] * max(H, W))


def test_queries_are_scrubbed_per_task(script):
    cap = _captioner()
    script.answers += [[TOK.eos_id]] * 4
    cap(_image(), 'keypoints', query='(left) man')
    cap(_image(), 'detect_keypoints', query=' (left)  man ')
    cap(_image(), 'detect_phrase', query='red\x1ecar')
    cap(_image(), 'ground', phrase=' the (left)\x1eman ')
    assert [c['prompt'] for c in script.calls] == [
        [TOK.bos_id] + TOK.encode('Kpt(left man):'),
        [TOK.bos_id] + TOK.encode('Kpt-Det(left man):'),
        [TOK.bos_id] + TOK.encode('CDet: red car :'),
        [TOK.bos_id] + TOK.encode('ARef:') + TOK.encode('the (left)\x1eman :'),  # stripped only
    ]


def test_results_holding_tensors_compare_by_identity():
    a, b = Person(_points()), Person(_points())  # equal points, two results
    persons = [a, b]
    assert a == a and a != b and b in persons and persons.index(b) == 1
    persons.remove(b)
    assert persons == [a]
    memory = torch.zeros(8, EMBED_DIM)
    c, d = ImageContext(0, (H, W), memory, []), ImageContext(0, (H, W), memory.clone(), [])
    assert c != d and d in [c, d]


def test_options_after_the_task_are_keyword_only(script):
    cap = _captioner()
    [ctx] = cap.encode(_image())
    script.answers += [[TOK.eos_id]] * 2  # a positional budget that was accepted would decode these
    with pytest.raises(TypeError, match='positional'):
        cap(_image(), 'caption', 5)
    with pytest.raises(TypeError, match='positional'):
        cap.run(ctx, 'caption', 5)
    assert script.calls == []


def test_a_prompt_that_fills_the_length_limit_raises(script):
    cap = _captioner()
    assert cap.decoder.config.max_len['kpt'] == 256 and len(keypoints_prompt(TOK, 'a' * 249)) == 256
    [ctx] = cap.encode(_image())
    script.answers.append([TOK.eos_id])
    with pytest.raises(ValueError, match='keypoints prompt is 256 tokens.*limit of 256'):
        cap.run(ctx, 'keypoints', query='a' * 249)
    assert script.calls == []
    assert cap.run(ctx, 'keypoints', query='a' * 248) is None  # a 255-token prompt leaves room for one token
    [call] = script.calls
    assert len(call['prompt']) == 255 and call['limit'] == 256


@pytest.mark.parametrize('task,kwargs,error,match', [
    ('describe', {}, ValueError, 'Unknown task'),
    ('ground', {}, TypeError, 'phrase'),
    ('region_caption', dict(kind='Text'), TypeError, 'box'),
    ('detect_phrase', {}, TypeError, 'query'),
    ('caption', dict(kind='Text'), TypeError, 'kind'),
    ('keypoints', dict(kind='Object'), TypeError, 'kind'),
    ('detect', dict(phrase='cat'), TypeError, 'phrase'),
    ('ground', dict(phrase='cat', kind='Thing'), ValueError, 'Unknown kind'),
    ('ground', dict(phrase='  '), ValueError, 'empty'),
    ('detect_phrase', dict(query=['cat']), TypeError, 'string'),
    ('region_caption', dict(box=(1.0, 2.0, 3.0)), ValueError, '4 values'),
    ('region_caption', dict(box=None), TypeError, 'box must be a sequence'),
    ('region_caption', dict(box='0 0 8 8'), TypeError, 'box must be a sequence'),
    ('region_caption', dict(box=(0.0, 0.0, None, 8.0)), TypeError, 'box must hold numbers'),
    ('region_caption', dict(box=('0', '0', '8', '8')), TypeError, 'box must hold numbers'),
    ('region_caption', dict(box=(1.0, NAN, 3.0, 4.0)), ValueError, 'box values must be finite'),
    ('region_caption', dict(box=(1.0, 2.0, float('inf'), 4.0)), ValueError, 'box values must be finite'),
    ('keypoints', dict(query='a' * 300), ValueError, 'keypoints prompt is 307 tokens.*limit of 256'),
    ('detect', dict(max_new_tokens=0), ValueError, 'max_new_tokens'),
])
def test_invalid_requests_raise_before_any_work(script, task, kwargs, error, match):
    cap = _captioner()
    passes = []
    cap.radio.register_forward_hook(lambda *_: passes.append(1))
    with pytest.raises(error, match=match):
        cap(_image(), task, **kwargs)
    assert passes == []
    [ctx] = cap.encode(_image())
    with pytest.raises(error, match=match):
        cap.run(ctx, task, **kwargs)
    assert script.calls == []


def test_dataparallel_replicas_raise_before_any_work():
    """nn.DataParallel cannot gather the results, which are Python objects, so forward raises on a replica (marked
    `_is_replica` by `_replicate_for_data_parallel`)."""
    cap = _captioner()
    passes = []
    cap.radio.register_forward_hook(lambda *_: passes.append(1))
    with pytest.raises(RuntimeError, match='one captioner per device.*use_cuda_graph=False'):
        cap._replicate_for_data_parallel()(_image(), 'caption')
    assert passes == []


# ---- segmentation --------------------------------------------------------------------------------------------

def _segmenting_captioner() -> RADIOCaptioner:
    return _captioner(sam_adaptor=tiny_sam_adaptor(), sam_decoder=tiny_sam_decoder())


def test_segment_masks_every_returned_box(script, monkeypatch):
    cap = _segmenting_captioner()
    embeds = []
    embed = cap.sam_decoder.embed
    monkeypatch.setattr(cap.sam_decoder, 'embed', lambda features: embeds.append(1) or embed(features))
    image = _image()
    [ctx] = cap.encode(image)
    units = [_unit(5, 5, 50, 50), _unit(60, 70, 300, 200)]
    script.answers += [_answer(detect_phrase_row(TOK, 'cat', units), detect_phrase_prompt(TOK, 'cat'))] * 2
    assert all(b.mask is None for b in cap.run(ctx, 'detect_phrase', query='cat'))  # no segment=True: no masks
    assert ctx.sam_features is None
    boxes = cap.run(ctx, 'detect_phrase', segment=True, query='cat')
    script.answers.append(_answer(detect_row(TOK, [(_unit(1, 2, 30, 40), 'Object', 'a cat')]), detect_prompt(TOK)))
    [det] = cap.run(ctx, 'detect', segment=True)
    assert len(embeds) == 1  # computed by the first run with a box, then reused
    # The embedding: the `sam` head on this image's backbone tokens (RADIO's NCHW layout, fp32), then the neck.
    radio = tiny_radio()
    radio.adaptors['sam'] = cap.sam_adaptor
    sam = tiny_sam_decoder()
    torch.testing.assert_close(ctx.sam_features, sam.embed(radio(image, feature_fmt='NCHW')['sam'].features))
    want, _ = sam.predict(ctx.sam_features, torch.tensor([b.xyxy for b in boxes + [det.box]]), (H, W))
    for b, m in zip(boxes + [det.box], want):
        assert b.mask.shape == (H, W) and b.mask.dtype == torch.bool and torch.equal(b.mask, m)


def test_person_masks_use_the_bounding_box_of_the_present_points(script):
    cap = _segmenting_captioner()
    [ctx] = cap.encode(_image())
    points = _points(absent=(0, 1))
    nobody = TOK.encode(tasks.format_points(torch.full((19, 2), NAN)))
    script.answers.append(nobody + [TOK.det_sep_id] + TOK.encode(tasks.format_points(points)) + [TOK.eos_id])
    absent, person = cap.run(ctx, 'detect_keypoints', segment=True)
    assert absent.box is None and absent.mask is None
    want, _ = cap.sam_decoder.predict(ctx.sam_features, torch.tensor([person.box]), (H, W))
    assert person.mask.dtype == torch.bool and torch.equal(person.mask, want[0])
    script.answers.append(TOK.encode(tasks.format_points(points)) + [TOK.eos_id])
    assert torch.equal(cap.run(ctx, 'keypoints', segment=True).mask, want[0])


def test_segment_needs_the_sam_decoder_and_a_task_with_boxes(script):
    plain, cap, passes = _captioner(), _segmenting_captioner(), []
    for captioner in (plain, cap):
        captioner.radio.register_forward_hook(lambda *_: passes.append(1))
    with pytest.raises(ValueError, match='SAM decoder'):
        plain(_image(), 'detect', segment=True)
    for task, args in (('caption', {}), ('region_caption', dict(box=(0, 0, 8, 8)))):
        with pytest.raises(ValueError, match='returns boxes'):
            cap(_image(), task, segment=True, **args)
    assert passes == [] and script.calls == []  # raised before the backbone pass


def test_the_sam_side_runs_in_fp32_under_a_callers_autocast(script):
    cap = _segmenting_captioner()
    answer = _answer(detect_phrase_row(TOK, 'cat', [_unit(5, 5, 50, 50)]), detect_phrase_prompt(TOK, 'cat'))
    script.answers += [answer, answer]
    [plain] = cap.encode(_image())
    cap.run(plain, 'detect_phrase', segment=True, query='cat')
    with torch.autocast('cpu', dtype=torch.bfloat16):
        [ctx] = cap.encode(_image())
        cap.run(ctx, 'detect_phrase', segment=True, query='cat')
    assert torch.equal(ctx.sam_features, plain.sam_features)
    with torch.no_grad():  # the plain run: the fp32 feature head on the memory tokens, then the neck
        p = cap.radio.patch_size
        features = cap.sam_adaptor.feat_mlp(plain.memory[None]).transpose(1, 2).reshape(1, -1, H // p, W // p)
        assert torch.equal(plain.sam_features, cap.sam_decoder.embed(features))


def test_sam_parts_go_together_and_leave_the_backbone_pass():
    radio, adaptor, other = tiny_radio(), tiny_sam_adaptor(), stub_text_adaptor()
    radio.adaptors['sam'] = adaptor
    radio.adaptors['siglip2'] = other
    with pytest.raises(ValueError, match='both'):
        RADIOCaptioner(radio, tiny_caption_decoder(), stub_tokenizer(), sam_adaptor=adaptor)
    with pytest.raises(ValueError, match='both'):
        RADIOCaptioner(radio, tiny_caption_decoder(), stub_tokenizer(), sam_decoder=tiny_sam_decoder())
    assert dict(radio.adaptors) == {'sam': adaptor, 'siglip2': other}  # a failed construction leaves radio unchanged
    cap = RADIOCaptioner(radio, tiny_caption_decoder(), stub_tokenizer(), sam_adaptor=adaptor,
                         sam_decoder=tiny_sam_decoder())
    assert dict(radio.adaptors) == {'siglip2': other} and cap.sam_adaptor is adaptor  # only the sam adaptor leaves


def test_a_broken_sam_adaptor_raises_before_radio_changes():
    radio, adaptor = tiny_radio(), tiny_sam_adaptor()
    radio.adaptors['sam'] = adaptor
    adaptor.feat_mlp = None
    with pytest.raises(AttributeError):
        RADIOCaptioner(radio, tiny_caption_decoder(), stub_tokenizer(), sam_adaptor=adaptor,
                       sam_decoder=tiny_sam_decoder())
    assert dict(radio.adaptors) == {'sam': adaptor}


def test_boxes_outside_the_image(script):
    cap = _segmenting_captioner()
    # region_caption: a box partly outside the 32x64 image, and one with x0 > x1. The bins clamp; nothing raises.
    script.answers += [[TOK.eos_id], [TOK.eos_id]]
    cap(_image(), 'region_caption', box=(-16.0, 8.0, 80.0, 40.0))
    cap(_image(), 'region_caption', box=(40.0, 8.0, 10.0, 20.0))
    assert [c['prompt'] for c in script.calls] == [
        [TOK.bos_id] + TOK.encode('GCap:') + TOK.encode('000 062 499 312 :'),
        [TOK.bos_id] + TOK.encode('GCap:') + TOK.encode('312 062 078 156 :'),
    ]
    # ground: a decoded box that extends below the image still gets an (H, W) mask
    unit = _unit(100, 100, 400, 400)
    box, _ = _scripted(script, cap, 'ground', _answer(ground_row(TOK, 'cat', unit), ground_prompt(TOK, 'cat')),
                       phrase='cat', segment=True)
    assert box.xyxy[1] < H < box.xyxy[3]
    assert box.mask.shape == (H, W) and box.mask.dtype == torch.bool


def test_boxes_compare_by_xyxy_not_mask():
    a = Box((1.0, 2.0, 3.0, 4.0), mask=torch.zeros(H, W, dtype=torch.bool))
    b = Box((1.0, 2.0, 3.0, 4.0), mask=torch.ones(H, W, dtype=torch.bool))
    assert a == b and b in [a] and [a].index(b) == 0
    assert a != Box((1.0, 2.0, 3.0, 5.0), mask=a.mask)
    assert Detection(a, 'Object', 'a cat') == Detection(b, 'Object', 'a cat')


def test_masks_stay_out_of_repr():
    mask = torch.ones(H, W, dtype=torch.bool)
    assert repr(Box((1.0, 2.0, 3.0, 4.0), mask=mask)) == 'Box(xyxy=(1.0, 2.0, 3.0, 4.0))'
    assert 'mask' not in repr(Person(_points(), mask=mask))


# ---- bf16 parameters -----------------------------------------------------------------------------------------
# `cap.to(torch.bfloat16)`. On CPU nothing autocasts, so every boundary between parts must match dtypes itself.

def test_a_bf16_captioner_encodes_and_runs_every_task():
    """`encode` keeps the fp32 memory and computes the K/V in bf16; every task runs through `forward` and `run` and
    returns the documented types."""
    cap = _captioner().to(torch.bfloat16)
    images = [torch.rand(3, 32, 64), torch.rand(3, 48, 32)]
    contexts = cap.encode(images)
    assert [c.image_hw for c in contexts] == [(32, 64), (48, 32)]
    assert all(c.memory.dtype == torch.float32 for c in contexts)
    assert all(k.dtype == v.dtype == torch.bfloat16 for c in contexts for k, v in c.memory_kv)
    for task, args, well_typed in TASK_CHECKS:
        results = cap(images, task, max_new_tokens=12, **args)
        assert len(results) == 2 and all(well_typed(r) for r in results), (task, results)
        assert well_typed(cap.run(contexts[1], task, max_new_tokens=12, **args)), task


def _masked(result):
    return result if isinstance(result, list) else [result]


@pytest.mark.parametrize('sam_decoder_dtype', [torch.bfloat16, torch.float32], ids=['sam_decoder_bf16',
                                                                                     'sam_decoder_fp32'])
def test_a_bf16_captioner_segments(script, sam_decoder_dtype):
    """segment=True with the SAM decoder cast along (as `cap.to` does) or left fp32: each SAM part runs in its own
    parameters' dtype. The image embedding stays close to the float32 captioner's (cosine >= 0.99 per position), and
    every Box and Person gets an (H, W) bool mask on the image's device, close to the float32 captioner's (IoU >=
    0.9)."""
    ref, cap = _segmenting_captioner(), _segmenting_captioner().to(torch.bfloat16)
    cap.sam_decoder.to(sam_decoder_dtype)
    image = _image()
    [ref_ctx], [ctx] = ref.encode(image), cap.encode(image)
    for task, args, answer in segment_requests():
        script.answers += [answer, answer]  # the same answer for both captioners
        want, got = ref.run(ref_ctx, task, segment=True, **args), cap.run(ctx, task, segment=True, **args)
        assert len(_masked(got)) == len(_masked(want)) > 0
        for g, w in zip(_masked(got), _masked(want)):
            assert (g.box if isinstance(g, Person) else g.xyxy) == (w.box if isinstance(w, Person) else w.xyxy)
            assert g.mask.shape == (H, W) and g.mask.dtype == torch.bool and g.mask.device == image.device
            assert (g.mask & w.mask).sum() >= 0.9 * (g.mask | w.mask).sum() > 0
    assert ctx.sam_features.dtype == sam_decoder_dtype
    cos = torch.nn.functional.cosine_similarity(ctx.sam_features.float(), ref_ctx.sam_features, dim=1)
    assert float(cos.min()) >= 0.99, cos
    script.answers.append(_answer(ground_row(TOK, 'cat', _unit(8, 8, 40, 60)), ground_prompt(TOK, 'cat')))
    [box] = cap(image, 'ground', segment=True, phrase='cat')  # forward: encode, then run
    assert box.mask.shape == (H, W) and box.mask.dtype == torch.bool


def test_a_context_encoded_before_a_bf16_cast_still_segments(script):
    """A context from the float32 captioner (fp32 K/V, no SAM embedding yet) runs, with segment=True, after
    `cap.to(torch.bfloat16)`."""
    cap = _segmenting_captioner()
    [ctx] = cap.encode(_image())
    cap.to(torch.bfloat16)
    for task, args, answer in segment_requests():
        script.answers.append(answer)
        for result in _masked(cap.run(ctx, task, segment=True, **args)):
            assert result.mask.shape == (H, W) and result.mask.dtype == torch.bool
    assert ctx.sam_features.dtype == torch.bfloat16
