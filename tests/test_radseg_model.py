import copy
import threading
from argparse import Namespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from radio.adaptor_generic import GenericAdaptor
from radio.radseg import RADSeg, encode_labels, resolve_preset, sliding_window
from radseg_fixtures import EMBED_DIM, adaptor_state, head_per_token, nontrivial_tail, stub_text_adaptor, tiny_radio
from radseg_reference import (GaussKernelAttn, SelfCorrelatingRecursiveAttn, compute_cos_sim, predict,
                              self_correlating_global_aggregation, single_inference, sliding_inference)

LABELS = ['cat', 'dog', 'sky', 'road']
_HOOK_DICTS = ('_forward_pre_hooks', '_forward_hooks', '_backward_pre_hooks', '_backward_hooks',
               '_state_dict_pre_hooks', '_state_dict_hooks', '_load_state_dict_pre_hooks',
               '_load_state_dict_post_hooks')


def _models(**radseg_kwargs):
    radio, lang = tiny_radio(), stub_text_adaptor()
    ref_radio, ref_lang = copy.deepcopy(radio), copy.deepcopy(lang)
    blk = ref_radio.model.blocks[-1]
    blk.attn = SelfCorrelatingRecursiveAttn(blk.attn, dim=192, scra_scaling=10)
    return RADSeg(radio, lang, **radseg_kwargs).eval(), ref_radio, ref_lang


def _reference_features(ref_radio, x, window=None):
    with torch.no_grad():
        single = lambda img: single_inference(ref_radio, img)
        feats = single(x) if window is None else sliding_inference(single, x, window[1], window[0])
        return self_correlating_global_aggregation(feats, 10.0)


def test_2d_pipeline_matches_reference():
    model, ref_radio, ref_lang = _models()
    x = torch.rand(1, 3, 50, 70)  # not multiples of the patch size: snapped to 48 x 64
    with torch.no_grad():
        out = model.segment(x, LABELS)
        feats = _reference_features(ref_radio, x)
        tokens = ref_lang.head_mlp(feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1]))
        text = encode_labels(ref_lang, LABELS)
        probs = compute_cos_sim(text, tokens, softmax=True).reshape(1, *feats.shape[-2:], len(LABELS)).permute(0, 3, 1, 2)
        exp_probs, exp_preds = predict(probs, (50, 70), 0.5)
    torch.testing.assert_close(out.probs, exp_probs, rtol=1e-4, atol=1e-5)
    assert torch.equal(out.preds, exp_preds[:, 0])
    assert out.probs.shape == (1, 4, 50, 70) and out.preds.shape == (1, 50, 70)


def test_sliding_window_matches_reference():
    model, ref_radio, ref_lang = _models()
    x = torch.rand(1, 3, 40, 72)
    with torch.no_grad():
        torch.testing.assert_close(sliding_window(model, x, 32, 16),
                                   head_per_token(ref_lang, _reference_features(ref_radio, x, (32, 16))),
                                   rtol=1e-5, atol=1e-5)


def test_sliding_window_before_the_language_head():
    # `align=False`: the stitched, aggregated features before the language head, which `align_language` aligns later.
    model, ref_radio, _ = _models()
    x = torch.rand(1, 3, 40, 72)
    with torch.no_grad():
        features = sliding_window(model, x, 32, 16, align=False)
        torch.testing.assert_close(features, _reference_features(ref_radio, x, (32, 16)), rtol=1e-5, atol=1e-5)
        assert torch.equal(model.align_language(features), sliding_window(model, x, 32, 16))


@pytest.mark.parametrize('sliding', [False, True])
def test_naradio_preset_matches_reference(sliding):
    # The 'naradio' preset with RayFronts' grid order against GaussKernelAttn, whose prior is built for the size
    # the backbone sees: the full frame (a 3x5 grid), or a 32 x 32 crop.
    radio, lang = tiny_radio(), stub_text_adaptor()
    ref_radio, ref_lang = copy.deepcopy(radio), copy.deepcopy(lang)
    model = RADSeg(radio, lang, **resolve_preset('naradio', modifier_kwargs={'legacy_grid_order': True})).eval()
    x = torch.rand(1, 3, 40, 72) if sliding else torch.rand(1, 3, 48, 80)
    blk = ref_radio.model.blocks[-1]
    blk.attn = GaussKernelAttn(blk.attn, (32, 32) if sliding else (48, 80), 7.0, 'cpu', dim=EMBED_DIM,
                               num_prefix_tokens=5)  # tiny_radio: 1 CLS token + 4 registers
    single = lambda img: single_inference(ref_radio, img)
    with torch.no_grad():
        if sliding:
            torch.testing.assert_close(sliding_window(model, x, 32, 16),
                                       head_per_token(ref_lang, sliding_inference(single, x, 16, 32)),
                                       rtol=1e-5, atol=1e-5)
        else:
            torch.testing.assert_close(model.encode_image(x), single(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('sliding', [False, True])
def test_batch_equals_per_image(sliding):
    # Review Focus 2: SCGA and the prompt denoising act per image, full frame and with the sliding window.
    model, _, _ = _models()
    torch.manual_seed(0)
    x = torch.rand(2, 3, 48, 64)
    x[1] = x[1].flip(-1) * 0.3
    if sliding:
        seg = lambda img: model.segment_features(sliding_window(model, img, 32, 16), LABELS, img.shape[-2:])
    else:
        seg = lambda img: model.segment(img, LABELS)
    with torch.no_grad():
        batch = seg(x)
        single = [seg(x[i:i + 1]) for i in range(2)]
    torch.testing.assert_close(batch.probs, torch.cat([s.probs for s in single]), rtol=1e-4, atol=1e-5)
    assert torch.equal(batch.preds, torch.cat([s.preds for s in single]))


def test_segment_features_on_sliding_window_output():
    # `segment_features` on the sliding-window features: RADSeg's prediction path on the reference sliding-window
    # features, at the input's size and at another `output_size`.
    model, ref_radio, ref_lang = _models()
    x = torch.rand(1, 3, 40, 72)
    with torch.no_grad():
        feats = sliding_window(model, x, 32, 16)
        out, large = model.segment_features(feats, LABELS, (40, 72)), model.segment_features(feats, LABELS, (80, 144))
        ref = _reference_features(ref_radio, x, (32, 16))
        tokens = ref_lang.head_mlp(ref.permute(0, 2, 3, 1).reshape(-1, ref.shape[1]))
        probs = compute_cos_sim(encode_labels(ref_lang, LABELS), tokens, softmax=True)
        probs = probs.reshape(1, *ref.shape[-2:], len(LABELS)).permute(0, 3, 1, 2)
        exp_probs, exp_preds = predict(probs, (40, 72), 0.5)
    torch.testing.assert_close(out.probs, exp_probs, rtol=1e-4, atol=1e-5)
    assert torch.equal(out.preds, exp_preds[:, 0])
    assert large.probs.shape == (1, 4, 80, 144) and large.preds.shape == (1, 80, 144)


def test_thresholds():
    model, _, _ = _models(prompt_denoising_thresh=0.0, ignore_thresh=1.01)
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        out = model.segment(x, LABELS)
        assert (out.preds == -1).all()
        torch.testing.assert_close(out.probs.sum(dim=1), torch.ones(1, 32, 32))
        model.prompt_denoising_thresh, model.ignore_thresh = 1.01, None
        out = model.segment(x, LABELS)
    assert (out.probs == 0).all() and (out.preds == 0).all()


def test_output_size_and_forward():
    model, _, _ = _models()
    x = torch.rand(2, 3, 33, 47)
    with torch.no_grad():
        out = model.segment(x, LABELS, output_size=(66, 94))
        feats = model(x, feature_fmt='NCHW')['radseg'].features
    assert out.probs.shape == (2, 4, 66, 94) and out.preds.shape == (2, 66, 94)
    assert feats.shape == (2, 32, 2, 3)  # snapped to 32 x 48


def test_forward_output():
    # The RADIO model's outputs in `feature_fmt`, plus 'radseg': the language-aligned features in fp32, as
    # (B, D, h, w) for 'NCHW' and flattened to (B, h*w, D) for 'NLC'.
    model, _, _ = _models()
    x = torch.rand(2, 3, 50, 70)  # snapped to 48 x 64: a 3x4 patch grid
    with torch.no_grad():
        nchw, nlc = model(x, feature_fmt='NCHW'), model(x)
        aligned = model.align_language(model.encode_image(x))
    for out in (nchw, nlc):
        assert set(out) == {'backbone', 'radseg'} and out['radseg'].summary is None
        assert out['radseg'].features.dtype == torch.float32
    assert aligned.shape == (2, 32, 3, 4) and torch.equal(nchw['radseg'].features, aligned)
    assert torch.equal(nlc['radseg'].features, aligned.flatten(2).transpose(1, 2))
    assert torch.equal(nlc['backbone'].features, nchw['backbone'].features.flatten(2).transpose(1, 2))
    assert torch.equal(nlc['backbone'].summary, nchw['backbone'].summary)
    with pytest.raises(ValueError, match='Unsupported feature_fmt'):  # RADIO's own error
        model(x, feature_fmt='NHWC')
    assert model._block_inputs == {}
    model.double()
    with torch.no_grad():
        out = model(x.double())
    assert out['backbone'].features.dtype == torch.float64 and out['radseg'].features.dtype == torch.float32


def test_radio_adaptors_appear_in_the_output():
    # RADSeg leaves `radio.adaptors` alone: the RADIO model's own adaptors, here the language adaptor itself, run and
    # appear in the output, and the RADSeg output does not depend on them.
    radio, lang = tiny_radio(), stub_text_adaptor()
    plain = RADSeg(copy.deepcopy(radio), copy.deepcopy(lang))
    radio.adaptors['siglip2'] = lang
    model = RADSeg(radio, lang)
    x = torch.rand(2, 3, 48, 64)
    with torch.no_grad():
        out, own = model(x), radio(x)
        assert set(out) == {'backbone', 'siglip2', 'radseg'} and model.radio.adaptors['siglip2'] is lang
        for k in ('backbone', 'siglip2'):
            assert all(torch.equal(a, b) for a, b in zip(out[k], own[k]))
        assert torch.equal(out['radseg'].features, plain(x)['radseg'].features)


def test_segment_takes_text_embeddings():
    model, _, _ = _models()
    x = torch.rand(2, 3, 48, 64)
    with torch.no_grad():
        from_labels = model.segment(x, LABELS)
        from_embeddings = model.segment(x, model.encode_labels(LABELS))
        from_prompts = model.segment(x, model.encode_prompts(['a cat on a sofa', 'the sky at night', 'a road']))
    # The tensor path re-normalizes the unit-norm embeddings, which moves probabilities by ~1e-6.
    torch.testing.assert_close(from_embeddings.probs, from_labels.probs, rtol=1e-5, atol=1e-5)
    assert torch.equal(from_embeddings.preds, from_labels.preds)
    assert from_prompts.probs.shape == (2, 3, 48, 64) and from_prompts.preds.shape == (2, 48, 64)


def test_segment_checks_text_embeddings():
    model, _, _ = _models()
    x = torch.rand(1, 3, 32, 32)
    with pytest.raises(ValueError, match=r'\(L, D\)'):
        model.segment(x, torch.rand(32))
    with pytest.raises(ValueError, match=r'\b16\b.*\b32\b'):  # D = 16; the language-aligned features have 32
        model.segment(x, torch.rand(4, 16))


def _hooks(module):
    """{(submodule name, hook dict name): hooks} for every hook dict in `module`'s tree that is not empty."""
    return {(name, kind): list(getattr(m, kind).values()) for name, m in module.named_modules()
            for kind in _HOOK_DICTS if getattr(m, kind, None)}


@pytest.mark.parametrize('preset', ['2d', '3d', 'naradio'])
def test_radio_model_is_unchanged(preset):
    # Building and running RADSeg leaves the RADIO model as built, apart from one forward pre-hook on the last
    # block, which `remove_hook()` removes.
    radio, lang = tiny_radio(), stub_text_adaptor()
    radio.adaptors['siglip2'] = lang
    modules, classes = list(radio.modules()), [type(m) for m in radio.modules()]
    keys, hooks, adaptors = list(radio.state_dict()), _hooks(radio), dict(radio.adaptors)
    x = torch.rand(1, 3, 48, 80)
    with torch.no_grad():
        expected = radio(x)['backbone'].features
        model = RADSeg(radio, lang, **resolve_preset(preset))
        model.segment(x, LABELS)
        assert torch.equal(radio(x)['backbone'].features, expected)
    assert list(radio.modules()) == modules and [type(m) for m in radio.modules()] == classes
    assert dict(radio.adaptors) == adaptors and list(radio.state_dict()) == keys
    assert not radio.model.patch_generator._forward_pre_hooks
    added = {k: v for k, v in _hooks(radio).items() if hooks.get(k) != v}
    assert added == {('model.blocks.1', '_forward_pre_hooks'): [model._keep_block_input]}
    model.remove_hook()
    assert _hooks(radio) == hooks
    with pytest.raises(RuntimeError, match='remove_hook'):
        model.encode_image(x)


@pytest.mark.parametrize('size', [(48, 80), (64, 32)])
def test_head_without_modifier_matches_radio(size):
    # The head repeats what the RADIO model does after the last block: the final norm, the prefix split and the
    # feature normalizer (the norm and the normalizer are not identities here). Without a modifier, its features
    # before aggregation are RADIO's own backbone features.
    radio, lang = nontrivial_tail(tiny_radio()), stub_text_adaptor()
    radio.adaptors['siglip2'] = lang
    model = RADSeg(radio, lang, modifier=None)
    x = torch.rand(2, 3, *size)
    with torch.no_grad():
        assert torch.equal(model.encode_image(x, aggregate=False), radio(x, feature_fmt='NCHW')['backbone'].features)


@pytest.mark.parametrize('modifier', [None, 'scra_c'])
def test_block_inputs_are_released(modifier):
    # The tokens entering the last block are kept only while RADSeg runs the RADIO model: not after a forward, not
    # after one that raises once the blocks ran, and not when the RADIO model runs on its own. With modifier=None,
    # the head runs the hooked block itself.
    model = RADSeg(tiny_radio(), stub_text_adaptor(), modifier=modifier)
    x = torch.rand(1, 3, 48, 80)
    seen = []

    def fail(block, args, out):
        seen.append({k: tuple(v.shape) for k, v in model._block_inputs.items()})
        raise ZeroDivisionError

    with torch.no_grad():
        model.encode_image(x)
        assert model._block_inputs == {}
        handle = model.radio.model.blocks[-1].register_forward_hook(fail)
        with pytest.raises(ZeroDivisionError):
            model.encode_image(x)
        handle.remove()
        assert seen == [{(x.device, threading.get_ident()): (1, 5 + 15, EMBED_DIM)}] and model._block_inputs == {}
        model.radio(x)
        assert model._block_inputs == {}


def test_threads_on_one_device_keep_their_own_tokens():
    # Two threads run one RADSeg on one device. Thread A is held inside the RADIO model, after the last block
    # received its tokens, while thread B runs a whole forward; then A finishes. Each gets its single-thread result.
    model = RADSeg(tiny_radio(), stub_text_adaptor())
    xa, xb = torch.rand(1, 3, 48, 80), torch.rand(1, 3, 64, 32)
    with torch.no_grad():
        expected = dict(a=model.encode_image(xa), b=model.encode_image(xb))
    a_inside, b_done, results = threading.Event(), threading.Event(), dict()

    def hold_a(block, args, out):
        if threading.current_thread().name == 'radseg-a':
            a_inside.set()
            assert b_done.wait(timeout=60)

    def run(name, x):
        try:
            with torch.no_grad():
                results[name] = model.encode_image(x)
        except Exception as e:  # reported by the asserts below
            results[name] = e

    handle = model.radio.model.blocks[-1].register_forward_hook(hold_a)
    thread_a = threading.Thread(target=run, args=('a', xa), name='radseg-a')
    thread_a.start()
    try:
        assert a_inside.wait(timeout=60)
        run('b', xb)
    finally:
        b_done.set()
        thread_a.join(timeout=60)
        handle.remove()
    assert all(torch.is_tensor(r) for r in results.values()), results
    assert torch.equal(results['a'], expected['a']) and torch.equal(results['b'], expected['b'])
    assert model._block_inputs == {}


def test_deepcopy_rebinds_the_hook():
    # The hook is a bound method of RADSeg: a deep copy's hook writes to the copy, and removing it leaves the
    # original's. With NARADIO, the copy also builds the prior for its own patch grid.
    radio = tiny_radio()
    ref = copy.deepcopy(radio)
    blk = ref.model.blocks[-1]
    blk.attn = GaussKernelAttn(blk.attn, (80, 48), 7.0, 'cpu', dim=EMBED_DIM, num_prefix_tokens=5, fix_gauss=True)
    model = RADSeg(radio, stub_text_adaptor(), **resolve_preset('naradio'))
    x = torch.rand(1, 3, 80, 48)  # a 5x3 grid: as many tokens as the 3x5 grid of the first call
    with torch.no_grad():
        model.encode_image(torch.rand(1, 3, 48, 80))
        copied = copy.deepcopy(model)
        hook, = copied.radio.model.blocks[-1]._forward_pre_hooks.values()
        assert hook.__self__ is copied
        torch.testing.assert_close(copied.encode_image(x), single_inference(ref, x), rtol=1e-5, atol=1e-5)
        copied.remove_hook()
        torch.testing.assert_close(model.encode_image(x), single_inference(ref, x), rtol=1e-5, atol=1e-5)
        with pytest.raises(RuntimeError, match='remove_hook'):
            copied.encode_image(x)


def test_two_radsegs_share_one_radio_model():
    # Two RADSeg instances with different modifiers on one RADIO model: each gives the outputs it gives alone, also
    # interleaved, and after one removes its hook the other still does.
    radio, langs = tiny_radio(), (stub_text_adaptor(seed=0), stub_text_adaptor(seed=1))
    configs = resolve_preset('2d'), resolve_preset('naradio')
    alone = [RADSeg(copy.deepcopy(radio), copy.deepcopy(lang), **cfg) for lang, cfg in zip(langs, configs)]
    shared = [RADSeg(radio, lang, **cfg) for lang, cfg in zip(langs, configs)]
    x = torch.rand(2, 3, 48, 80)

    def outputs(model):
        with torch.no_grad():
            out, seg = model(x, feature_fmt='NCHW'), model.segment(x, LABELS)
        return [t for v in out.values() for t in v if t is not None] + [seg.probs, seg.preds]

    def same(a, b):
        return len(a) == len(b) and all(torch.equal(u, v) for u, v in zip(a, b))

    expected = [outputs(m) for m in alone]
    assert not same(*expected)
    for _ in range(2):
        assert all(same(outputs(m), e) for m, e in zip(shared, expected))
    assert len(radio.model.blocks[-1]._forward_pre_hooks) == 2
    shared[1].remove_hook()
    assert len(radio.model.blocks[-1]._forward_pre_hooks) == 1 and same(outputs(shared[0]), expected[0])
    with pytest.raises(RuntimeError, match='remove_hook'):
        outputs(shared[1])


def test_state_dict_lists_the_shared_weights_twice():
    # The head holds the RADIO model's own modules: its keys repeat the last block's, and nothing is copied.
    radio, lang = tiny_radio(), stub_text_adaptor()
    model = RADSeg(radio, lang, modifier='scra_p', aggregator=None)
    head_keys = [k for k in model.state_dict() if k.startswith('head.')]
    assert head_keys == [f'head.block.{k}' for k in radio.model.blocks[-1].state_dict()]
    assert len(model.state_dict()) == len(radio.state_dict()) + len(lang.state_dict()) + len(head_keys)
    assert {id(p) for p in model.parameters()} == {id(p) for p in [*radio.parameters(), *lang.parameters()]}


@pytest.mark.parametrize('kwargs,exc,match,attn', [
    (dict(aggregator='scgaa'), ValueError, 'Unknown feature aggregator', None),
    (dict(modifier='scra_v3'), ValueError, 'Unknown last-block modifier', None),
    (dict(sliding_window=(32, 16)), TypeError, 'sliding_window', None),  # the `sliding_window` function's job
    (dict(templates='a photo of a {}.'), TypeError, 'templates', None),
    (dict(templates=()), ValueError, 'templates', None),
    (dict(templates=('a photo of a {}.', 'a photo')), ValueError, r'\{\}', None),
    # Raised by the modifier's builder, before the hook is registered.
    (dict(modifier_kwargs={'taux': 1.0}), TypeError, r"build_scra_c\(\).*'taux'", None),
    # A modifier is built only from a timm Block with a timm Attention.
    (dict(), ValueError, 'The last block is not a timm Block with a timm Attention', nn.Identity()),
])
def test_invalid_arguments_leave_radio_unchanged(kwargs, exc, match, attn):
    radio, lang = tiny_radio(), stub_text_adaptor()
    radio.adaptors['siglip2'] = lang
    original = radio.model.blocks[-1].attn
    if attn is not None:
        radio.model.blocks[-1].attn = attn
    with pytest.raises(exc, match=match):
        RADSeg(radio, lang, **kwargs)
    assert 'siglip2' in radio.adaptors and radio.adaptors['siglip2'] is lang
    assert radio.model.blocks[-1].attn is (original if attn is None else attn)
    assert not radio.model.blocks[-1]._forward_pre_hooks
    radio.model.blocks[-1].attn = original
    RADSeg(radio, lang)


def test_sliding_window_checks_its_arguments():
    model, _, _ = _models()
    x = torch.rand(1, 3, 32, 32)
    for (crop, stride), match in (((16, 32), r'\(crop, stride\)'), ((30, 16), 'multiples of the patch size')):
        with pytest.raises(ValueError, match=match):
            sliding_window(model, x, crop, stride)
    with pytest.raises(ValueError, match='list input'):
        sliding_window(model, [x[0]], 32, 16)


def test_check_sliding_window():
    from radio.radseg import check_sliding_window
    assert check_sliding_window(None, 16) is None
    assert check_sliding_window([32, 16], 16) == (32, 16)
    with pytest.raises(ValueError, match='multiples of the patch size'):
        check_sliding_window((32, 8), 16)
    with pytest.raises(ValueError, match=r'\(crop, stride\)'):
        check_sliding_window((16, 0), 16)


def test_input_checks():
    model, _, _ = _models()
    with pytest.raises(ValueError, match='list input'):
        model.encode_image([torch.rand(3, 32, 32)])
    plain = GenericAdaptor(Namespace(mlp_version='v2'), None, adaptor_state())
    with pytest.raises(ValueError, match='encode text'):
        RADSeg(tiny_radio(), plain)


def test_text_and_segment_run_without_autograd():
    model, _, _ = _models()
    x = torch.rand(1, 3, 32, 32)
    # Gradients are enabled here: text encoding and `segment` must not record a graph; `encode_image` and
    # `forward` must.
    assert not model.encode_labels(LABELS).requires_grad
    assert not model.encode_prompts(['a cat']).requires_grad
    assert not model.segment(x, LABELS).probs.requires_grad
    assert not model.segment_features(model.align_language(model.encode_image(x)), LABELS, (32, 32)).probs.requires_grad
    assert model(x)['radseg'].features.requires_grad
    assert model.encode_image(x).requires_grad
    assert model.encode_image(x, aggregate=False).requires_grad
    assert sliding_window(model, x, 32, 16).requires_grad


def test_align_language_without_head_parameters():
    # An nn.DataParallel replica has no entries in `parameters()`; the head's dtype comes from a buffer.
    model, _, _ = _models()
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        expected = model(x)['radseg'].features
        model.lang_adaptor.head_mlp.parameters = lambda recurse=True: iter(())
        assert torch.equal(model(x)['radseg'].features, expected)
        model.to(torch.float64)
        assert model._head_dtype_anchor.dtype == torch.float64
        torch.testing.assert_close(model(x.double())['radseg'].features, expected, rtol=1e-4, atol=1e-5)
