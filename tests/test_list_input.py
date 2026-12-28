from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Block

import radio.enable_navit_support as navit_support
import radio.radio_model as radio_model_module
from radio.adaptor_generic import GenericAdaptor
from radio.adaptor_mlp import MLP2
from radio.input_conditioner import get_default_conditioner
from radio.radio_model import RADIOModel, create_model_from_args
from radio.vitdet import VitDetArgs, apply_vitdet_arch


def _args():
    return Namespace(
        model='vit_tiny_patch16_224', model_kwargs={'depth': 2}, pretrained=False, in_chans=None,
        input_size=None, num_classes=0, drop=0.0, drop_path=None, drop_block=None, gp='token',
        bn_momentum=None, bn_eps=None, torchscript=False, initial_checkpoint=None, model_norm=False,
        cpe_max_size=128, cls_token_per_teacher=False, register_multiple=None, cpe_num_registers=None,
        teachers=[{'name': 't', 'type': 'generic', 'use_summary': True}],
    )


def _model(with_adaptor=False, window_size=None):
    torch.manual_seed(0)
    adaptors = None
    if with_adaptor:
        state = {f'summary.{k}': v for k, v in MLP2(192, 64, 32).state_dict().items()}
        state.update({f'feature.{k}': v for k, v in MLP2(192, 64, 16).state_dict().items()})
        adaptors = {'a': GenericAdaptor(Namespace(mlp_version='v2'), None, state)}
    return RADIOModel(create_model_from_args(_args()), get_default_conditioner(), patch_size=None,
                      max_resolution=None, preferred_resolution=None,
                      summary_idxs=torch.tensor([0]), window_size=window_size, adaptors=adaptors).eval()


IMAGES = [torch.rand(3, 64, 96), torch.rand(3, 32, 32), torch.rand(3, 48, 64)]


def _per_image(model, fmt):
    return [model(img.unsqueeze(0), feature_fmt=fmt) for img in IMAGES]


@pytest.mark.parametrize('fmt', ['NLC', 'NCHW'])
def test_list_matches_per_image(fmt):
    model = _model()
    out = model(IMAGES, feature_fmt=fmt)
    ref = _per_image(model, fmt)
    torch.testing.assert_close(out.summary, torch.cat([r.summary for r in ref]))
    for got, r in zip(out.features, ref):
        torch.testing.assert_close(got, r.features[0])


def test_list_with_adaptor():
    model = _model(with_adaptor=True)
    out = model(IMAGES)
    ref = _per_image(model, 'NLC')
    assert set(out) == {'backbone', 'a'}
    torch.testing.assert_close(out['a'].summary, torch.cat([r['a'].summary for r in ref]))
    for got, r in zip(out['a'].features, ref):
        torch.testing.assert_close(got, r['a'].features[0])


def _ref_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale):
    cu = cu_seqlens_q.tolist()
    outs = []
    for s, e in zip(cu[:-1], cu[1:]):
        qi, ki, vi = (t[s:e].transpose(0, 1).float() for t in (q, k, v))
        o = F.scaled_dot_product_attention(qi, ki, vi, scale=softmax_scale)
        outs.append(o.transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0)


@pytest.mark.parametrize('with_adaptor', [False, True])
@pytest.mark.parametrize('fmt', ['NLC', 'NCHW'])
def test_packed_path_matches_per_image(monkeypatch, fmt, with_adaptor):
    calls = []

    def counted_varlen(*args, **kwargs):
        calls.append(1)
        return _ref_varlen(*args, **kwargs)

    monkeypatch.setattr(navit_support, 'flash_attn_varlen_func', counted_varlen)
    monkeypatch.setattr(radio_model_module, 'supports_packed_list',
                        lambda model, device: isinstance(model, navit_support._ListInputViTMixin))
    model = _model(with_adaptor=with_adaptor)
    assert isinstance(model.model, navit_support._ListInputViTMixin)
    out = model(IMAGES, feature_fmt=fmt)
    assert len(calls) == len(model.model.blocks)
    ref = _per_image(model, fmt)

    if with_adaptor:
        assert set(out) == {'backbone', 'a'}
        entries = [(out[k], [r[k] for r in ref]) for k in ('backbone', 'a')]
    else:
        entries = [(out, ref)]
    channel_dim = -1 if fmt == 'NLC' else 0
    for got, refs in entries:
        assert len(got.features) == len(refs)
        for g, r in zip(got.features, refs):
            assert g.shape == r.features[0].shape
            assert F.cosine_similarity(g, r.features[0], dim=channel_dim).min() > 0.999
        if refs[0].summary is None:
            assert got.summary is None
        else:
            assert F.cosine_similarity(got.summary, torch.cat([r.summary for r in refs]), dim=-1).min() > 0.999


@pytest.mark.parametrize('replace', [None, 'attn', 'block'])
def test_unpatched_last_block_runs_per_image(monkeypatch, replace):
    # A block or `block.attn` that enable_navit did not reclass (user-replaced attention, token
    # merging, RADSeg's last-block heads) cannot take `attn_info`, so list input must run per image.
    calls = []

    def counted_varlen(*args, **kwargs):
        calls.append(1)
        return _ref_varlen(*args, **kwargs)

    monkeypatch.setattr(navit_support, 'flash_attn_varlen_func', counted_varlen)
    monkeypatch.setattr(navit_support, 'is_flash_attn_available', lambda: True)
    # The real check; only the device it is given is CUDA.
    monkeypatch.setattr(radio_model_module, 'supports_packed_list',
                        lambda model, device: navit_support.supports_packed_list(model, torch.device('cuda')))
    model = _model()
    if replace == 'attn':
        model.model.blocks[-1].attn = Attention(192, num_heads=3, qkv_bias=True)
    elif replace == 'block':
        model.model.blocks[-1] = Block(192, num_heads=3, qkv_bias=True)
    model.eval()
    out = model(IMAGES)
    if replace is None:
        assert len(calls) == len(model.model.blocks)  # control: the fully patched model packs
        return
    assert calls == []
    ref = _per_image(model, 'NLC')
    torch.testing.assert_close(out.summary, torch.cat([r.summary for r in ref]), rtol=0, atol=0)
    for got, r in zip(out.features, ref):
        torch.testing.assert_close(got, r.features[0], rtol=0, atol=0)


def _patched_and_plain(monkeypatch):
    """The same weights with and without enable_navit's reclassing."""
    model = _model()
    with monkeypatch.context() as m:
        m.setattr(radio_model_module, 'enable_navit', lambda model: model)
        plain = _model()
    plain.load_state_dict(model.state_dict())
    assert isinstance(model.model.blocks[0], navit_support._ListInputBlockMixin)
    assert not isinstance(plain.model.blocks[0], navit_support._ListInputBlockMixin)
    return model, plain


def test_positional_attn_mask_matches_unpatched_block(monkeypatch):
    model, plain = _patched_and_plain(monkeypatch)
    x = torch.randn(2, 10, 192)
    mask = torch.zeros(2, 1, 10, 10)
    mask[..., 7:] = float('-inf')  # every query ignores the last 3 keys
    for blk, ref in [(model.model.blocks[0], plain.model.blocks[0]),
                     (model.model.blocks[0].attn, plain.model.blocks[0].attn)]:
        torch.testing.assert_close(blk(x, mask), ref(x, mask), rtol=0, atol=0)


@pytest.mark.parametrize('dtype,kernel_dtype', [
    (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16), (torch.float16, torch.float16),
], ids=['fp32', 'bf16', 'fp16'])
def test_packed_attention_keeps_half_dtypes(monkeypatch, dtype, kernel_dtype):
    seen = set()

    def recording_varlen(q, k, v, **kwargs):
        seen.add((q.dtype, k.dtype, v.dtype))
        return _ref_varlen(q, k, v, **kwargs)

    monkeypatch.setattr(navit_support, 'flash_attn_varlen_func', recording_varlen)
    model = _model().to(dtype)
    tokens = model.model.forward_features([img.to(dtype) for img in IMAGES])
    assert seen == {(kernel_dtype,) * 3}
    assert all(t.dtype == dtype for t in tokens)


def test_packed_forward_features_without_flash_attn_raises(monkeypatch):
    monkeypatch.setattr(navit_support, 'flash_attn_varlen_func', None)
    model = _model()
    with pytest.raises(RuntimeError, match='flash-attn') as e:
        model.model.forward_features(IMAGES)
    assert 'RADIOModel' in str(e.value)


def test_vitdet_list_matches_per_image(monkeypatch):
    # ViTDet's block hooks expect batched (B, N, C) tokens, so list input must run per image
    # even where packing is available.
    monkeypatch.setattr(navit_support, 'flash_attn_varlen_func', _ref_varlen)
    monkeypatch.setattr(radio_model_module, 'supports_packed_list', lambda model, device: True)
    model = _model(window_size=2)
    apply_vitdet_arch(model.model, VitDetArgs(2, model.num_summary_tokens, num_windowed=1, num_global=None))
    images = [torch.rand(3, 64, 96), torch.rand(3, 32, 32), torch.rand(3, 96, 64)]
    out = model(images)
    ref = [model(img.unsqueeze(0)) for img in images]
    torch.testing.assert_close(out.summary, torch.cat([r.summary for r in ref]), rtol=0, atol=0)
    for got, r in zip(out.features, ref):
        torch.testing.assert_close(got, r.features[0], rtol=0, atol=0)


def test_list_input_validation():
    model = _model()
    with pytest.raises(ValueError, match='item 1'):
        model([torch.rand(3, 32, 32), torch.rand(1, 3, 32, 32)])
    with pytest.raises(ValueError, match='Item 0'):
        model([torch.rand(3, 30, 32)])
    with pytest.raises(ValueError, match='at least one image'):
        model([])


def test_tensor_input_unchanged():
    model = _model()
    x = torch.rand(2, 3, 64, 64)
    out = model(x)
    assert out.features.shape == (2, 16, 192)


def test_tensor_path_matches_unpatched_model(monkeypatch):
    model = _model()
    monkeypatch.setattr(radio_model_module, 'enable_navit', lambda model: model)
    plain = _model()
    assert isinstance(model.model, navit_support._ListInputViTMixin)
    assert not isinstance(plain.model, navit_support._ListInputViTMixin)
    plain.load_state_dict(model.state_dict())

    x = torch.rand(2, 3, 64, 96)
    out, ref = model(x), plain(x)
    assert torch.equal(out.summary, ref.summary)
    assert torch.equal(out.features, ref.features)

    final, inter = model.forward_intermediates(x, indices=[0, 1], return_prefix_tokens=True)
    ref_final, ref_inter = plain.forward_intermediates(x, indices=[0, 1], return_prefix_tokens=True)
    assert torch.equal(final.summary, ref_final.summary)
    assert torch.equal(final.features, ref_final.features)
    assert len(inter) == len(ref_inter) == 2
    for a, b in zip(inter, ref_inter):
        assert torch.equal(a.summary, b.summary)
        assert torch.equal(a.features, b.features)
