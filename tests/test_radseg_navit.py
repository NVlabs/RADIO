"""RADSeg on a NaViT backbone with RoPE-2D (the kind of backbone C-RADIOv5-B has, at tiny size).

The head reproduces RADIO's own features; the native passes of SCRA-c and SCRA-p are the last block's own attention and
block, RoPE included; NARADIO is rejected; the hub builds a NaViT checkpoint whose args carry `pretrained=True` and an
initial checkpoint; and a traced RADSeg pipeline (FindAnything's libtorch export) holds only the batched SDPA path.
"""
import io

import pytest
import torch

import hubconf
from radio.adaptor_registry import adaptor_registry
from radio.feature_normalizer import FeatureNormalizer
from radio.input_conditioner import get_default_conditioner
from radio.radio_model import RADIOModel, create_model_from_args
from radio.radseg import (RADSeg, ReplacedAttentionNaViTBlock, SCRANaViTAttention, SCRAPaperNaViTBlock, build_naradio,
                          build_scra, radseg_backbone, timm_vit_backbone, unmodified_last_block)
from radio import vision_transformer_navit
from radio.vision_transformer_navit import NaViT, NaViTBlock, NaViTMLP
from radseg_fixtures import EMBED_DIM, StubTextAdaptor, adaptor_state, stub_text_adaptor, tiny_args

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason='these NaViT tests run on CUDA')

TEACHERS = [{'name': 'siglip2', 'type': 'siglip2', 'model': 'siglip2-so400m', 'use_summary': True}]
HW = (48, 80)  # a 3 x 5 patch grid
GRID = (3, 5)


def navit_args(**overrides):
    """A NaViT backbone's args at tiny size (2 blocks of navit_tiny, 1 CLS + 4 registers, p-RoPE 0.75), with
    `pretrained=True` and an initial checkpoint, as a run's args can carry."""
    return tiny_args(model='navit_tiny',
                     model_kwargs=dict(depth=2, patch_size=16, num_cls_tokens=1, num_registers=4, rope_fraction=0.75),
                     cpe_max_size=None, cpe_num_registers=None, pretrained=True,
                     initial_checkpoint='/nonexistent/initial.pth.tar', **overrides)


def navit_radio(seed: int = 0, feature_normalizer: bool = True) -> RADIOModel:
    torch.manual_seed(seed)
    radio = RADIOModel(create_model_from_args(navit_args()), get_default_conditioner(), patch_size=None,
                       max_resolution=None, preferred_resolution=None, summary_idxs=torch.tensor([0]))
    if feature_normalizer:
        g = torch.Generator().manual_seed(seed + 5)
        normalizer = FeatureNormalizer(EMBED_DIM)
        with torch.no_grad():
            normalizer.mean.copy_(0.1 * torch.randn(EMBED_DIM, generator=g))
            normalizer.tx.copy_(torch.eye(EMBED_DIM) + 0.05 * torch.randn(EMBED_DIM, EMBED_DIM, generator=g))
        radio.feature_normalizer = normalizer
    return radio.cuda().eval()


def last_block_call(radio: RADIOModel, x: torch.Tensor):
    """The tokens and the keyword arguments (positions, attention info) that the NaViT's last block receives."""
    kept = []
    handle = radio.model.blocks[-1].register_forward_pre_hook(
        lambda block, args, kwargs: kept.append((args[0], kwargs)), with_kwargs=True)
    try:
        with torch.no_grad():
            radio(x)
    finally:
        handle.remove()
    return kept[0]


def test_navit_mlp_checkpoints_only_while_autograd_records(monkeypatch):
    mlp = NaViTMLP(8, 16, grad_checkpointing=True)
    calls = []
    real = vision_transformer_navit.checkpoint
    monkeypatch.setattr(vision_transformer_navit, 'checkpoint', lambda *a, **k: calls.append(1) or real(*a, **k))
    x = torch.randn(2, 3, 8)
    with torch.no_grad():
        inference = mlp(x)
    assert not calls
    training = mlp(x)
    assert calls and torch.equal(inference, training)


def test_navit_build_ignores_pretrained_and_initial_checkpoint():
    # The NaViT factory refuses pretrained=True; the initial checkpoint path does not exist.
    assert isinstance(create_model_from_args(navit_args()), NaViT)


@cuda_only
def test_backbone_checks():
    radio = navit_radio()
    assert radseg_backbone(radio) is radio.model
    assert isinstance(unmodified_last_block(radio), NaViTBlock)
    with pytest.raises(ValueError, match='timm ViT backbone'):
        timm_vit_backbone(radio)
    radio.model.vitdet_config = object()
    with pytest.raises(ValueError, match='vitdet_config'):
        radseg_backbone(radio)


@cuda_only
@pytest.mark.parametrize('hw', [(64, 64), HW])
def test_unmodified_head_reproduces_radio_features(hw):
    radio = navit_radio()
    x = torch.rand(2, 3, *hw, device='cuda')
    with torch.no_grad():
        before = radio(x, feature_fmt='NCHW')
        seg = RADSeg(radio, stub_text_adaptor().cuda(), modifier=None, aggregator=None)
        feats = seg.encode_image(x, aggregate=False)
        after = radio(x, feature_fmt='NCHW')
    assert torch.equal(feats, before.features)
    assert torch.equal(after.features, before.features) and torch.equal(after.summary, before.summary)


@cuda_only
def test_scra_p_native_pass_is_the_block():
    radio = navit_radio()
    tokens, kwargs = last_block_call(radio, torch.rand(2, 3, *HW, device='cuda'))
    block = radio.model.blocks[-1]
    mod = build_scra(block, 'p', tau=10.0)
    assert isinstance(mod, SCRAPaperNaViTBlock)
    with torch.no_grad():
        assert torch.equal(mod.native(tokens, **kwargs), block(tokens, **kwargs))
        out = mod(tokens, GRID, **kwargs)
    assert out.shape == tokens.shape and torch.isfinite(out).all()


@cuda_only
def test_scra_c_native_pass_is_the_block_attention_with_rope():
    radio = navit_radio()
    tokens, kwargs = last_block_call(radio, torch.rand(2, 3, *HW, device='cuda'))
    block = radio.model.blocks[-1]
    mod = build_scra(block, 'c', tau=10.0)
    assert isinstance(mod, ReplacedAttentionNaViTBlock) and isinstance(mod.attn, SCRANaViTAttention)
    with torch.no_grad():
        h = block.norm_attn_pre(tokens)
        native = mod.attn.native(h, kwargs['position_ids'], kwargs['attn_info'])
        assert torch.equal(native, block.attn(h, **kwargs))
        # RoPE is part of the native pass: without positions the attention output differs.
        assert not torch.allclose(native, mod.attn.native(h, None, dict()), atol=1e-4)
        out = mod(tokens, GRID, **kwargs)
    assert out.shape == tokens.shape and torch.isfinite(out).all()


@cuda_only
@pytest.mark.parametrize('modifier', ['scra_c', 'scra_p'])
def test_radseg_runs_scra_on_navit(modifier):
    radio = navit_radio()
    seg = RADSeg(radio, stub_text_adaptor().cuda(), modifier=modifier, modifier_kwargs=dict(tau=10.0), aggregator=None)
    x = torch.rand(2, 3, *HW, device='cuda')
    with torch.no_grad():
        feats = seg.encode_image(x, aggregate=False)
        plain = radio(x, feature_fmt='NCHW').features
    assert feats.shape == plain.shape and torch.isfinite(feats).all()
    assert not torch.allclose(feats, plain)


@cuda_only
def test_naradio_rejects_navit():
    radio = navit_radio()
    with pytest.raises(ValueError, match='naradio needs a timm Block'):
        build_naradio(radio.model.blocks[-1])
    with pytest.raises(ValueError, match='naradio needs a timm Block'):
        RADSeg(radio, stub_text_adaptor().cuda(), modifier='naradio', aggregator=None)


@pytest.fixture
def navit_checkpoint(tmp_path, monkeypatch):
    """A tiny NaViT training-style checkpoint with a siglip2 summary head; its args keep pretrained=True and the
    initial checkpoint."""
    for t in ('siglip2', 'open_clip'):
        monkeypatch.setitem(adaptor_registry._registry, t, StubTextAdaptor)
    torch.manual_seed(0)
    model = create_model_from_args(navit_args(teachers=TEACHERS))
    sd = {f'base_model.{k}': v for k, v in model.state_dict().items()}
    sd.update({f'input_conditioner.{k}': v for k, v in get_default_conditioner().state_dict().items()})
    for k, v in adaptor_state(seed=0, with_summary=True).items():
        kind, rest = k.split('.', 1)
        sd[f'_heads.0.{rest}' if kind == 'summary' else f'_feature_projections.0.{rest}'] = v
    path = tmp_path / 'navit.pth.tar'
    torch.save({'args': navit_args(teachers=TEACHERS), 'state_dict': sd}, path)
    return str(path)


@cuda_only
def test_hub_builds_navit_checkpoint(navit_checkpoint):
    radio = hubconf.radio_model(navit_checkpoint).cuda()
    assert isinstance(radio.model, NaViT)
    seg = hubconf.radseg_model(navit_checkpoint, modifier=None, aggregator=None).cuda()
    x = torch.rand(1, 3, *HW, device='cuda')
    with torch.no_grad():
        assert torch.equal(seg.encode_image(x, aggregate=False), radio(x, feature_fmt='NCHW').features)
    for preset, block_type in (('2d', ReplacedAttentionNaViTBlock), ('3d', SCRAPaperNaViTBlock)):
        model = hubconf.radseg_model(navit_checkpoint, preset=preset).cuda()
        assert isinstance(model.head.block, block_type)
        with torch.no_grad():
            out = model.segment(torch.rand(1, 3, *HW, device='cuda'), ['cat', 'dog'])
        assert out.probs.shape == (1, 2, *HW)


@cuda_only
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_traced_radseg_has_only_the_sdpa_path(dtype, monkeypatch):
    """FindAnything traces RADSeg for libtorch. On a (B, 3, H, W) tensor the NaViT runs its batched SDPA path, and
    RoPE takes its manual path while tracing (flash-attn's fused rotary kernel would be a Python op), so the graph
    holds neither. The traced module matches eager with the manual RoPE path on another input of that size, and eager
    with the fused kernel (when flash-attn is installed) to within its rounding."""
    radio = navit_radio()
    seg = RADSeg(radio, stub_text_adaptor().cuda(), modifier='scra_p', modifier_kwargs=dict(tau=10.0), aggregator=None)
    # While tracing, x.shape holds tensors; FindAnything's exporter wraps this method to take ints, and so does this test.
    nearest = radio.get_nearest_supported_resolution
    radio.get_nearest_supported_resolution = lambda h, w: nearest(int(h), int(w))

    class Pipe(torch.nn.Module):
        def __init__(self, seg):
            super().__init__()
            self.seg = seg

        def forward(self, x):
            return self.seg.align_language(self.seg.encode_image(x))

    pipe = Pipe(seg).to(dtype).eval()
    # The default NaViT checkpoints its MLPs (activation checkpointing), whose autograd Function a trace would record.
    assert any(m.grad_checkpointing for m in radio.model.modules() if isinstance(m, NaViTMLP))
    with torch.no_grad():
        traced = torch.jit.trace(pipe, (torch.rand(1, 3, *HW, device='cuda', dtype=dtype),), check_trace=False)
        kinds = {node.kind() for node in traced.inlined_graph.nodes()}
        assert 'prim::PythonOp' not in kinds and not any('flash' in k for k in kinds), sorted(kinds)
        assert 'aten::scaled_dot_product_attention' in kinds
        # What libtorch loads: torch.jit.save fails on a Python op.
        buffer = io.BytesIO()
        torch.jit.save(traced, buffer)
        buffer.seek(0)
        loaded = torch.jit.load(buffer)
        y = torch.rand(1, 3, *HW, device='cuda', dtype=dtype)
        out = loaded(y)
        fused = pipe(y)
        with monkeypatch.context() as m:
            m.setattr(vision_transformer_navit, '_FUSED_ROTARY_AVAILABLE', False)
            manual = pipe(y)
    torch.testing.assert_close(out, manual)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(2), fused.float().flatten(2), dim=1)
    assert cos.min() > 0.999
