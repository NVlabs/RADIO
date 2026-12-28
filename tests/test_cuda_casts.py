# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""Module casts on CUDA: a bf16 captioner (every task, segment=True, the CUDA-graph decoding step), the attn_rope head
and a RADIO model with it under `.half()` and `.to(torch.bfloat16)`. Skipped without CUDA."""
import copy
import warnings
from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

import radio.caption.captioner as captioner_module
from caption_fixtures import (TASK_CHECKS, segment_requests, stub_tokenizer, tiny_caption_decoder,
                              tiny_sam_adaptor, tiny_sam_decoder)
from radio import vision_transformer_navit as navit
from radio.adaptor_attn import AttnFDHeadRoPE
from radio.adaptor_generic import GenericAdaptor
from radio.caption import generation
from radio.caption.captioner import Person, RADIOCaptioner
from radio.vision_transformer_navit import RoPE2D
from radseg_fixtures import EMBED_DIM, tiny_radio

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')

CASTS = {'half': (lambda m: m.half(), torch.float16), 'bfloat16': (lambda m: m.to(torch.bfloat16), torch.bfloat16)}
TOK = stub_tokenizer()
H, W = 32, 64


def _captioner() -> RADIOCaptioner:
    return RADIOCaptioner(tiny_radio(), tiny_caption_decoder(), TOK, sam_adaptor=tiny_sam_adaptor(),
                          sam_decoder=tiny_sam_decoder()).eval()


def test_bf16_captioner_runs_every_task_with_cuda_graphs(monkeypatch):
    """`cap.to(torch.bfloat16)` on CUDA (bf16 autocast too): encode keeps the fp32 memory, and every task runs through
    `forward` with the documented result types. Decoding captures the single-token step as a CUDA graph (a failed
    capture warns, which raises here) and gives the eager decode's tokens."""
    failed_capture = 'caption decoding: CUDA graph capture failed'
    captures = []
    graphed_step = generation._GraphedStep

    def counting(*args, **kwargs):
        captures.append(1)
        return graphed_step(*args, **kwargs)

    monkeypatch.setattr(generation, '_GraphedStep', counting)
    cap = _captioner().cuda().to(torch.bfloat16)
    images = [torch.rand(3, 32, 64, device='cuda'), torch.rand(3, 48, 32, device='cuda')]
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message=failed_capture)
        contexts = cap.encode(images)
        assert all(c.memory.dtype == torch.float32 and c.memory.is_cuda for c in contexts)
        assert all(k.dtype == v.dtype == torch.bfloat16 for c in contexts for k, v in c.memory_kv)
        for task, args, well_typed in TASK_CHECKS:
            results = cap(images, task, max_new_tokens=12, **args)
            assert len(results) == 2 and all(well_typed(r) for r in results), (task, results)
        graphed = cap.run(contexts[0], 'caption', max_new_tokens=12)
    assert captures  # the CUDA-graph step ran
    cap.use_cuda_graph = False
    assert cap.run(contexts[0], 'caption', max_new_tokens=12) == graphed


@pytest.mark.parametrize('sam_decoder_dtype', [torch.bfloat16, torch.float32], ids=['sam_decoder_bf16',
                                                                                     'sam_decoder_fp32'])
def test_bf16_captioner_segments(monkeypatch, sam_decoder_dtype):
    """segment=True on CUDA, with the SAM decoder cast along or left fp32: (H, W) bool masks on the image's device,
    close to the float32 captioner's (IoU >= 0.9)."""
    answers = []
    monkeypatch.setattr(captioner_module, 'greedy_decode', lambda *args, **kwargs: list(answers.pop(0)))
    ref, cap = _captioner().cuda(), _captioner().cuda().to(torch.bfloat16)
    cap.sam_decoder.to(sam_decoder_dtype)
    image = torch.rand(1, 3, H, W, device='cuda', generator=torch.Generator('cuda').manual_seed(0))
    [ref_ctx], [ctx] = ref.encode(image), cap.encode(image)
    for task, args, answer in segment_requests():
        answers += [answer, answer]  # the same answer for both captioners
        want, got = ref.run(ref_ctx, task, segment=True, **args), cap.run(ctx, task, segment=True, **args)
        want, got = (r if isinstance(r, list) else [r] for r in (want, got))
        assert len(got) == len(want) > 0
        for g, w in zip(got, want):
            assert (g.box if isinstance(g, Person) else g.xyxy) == (w.box if isinstance(w, Person) else w.xyxy)
            assert g.mask.shape == (H, W) and g.mask.dtype == torch.bool and g.mask.device == image.device
            assert (g.mask & w.mask).sum() >= 0.9 * (g.mask | w.mask).sum() > 0
    assert ctx.sam_features.dtype == sam_decoder_dtype


def _close_per_token(got, want):
    cos = F.cosine_similarity(got.float(), want.float(), dim=-1)
    return got.shape == want.shape and float(cos.min()) >= 0.99


@pytest.mark.parametrize('cast', CASTS)
def test_attn_rope_head_after_module_casts(monkeypatch, cast):
    """The attn_rope head after `.half()` / `.to(torch.bfloat16)` on CUDA: float32 RoPE tables, flash-attn's fused
    rotary kernel where it is installed, and an output close to the float32 head's (cosine >= 0.99 per token)."""
    to, dtype = CASTS[cast]
    kernel, calls = navit._apply_rotary_emb_fused, []
    if navit._FUSED_ROTARY_AVAILABLE:
        monkeypatch.setattr(navit, '_apply_rotary_emb_fused', lambda *a, **k: calls.append(1) or kernel(*a, **k))
    torch.manual_seed(0)
    ref = AttnFDHeadRoPE(128, 256, 32, num_heads=4, init_values=1.0).cuda().eval()
    head = to(copy.deepcopy(ref))
    assert head.rope.inv_freq.dtype == torch.float32 and head.rope.inv_freq.is_cuda
    x = torch.randn(2, 12, 128, device='cuda')
    images = torch.zeros(2, 3, 48, 64, device='cuda')
    with torch.no_grad():
        want = ref(x, images=images, patch_size=16)
        calls.clear()
        got = head(x.to(dtype), images=images, patch_size=16)
    assert _close_per_token(got, want)
    assert bool(calls) == navit._FUSED_ROTARY_AVAILABLE  # the cast head's q and k went through the kernel


def _rope_radio():
    """tiny_radio with an attn_rope feature head under 'rope' (LayerScale 1, so its attention shows)."""
    torch.manual_seed(5)
    state = {f'feature.{k}': v for k, v in AttnFDHeadRoPE(EMBED_DIM, 64, 16, init_values=1.0).state_dict().items()}
    radio = tiny_radio()
    radio.adaptors['rope'] = GenericAdaptor(Namespace(mlp_version='v2', spatial_mlp_version='attn'), None, state)
    return radio.cuda().eval()


@pytest.mark.parametrize('cast', CASTS)
def test_radio_model_with_the_attn_rope_head_after_module_casts(cast):
    """A RADIO model with an attn_rope head after `.half()` / `.to(torch.bfloat16)` on CUDA, batched and as a list (the
    packed path where flash-attn is installed): float32 RoPE tables, outputs close to the float32 model's."""
    to, _ = CASTS[cast]
    ref, model = _rope_radio(), to(_rope_radio())
    assert all(m.inv_freq.dtype == torch.float32 for m in model.modules() if isinstance(m, RoPE2D))
    batch = torch.rand(2, 3, 32, 48, device='cuda')
    with torch.no_grad():
        for x in (batch, list(batch)):
            got, want = model(x), ref(x)
            for name in ('backbone', 'rope'):
                g, w = got[name].features, want[name].features
                for g_i, w_i in (zip(g, w) if isinstance(x, list) else [(g, w)]):
                    assert _close_per_token(g_i, w_i), (name, type(x))
