# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""Register-token recording (`record_register_tokens`) on a CPE-enabled timm ViT (`enable_navit`), C-RADIOv5-H's
backbone, which a caption decoder trained with `memory_registers` reads: each image's register tokens are the rows of
the final output (after `norm`) that follow its CLS tokens, as on a NaViT (test_navit_register_tokens.py)."""
import pytest
import torch
from torch import nn

from radio.vision_transformer_navit import is_flash_attn_available
from radseg_fixtures import EMBED_DIM, tiny_radio

NUM_CLS, NUM_REGS = 1, 4  # tiny_args()


def _vit():
    """The tiny CPE ViT with a final LayerNorm (random parameters), and a list that collects the norm's outputs."""
    vit = tiny_radio().model
    g = torch.Generator().manual_seed(3)
    vit.norm = nn.LayerNorm(EMBED_DIM, eps=1e-6)
    with torch.no_grad():
        vit.norm.weight.copy_(1 + 0.3 * torch.randn(EMBED_DIM, generator=g))
        vit.norm.bias.copy_(0.2 * torch.randn(EMBED_DIM, generator=g))
    outputs = []
    vit.norm.register_forward_hook(lambda module, inputs, output: outputs.append(output))
    return vit, outputs


def test_off_by_default():
    vit, _ = _vit()
    assert vit.record_register_tokens is False and vit.recorded_register_tokens is None
    assert vit.num_register_tokens == NUM_REGS
    vit.forward_features(torch.rand(2, 3, 32, 48))
    assert vit.recorded_register_tokens is None


def test_a_batched_forward_records_the_rows_after_the_cls_tokens():
    vit, outputs = _vit()
    vit.record_register_tokens = True
    y = vit.forward_features(torch.rand(2, 3, 32, 48))
    [x] = outputs  # (2, 1 + 4 + 6, C)
    assert vit.recorded_register_tokens.shape == (2, NUM_REGS, EMBED_DIM)
    assert torch.equal(vit.recorded_register_tokens, x[:, NUM_CLS:NUM_CLS + NUM_REGS])
    assert torch.equal(y, x)


def test_recording_leaves_the_output_unchanged():
    vit, _ = _vit()
    x = torch.rand(2, 3, 32, 48)
    off = vit.forward_features(x)
    vit.record_register_tokens = True
    on = vit.forward_features(x)
    assert torch.equal(on, off)
    # The record is a copy: changing the output later does not change it.
    registers = vit.recorded_register_tokens.clone()
    on.zero_()
    assert torch.equal(vit.recorded_register_tokens, registers)


def test_forwards_append_in_order_while_recording():
    vit, outputs = _vit()
    vit.record_register_tokens = True
    vit.forward_features(torch.rand(1, 3, 32, 48))
    vit.forward_features(torch.rand(2, 3, 16, 32))
    want = torch.cat([x[:, NUM_CLS:NUM_CLS + NUM_REGS] for x in outputs])
    assert torch.equal(vit.recorded_register_tokens, want)


def test_a_list_that_radio_runs_image_by_image_is_recorded_in_order():
    # Off CUDA (or without flash-attn) RADIOModel runs a list image by image: one forward per image.
    radio = tiny_radio()
    radio.model.record_register_tokens = True
    images = [torch.rand(3, 32, 48), torch.rand(3, 48, 16), torch.rand(3, 16, 16)]
    radio(images)
    radio.model.record_register_tokens = False
    want = torch.cat([radio.model.forward_features(radio.input_conditioner(im)[None])[:, NUM_CLS:NUM_CLS + NUM_REGS]
                      for im in images])
    assert torch.equal(radio.model.recorded_register_tokens, want)


def test_a_backbone_without_registers_records_nothing():
    vit = tiny_radio(cpe_num_registers=None).model
    assert vit.num_register_tokens == 0
    vit.record_register_tokens = True
    vit.forward_features(torch.rand(1, 3, 32, 48))
    assert vit.recorded_register_tokens is None


@pytest.mark.skipif(not (torch.cuda.is_available() and is_flash_attn_available()),
                    reason='the packed forward needs CUDA and flash-attn')
def test_a_packed_forward_records_every_image_in_order():
    vit, outputs = _vit()
    vit = vit.cuda()
    vit.record_register_tokens = True
    images = [torch.rand(3, 32, 48, device='cuda'), torch.rand(3, 48, 16, device='cuda')]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tokens = vit.forward_features(images)
    [x] = outputs  # packed: (sum of 5 + num_patches_i, C)
    lengths = [t.shape[0] for t in tokens]
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    want = torch.stack([x[s + NUM_CLS:s + NUM_CLS + NUM_REGS] for s in starts])
    assert torch.equal(vit.recorded_register_tokens, want)
    for s, n, t in zip(starts, lengths, tokens):
        assert torch.equal(t, x[s:s + n])
