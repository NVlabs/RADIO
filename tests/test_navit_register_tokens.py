# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""NaViT's register-token recording (`record_register_tokens`), which a caption decoder trained with
`memory_registers` reads: each image's register tokens are the rows of the final output (after `norm_post`) that follow
its CLS tokens, as evfm's NaViT records them."""
import pytest
import torch

from radio.vision_transformer_navit import is_flash_attn_available
from radseg_fixtures import EMBED_DIM, navit_overrides, tiny_radio

NUM_CLS, NUM_REGS = 1, 4  # navit_overrides()


def _navit():
    """The tiny C-RADIOv5-B-like NaViT, and a list that collects its `norm_post` outputs (the final output: no
    matryoshka, no ViTDet)."""
    navit = tiny_radio(**navit_overrides()).model
    outputs = []
    navit.norm_post.register_forward_hook(lambda module, inputs, output: outputs.append(output))
    return navit, outputs


def test_off_by_default():
    navit, _ = _navit()
    assert navit.record_register_tokens is False and navit.recorded_register_tokens is None
    navit.forward_features(torch.rand(2, 3, 32, 48))
    assert navit.recorded_register_tokens is None


def test_a_batched_forward_records_the_rows_after_the_cls_tokens():
    navit, outputs = _navit()
    navit.record_register_tokens = True
    _, features = navit.forward_features(torch.rand(2, 3, 32, 48))
    [x] = outputs  # (2, 1 + 4 + 6, C)
    assert navit.recorded_register_tokens.shape == (2, NUM_REGS, EMBED_DIM)
    assert torch.equal(navit.recorded_register_tokens, x[:, NUM_CLS:NUM_CLS + NUM_REGS])
    assert torch.equal(features, x[:, NUM_CLS + NUM_REGS:])


def test_forwards_append_in_order_while_recording():
    # RADIOModel runs a list image by image where it cannot pack it (off CUDA, or without flash-attn): every image's
    # registers are kept, in input order.
    navit, outputs = _navit()
    navit.record_register_tokens = True
    navit.forward_features(torch.rand(1, 3, 32, 48))
    navit.forward_features(torch.rand(2, 3, 16, 32))
    want = torch.cat([x[:, NUM_CLS:NUM_CLS + NUM_REGS] for x in outputs])
    assert torch.equal(navit.recorded_register_tokens, want)


@pytest.mark.skipif(not (torch.cuda.is_available() and is_flash_attn_available()),
                    reason='the packed forward needs CUDA and flash-attn')
def test_a_packed_forward_records_every_image_in_order():
    navit, outputs = _navit()
    navit = navit.cuda()
    navit.record_register_tokens = True
    images = [torch.rand(3, 32, 48, device='cuda'), torch.rand(3, 48, 16, device='cuda')]
    _, features = navit.forward_features(images)
    [x] = outputs  # packed: (sum of 5 + num_patches_i, C)
    lengths = [NUM_CLS + NUM_REGS + f.shape[0] for f in features]
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    want = torch.stack([x[s + NUM_CLS:s + NUM_CLS + NUM_REGS] for s in starts])
    assert torch.equal(navit.recorded_register_tokens, want)
    for s, n, f in zip(starts, lengths, features):
        assert torch.equal(f, x[s + NUM_CLS + NUM_REGS:s + n])
