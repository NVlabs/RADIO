# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# Portions of this file are derived from segment-anything (Apache License 2.0; see LICENSE in this directory):
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modified by NVIDIA from segment_anything/modeling/image_encoder.py: the `ImageEncoderViT.neck` layers on their
# own, with indices 0-3 as in `image_encoder.neck.{0..3}`; the trunk width `embed_dim` is called `in_chans` here.

from torch import nn

from .common import LayerNorm2d


def build_neck(in_chans: int, out_chans: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_chans,
            out_chans,
            kernel_size=1,
            bias=False,
        ),
        LayerNorm2d(out_chans),
        nn.Conv2d(
            out_chans,
            out_chans,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        LayerNorm2d(out_chans),
    )
