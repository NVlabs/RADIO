# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# Portions of this file are derived from RADSeg (MIT License):
#
# Copyright 2025 Carnegie Mellon University (Omar Alama, Darshil Jariwala, Avigyan Bhattacharya, Seungchan Kim,
# Wenshan Wang, Sebastian Scherer)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without
# limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so, subject to the following
# conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions
# of the Software.
#
# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
# TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
# CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import torch
import torch.nn.functional as F

from .registry import register_feature_aggregator


@register_feature_aggregator('scga')
def scga(feat_map: torch.Tensor, tau: float = 10.0) -> torch.Tensor:
    """Self-Correlating Global Aggregation over a (B, C, h, w) feature map.

    Each token becomes the `softmax(tau * (cos - mean cos))`-weighted average of the raw features of
    the tokens more similar to it than the image's mean affinity. The mean is per image.
    """
    B, C, h, w = feat_map.shape
    x = feat_map.flatten(2).transpose(1, 2)
    t = F.normalize(x, dim=-1)
    sim = t @ t.transpose(1, 2)
    logits = (sim - sim.mean(dim=(1, 2), keepdim=True)) * tau
    weights = logits.masked_fill(logits < 0, float('-inf')).softmax(dim=-1)
    return (weights @ x).transpose(1, 2).reshape(B, C, h, w)
