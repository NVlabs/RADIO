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

# Portions of this file are copied from CLIP (MIT License): the 80 ImageNet prompt templates
# (`OPENAI_IMAGENET_TEMPLATES`), from its
# `notebooks/Prompt_Engineering_for_ImageNet.ipynb`, by way of RADSeg.
#
# Copyright (c) 2021 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from typing import List, Sequence

import torch
from torch import nn
import torch.nn.functional as F

# Adaptor types (`args.teachers[i]['type']`) whose adaptors have a `tokenizer` and `encode_text`.
TEXT_ADAPTOR_TYPES = ('siglip2', 'open_clip')

# The 80 OpenAI ImageNet prompt templates; `{}` is replaced by the label.
OPENAI_IMAGENET_TEMPLATES = (
    'a bad photo of a {}.', 'a photo of many {}.', 'a sculpture of a {}.', 'a photo of the hard to see {}.',
    'a low resolution photo of the {}.', 'a rendering of a {}.', 'graffiti of a {}.', 'a bad photo of the {}.',
    'a cropped photo of the {}.', 'a tattoo of a {}.', 'the embroidered {}.', 'a photo of a hard to see {}.',
    'a bright photo of a {}.', 'a photo of a clean {}.', 'a photo of a dirty {}.', 'a dark photo of the {}.',
    'a drawing of a {}.', 'a photo of my {}.', 'the plastic {}.', 'a photo of the cool {}.',
    'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a painting of the {}.', 'a painting of a {}.',
    'a pixelated photo of the {}.', 'a sculpture of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.',
    'a plastic {}.', 'a photo of the dirty {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.',
    'a photo of the {}.', 'a good photo of the {}.', 'a rendering of the {}.', 'a {} in a video game.',
    'a photo of one {}.', 'a doodle of a {}.', 'a close-up photo of the {}.', 'a photo of a {}.',
    'the origami {}.', 'the {} in a video game.', 'a sketch of a {}.', 'a doodle of the {}.',
    'a origami {}.', 'a low resolution photo of a {}.', 'the toy {}.', 'a rendition of the {}.',
    'a photo of the clean {}.', 'a photo of a large {}.', 'a rendition of a {}.', 'a photo of a nice {}.',
    'a photo of a weird {}.', 'a blurry photo of a {}.', 'a cartoon {}.', 'art of a {}.',
    'a sketch of the {}.', 'a embroidered {}.', 'a pixelated photo of a {}.', 'itap of the {}.',
    'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a plushie {}.', 'a photo of the nice {}.',
    'a photo of the small {}.', 'a photo of the weird {}.', 'the cartoon {}.', 'art of the {}.',
    'a drawing of the {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'the plushie {}.',
    'a dark photo of a {}.', 'itap of a {}.', 'graffiti of the {}.', 'a toy {}.',
    'itap of my {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'a tattoo of the {}.',
)


def default_text_adaptor(teachers: Sequence[dict]) -> str:
    """The teacher name RADSeg uses as its language adaptor when none is given.

    The first teacher of type `siglip2`, else the first `open_clip` teacher whose model is a SigLIP model,
    else the first other `open_clip` teacher. Teachers whose summary head was not trained
    (`use_summary: False`) are skipped.
    """
    candidates = [t for t in teachers if t.get('type') in TEXT_ADAPTOR_TYPES and t.get('use_summary', True)]
    rules = (
        lambda t: t['type'] == 'siglip2',
        lambda t: t['type'] == 'open_clip' and 'siglip' in str(t.get('model', '')).lower(),
        lambda t: True,
    )
    for rule in rules:
        for t in candidates:
            if rule(t):
                return t['name']
    raise ValueError(f'No text-capable teacher (types {TEXT_ADAPTOR_TYPES}) with a trained summary head. '
                     f'Teachers: {[t["name"] for t in teachers]}')


def _check_texts(texts: Sequence[str], what: str) -> List[str]:
    if isinstance(texts, str):
        raise TypeError(f'{what} must be a list of strings, not a single string.')
    texts = list(texts)
    if not texts:
        raise ValueError(f'{what} must not be empty.')
    return texts


def encode_prompts(adaptor: nn.Module, prompts: Sequence[str]) -> torch.Tensor:
    """(P, D) L2-normalized text embeddings of raw prompts, in fp32."""
    prompts = _check_texts(prompts, 'prompts')
    device = next(adaptor.head_mlp.parameters()).device
    tokens = adaptor.tokenizer(prompts).to(device)
    return F.normalize(adaptor.encode_text(tokens, normalize=False).float(), dim=-1)


def encode_labels(adaptor: nn.Module, labels: Sequence[str], templates: Sequence[str] = OPENAI_IMAGENET_TEMPLATES) -> torch.Tensor:
    """(L, D) label embeddings: each label's templated prompts are encoded and L2-normalized, averaged, and
    the average is L2-normalized again. One text-encoder batch per label."""
    labels = _check_texts(labels, 'labels')
    embeds = [encode_prompts(adaptor, [t.format(label) for t in templates]).mean(dim=0) for label in labels]
    return F.normalize(torch.stack(embeds), dim=-1)
