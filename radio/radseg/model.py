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

import math
import threading
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F

from ..adaptor_base import RadioOutput
from .backbone import LastBlockHead, radseg_backbone
from .registry import current_modifier_name, get_feature_aggregator, get_last_block_modifier
from .text import OPENAI_IMAGENET_TEMPLATES, encode_labels, encode_prompts


class SegmentationOutput(NamedTuple):
    probs: torch.Tensor  # (B, L, H, W) class probabilities after prompt denoising
    preds: torch.Tensor  # (B, H, W) int64 class indices; -1 where the top probability is below `ignore_thresh`


def check_language_adaptor(adaptor: nn.Module):
    """Raise ValueError unless `adaptor` can be RADSeg's language adaptor. It must encode text (a `tokenizer`
    and `encode_text`) and have a summary head, `head_mlp`, that maps one token at a time, because RADSeg
    applies it to every patch token; a head that takes summary and spatial tokens together
    (`handles_summary_and_spatial`) does not qualify."""
    if getattr(adaptor, 'tokenizer', None) is None or not callable(getattr(adaptor, 'encode_text', None)):
        raise ValueError(f'The language adaptor must encode text (a `tokenizer` and `encode_text`); '
                         f'got {type(adaptor).__name__}.')
    head = getattr(adaptor, 'head_mlp', None)
    if head is None or getattr(head, 'handles_summary_and_spatial', False):
        raise ValueError('The language adaptor needs a per-token summary head (`head_mlp`).')


def check_sliding_window(sliding_window: Optional[Sequence[int]], patch_size: int) -> Optional[Tuple[int, int]]:
    """`sliding_window` as a (crop, stride) tuple, or None. Both must be multiples of `patch_size`, with
    0 < stride <= crop."""
    if sliding_window is None:
        return None
    crop, stride = sliding_window
    if crop % patch_size or stride % patch_size:
        raise ValueError(f'sliding_window {sliding_window} must be multiples of the patch size {patch_size}.')
    if not 0 < stride <= crop:
        raise ValueError(f'sliding_window must be (crop, stride) with 0 < stride <= crop; got {sliding_window}.')
    return crop, stride


def _check_images(x):
    if not torch.is_tensor(x) or x.ndim != 4:
        raise ValueError('RADSeg takes a batched (B, 3, H, W) tensor; list input is not supported.')


def _check_templates(templates: Sequence[str]) -> Tuple[str, ...]:
    if isinstance(templates, str):
        raise TypeError('templates must be a sequence of strings, not a single string.')
    templates = tuple(templates)
    if not templates:
        raise ValueError('templates must not be empty.')
    missing = [t for t in templates if '{}' not in t]
    if missing:
        raise ValueError(f'Every template needs `{{}}` for the label; these do not: {missing}.')
    return templates


def _resize_for_sliding(img: torch.Tensor, stride: int, crop: int) -> torch.Tensor:
    """RADSeg's sliding-window pre-resize: both sides to multiples of `stride`, each at least `crop`."""
    h, w = img.shape[-2:]
    if h % stride == 0 and w % stride == 0:
        return img
    longer = max(h, w)
    dst_longer = (longer // stride + 1) * stride if longer % stride != 0 else longer
    new_h, new_w = int(h * dst_longer / longer), int(w * dst_longer / longer)
    new_h = new_h if new_h % stride == 0 else (new_h // stride + 1) * stride
    new_w = new_w if new_w % stride == 0 else (new_w // stride + 1) * stride
    return F.interpolate(img, (max(new_h, crop), max(new_w, crop)), mode='bilinear', align_corners=False)


def _windows(h: int, w: int, crop: int, stride: int) -> List[Tuple[int, int, int, int]]:
    """(y1, x1, y2, x2) crop boxes covering an (h, w) image; the last row and column are shifted back inside."""
    boxes = []
    for i in range(max(h - crop + stride - 1, 0) // stride + 1):
        for j in range(max(w - crop + stride - 1, 0) // stride + 1):
            y2, x2 = min(i * stride + crop, h), min(j * stride + crop, w)
            boxes.append((max(y2 - crop, 0), max(x2 - crop, 0), y2, x2))
    return boxes


def _stitched_features(model: 'RADSeg', img: torch.Tensor, crop: int, stride: int) -> torch.Tensor:
    """One image's (1, C, h, w) features before aggregation from its sliding windows, averaged where windows
    overlap."""
    p = model.radio.patch_size
    img = _resize_for_sliding(img, stride, crop)
    boxes = _windows(*img.shape[-2:], crop, stride)
    feats = model.encode_image(torch.cat([img[:, :, y1:y2, x1:x2] for y1, x1, y2, x2 in boxes]), aggregate=False)
    out = feats.new_zeros(1, feats.shape[1], math.ceil(img.shape[-2] / p), math.ceil(img.shape[-1] / p))
    count = feats.new_zeros(1, 1, *out.shape[-2:])
    for f, (y1, x1, y2, x2) in zip(feats, boxes):
        out[:, :, y1 // p:y2 // p, x1 // p:x2 // p] += f
        count[:, :, y1 // p:y2 // p, x1 // p:x2 // p] += 1
    return out / count


class RADSeg(nn.Module):
    """Open-vocabulary semantic segmentation with a RADIO backbone and a text-capable adaptor.

    The RADIO model stays as built. RADSeg registers one forward pre-hook on the backbone's last block, which keeps
    the tokens entering that block while RADSeg runs the model, and its `head` (a `LastBlockHead`) runs the
    modified last block and the rest of the model's backbone path on them. The backbone is a CPE timm ViT or a NaViT
    (`radseg_backbone`); on a NaViT the hook also keeps the RoPE positions and attention info that the block runs
    with. `remove_hook()` removes the hook, for a
    caller who passed in their own model; nothing removes it automatically. The hook is a reference from the RADIO
    model to RADSeg, so a discarded RADSeg, language adaptor included, stays alive until `remove_hook()` is called
    or the RADIO model is freed. `head` holds the RADIO model's own modules, so `state_dict()` lists those weights
    twice, under `radio.` and under `head.`.

    Images are RGB in [0, 1], unless `radio.make_preprocessor_external()` was called (then the caller
    normalizes). Sides that are not multiples of the patch size are resized to the nearest supported
    resolution before the backbone. `encode_labels`, `encode_prompts`, `segment_features` and `segment` run
    without autograd; `encode_image`, `aggregate`, `align_language`, `forward` and the `sliding_window` function
    are differentiable.

    The modified last block forms an N x N token affinity per head, with N tokens, so very large inputs need
    the `sliding_window` function or resizing.

    modifier / modifier_kwargs: a registered last-block modifier (`scra_c`, `scra_p`, `naradio`) or None. The old
        names `scra_v1` and `scra_v2` still work (with a FutureWarning); `modifier_name` holds the current one.
    aggregator / aggregator_kwargs: a registered feature aggregator (`scga`) or None.
    prompt_denoising_thresh: in `segment_features`, classes whose top probability in an image is below this are
        zeroed.
    ignore_thresh: in `segment_features`, pixels whose top probability is below this get prediction -1 (None: never).
    templates: prompt templates for `encode_labels` (a non-empty sequence), each with `{}` for the label.
    """

    def __init__(self, radio: nn.Module, lang_adaptor: nn.Module, modifier: Optional[str] = 'scra_c',
                 modifier_kwargs: Optional[dict] = None, aggregator: Optional[str] = 'scga',
                 aggregator_kwargs: Optional[dict] = None, prompt_denoising_thresh: float = 0.5,
                 ignore_thresh: Optional[float] = None, templates: Sequence[str] = OPENAI_IMAGENET_TEMPLATES):
        super().__init__()
        backbone = radseg_backbone(radio)
        check_language_adaptor(lang_adaptor)
        templates = _check_templates(templates)
        modifier = current_modifier_name(modifier)
        build = get_last_block_modifier(modifier) if modifier is not None else None
        aggregate = get_feature_aggregator(aggregator) if aggregator else None
        self.radio = radio
        self.lang_adaptor = lang_adaptor
        self.head = LastBlockHead(radio, build, **(modifier_kwargs or {}))
        # The summary head's dtype for `align_language`. An nn.DataParallel replica has no entries in `parameters()`;
        # buffers are copied to replicas and follow `.to(dtype=...)`.
        head_param = next(lang_adaptor.head_mlp.parameters())
        self.register_buffer('_head_dtype_anchor', torch.empty((), dtype=head_param.dtype, device=head_param.device),
                             persistent=False)
        self.modifier_name = modifier
        self.aggregator_name = aggregator
        self._aggregate = aggregate
        self.aggregator_kwargs = dict(aggregator_kwargs or {})
        self.prompt_denoising_thresh = prompt_denoising_thresh
        self.ignore_thresh = ignore_thresh
        self.templates = templates
        # The tokens entering the last block, keyed by (device, thread) while `_run` runs the RADIO model in that
        # thread on that device, so that threads calling one RADSeg on one device do not share an entry.
        # nn.DataParallel replicas share this dict and the hook (a bound method of this module) with the original;
        # each replica runs `_run` and its block in its own worker thread, on its own device, so it reads its own
        # entry. The hook is registered last: a failed check or builder leaves `radio` as it was.
        # On a NaViT the entry also holds the RoPE positions and attention info that the block runs with.
        self._block_inputs: Dict[Tuple[torch.device, int], Union[None, torch.Tensor, Tuple[torch.Tensor, dict]]] = dict()
        if self.head.is_navit:
            self._hook = backbone.blocks[-1].register_forward_pre_hook(self._keep_navit_block_input, with_kwargs=True)
        else:
            self._hook = backbone.blocks[-1].register_forward_pre_hook(self._keep_block_input)

    def _keep_block_input(self, block: nn.Module, args: tuple):
        """Forward pre-hook on the last block: keeps its input tokens when `_run` waits for them in this thread, on
        their device."""
        key = (args[0].device, threading.get_ident())
        if key in self._block_inputs:
            self._block_inputs[key] = args[0]

    def _keep_navit_block_input(self, block: nn.Module, args: tuple, kwargs: dict):
        """Forward pre-hook on a NaViT's last block: as `_keep_block_input`, plus the `position_ids` and `attn_info`
        that `NaViTBlock.forward(x, position_ids, attn_info)` receives."""
        key = (args[0].device, threading.get_ident())
        if key in self._block_inputs:
            position_ids = kwargs['position_ids'] if 'position_ids' in kwargs else (args[1] if len(args) > 1 else None)
            attn_info = kwargs['attn_info'] if 'attn_info' in kwargs else (args[2] if len(args) > 2 else None)
            self._block_inputs[key] = (args[0], dict(position_ids=position_ids, attn_info=attn_info))

    def remove_hook(self):
        """Remove RADSeg's forward pre-hook from the RADIO model's last block. RADSeg cannot run afterwards.

        The hook is a reference from the RADIO model to RADSeg, so a discarded RADSeg, language adaptor included,
        stays alive until this is called or the RADIO model is freed.
        """
        self._hook.remove()

    def _run(self, x: torch.Tensor, feature_fmt: str):
        """The RADIO model's output on `x`, resized to the nearest supported resolution, and the head's (B, C, h, w)
        features."""
        _check_images(x)
        h, w = self.radio.get_nearest_supported_resolution(*x.shape[-2:])
        if (h, w) != tuple(x.shape[-2:]):
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        key = (x.device, threading.get_ident())
        self._block_inputs[key] = None
        try:
            out = self.radio(x, feature_fmt=feature_fmt)
            tokens = self._block_inputs[key]
        finally:
            self._block_inputs.pop(key, None)
        if tokens is None:
            raise RuntimeError("No tokens reached RADSeg's hook on the last block; was remove_hook() called?")
        p = self.radio.patch_size
        if isinstance(tokens, tuple):  # a NaViT's last block: tokens, positions and attention info
            tokens, block_kwargs = tokens
            return out, self.head(tokens, (h // p, w // p), **block_kwargs)
        return out, self.head(tokens, (h // p, w // p))

    def encode_image(self, x: torch.Tensor, aggregate: bool = True) -> torch.Tensor:
        """(B, C, h, w) backbone features after the last-block modifier and, with `aggregate=True`, the aggregator."""
        feats = self._run(x, 'NCHW')[1]
        return self.aggregate(feats) if aggregate else feats

    def aggregate(self, feat_map: torch.Tensor) -> torch.Tensor:
        """The feature aggregator on (B, C, h, w) backbone features; without one, `feat_map` itself."""
        return feat_map if self._aggregate is None else self._aggregate(feat_map, **self.aggregator_kwargs)

    def align_language(self, feat_map: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w) backbone features -> (B, D, h, w) in the text space: the summary head per token."""
        head = self.lang_adaptor.head_mlp
        B, C, h, w = feat_map.shape
        tokens = feat_map.flatten(2).transpose(1, 2).to(self._head_dtype_anchor.dtype)
        return head(tokens).float().transpose(1, 2).reshape(B, -1, h, w)

    @torch.no_grad()
    def encode_labels(self, labels: Sequence[str]) -> torch.Tensor:
        """(L, D) L2-normalized label embeddings, averaged over `self.templates`."""
        return encode_labels(self.lang_adaptor, labels, self.templates)

    @torch.no_grad()
    def encode_prompts(self, prompts: Sequence[str]) -> torch.Tensor:
        """(P, D) L2-normalized embeddings of raw prompts."""
        return encode_prompts(self.lang_adaptor, prompts)

    def forward(self, x: torch.Tensor, feature_fmt: str = 'NLC') -> Dict[str, RadioOutput]:
        """The RADIO model's outputs on `x` (resized to the nearest supported resolution) in `feature_fmt`: 'backbone',
        and one entry per adaptor the model carries. Plus 'radseg', `RadioOutput(None, features)` with the
        language-aligned features `align_language(encode_image(x))` in fp32: (B, D, h, w) for 'NCHW', flattened to
        (B, h*w, D) for 'NLC'. The RADIO model raises its ValueError for any other `feature_fmt`."""
        out, feats = self._run(x, feature_fmt)
        out = out if isinstance(out, dict) else dict(backbone=out)
        feats = self.align_language(self.aggregate(feats))
        out['radseg'] = RadioOutput(None, feats.flatten(2).transpose(1, 2) if feature_fmt == 'NLC' else feats)
        return out

    @torch.no_grad()
    def segment_features(self, features: torch.Tensor, labels: Union[Sequence[str], torch.Tensor],
                         output_size: Tuple[int, int]) -> SegmentationOutput:
        """Per-pixel class probabilities (softmax over labels of 100 x cosine) and predictions from (B, D, h, w)
        language-aligned features, such as `align_language(encode_image(x))` or the `sliding_window` function's.

        labels: either
            - class names, encoded with `encode_labels` (`self.templates`) on every call; or
            - an (L, D) tensor of text embeddings, such as the output of `encode_labels` or `encode_prompts`.
              It skips text encoding, so labels can be encoded once for many images. Its rows are
              L2-normalized in fp32.

        Probabilities are computed at the features' resolution and upsampled bilinearly to `output_size`. Per
        image, classes whose top probability is below `prompt_denoising_thresh` are set to 0 before the argmax.
        """
        if torch.is_tensor(labels):
            if labels.ndim != 2:
                raise ValueError('labels must be class names or an (L, D) tensor of text embeddings; '
                                 f'got a tensor of shape {tuple(labels.shape)}.')
            text = F.normalize(labels.float(), dim=-1)
        else:
            text = self.encode_labels(labels)
        feats = F.normalize(features, dim=1)
        if text.shape[1] != feats.shape[1]:
            raise ValueError(f'The text embeddings have D = {text.shape[1]}, but the language-aligned features '
                             f'have D = {feats.shape[1]}.')
        probs = (100 * torch.einsum('bdhw,ld->blhw', feats, text.to(feats))).softmax(dim=1)
        probs = F.interpolate(probs, size=tuple(output_size), mode='bilinear', align_corners=False)
        low = probs.amax(dim=(2, 3), keepdim=True) < self.prompt_denoising_thresh
        probs = probs.masked_fill(low, 0)
        top, preds = probs.max(dim=1)
        if self.ignore_thresh is not None:
            preds = preds.masked_fill(top < self.ignore_thresh, -1)
        return SegmentationOutput(probs, preds)

    @torch.no_grad()
    def segment(self, x: torch.Tensor, labels: Union[Sequence[str], torch.Tensor],
                output_size: Optional[Tuple[int, int]] = None) -> SegmentationOutput:
        """`segment_features` on the full frame: `align_language(encode_image(x))`, with `output_size` defaulting
        to the input's size. For sliding-window inference, pass the `sliding_window` function's features to
        `segment_features`."""
        return self.segment_features(self.align_language(self.encode_image(x)), labels, output_size or x.shape[-2:])


def sliding_window(model: RADSeg, x: torch.Tensor, crop: int, stride: int, align: bool = True) -> torch.Tensor:
    """(B, D, h, w) language-aligned features of `x` by RADSeg's sliding-window inference.

    An image whose sides are not both multiples of `stride` is first resized so that they are, and are at least
    `crop`. The features of its `crop` x `crop` windows, `stride` apart, before aggregation
    (`model.encode_image(..., aggregate=False)`), are stitched into one map at the image's patch resolution,
    averaging where windows overlap. Then `model.aggregate` and `model.align_language` run on the stitched maps.
    `crop` and `stride` are in pixels, multiples of the patch size, with 0 < stride <= crop. For the segmentation at
    the input's size, pass the result to `model.segment_features` with `output_size=x.shape[-2:]`.

    align: False returns the (B, C, h, w) features before the language head, the sliding-window counterpart of
        `model.encode_image(x)`; `model.align_language` aligns them later.
    """
    _check_images(x)
    crop, stride = check_sliding_window((crop, stride), model.radio.patch_size)
    feats = torch.cat([_stitched_features(model, x[i:i + 1], crop, stride) for i in range(x.shape[0])])
    feats = model.aggregate(feats)
    return model.align_language(feats) if align else feats
