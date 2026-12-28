# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Parsers for the decoder's generated answers (the ids after the prompt).

Coordinates come back as unit bin centres, `(bin + 0.5) / bins`. Malformed output is dropped, never repaired:
- a box needs 12 digit tokens, and a box with any coordinate >= bins is rejected;
- a list item without a parsable box, or containing the noise label, is dropped;
- a person with fewer than 19 points, or with an absent token inside a number, is dropped;
- point coordinates are not range-checked.
"""
import re
from typing import List, Optional, Tuple

import torch

from .tasks import COORD_BINS, KEYPOINT_NAMES, KINDS

_DIGITS_PER_COORD = 3
_COORDS_PER_BOX = 4
_DIGITS_PER_BOX = _DIGITS_PER_COORD * _COORDS_PER_BOX
_DETECTION_RE = re.compile(r'^\s*:?\s*(' + '|'.join(KINDS) + r')\s*:\s?(.*)$', re.S)
_UnitBox = Tuple[float, float, float, float]


def split_items(ids, sep_id: int, eos_id: int) -> List[List[int]]:
    """The ids before the first EOS, split on `sep_id`. Empty items are kept."""
    items: List[List[int]] = [[]]
    for t in ids:
        t = int(t)
        if t == eos_id:
            break
        if t == sep_id:
            items.append([])
        else:
            items[-1].append(t)
    return items


def parse_box(ids, digit_ids, bins: int = COORD_BINS) -> Optional[_UnitBox]:
    """The first 12 digit tokens -> a unit xyxy box of bin centres. Other tokens are skipped. None when there
    are fewer than 12 digits or a coordinate is >= bins."""
    inv = {int(t): d for d, t in enumerate(digit_ids)}
    digits = [inv[int(t)] for t in ids if int(t) in inv]
    if len(digits) < _DIGITS_PER_BOX:
        return None
    vals = []
    for g in range(_COORDS_PER_BOX):
        d = digits[g * _DIGITS_PER_COORD:(g + 1) * _DIGITS_PER_COORD]
        b = d[0] * 100 + d[1] * 10 + d[2]
        if b >= bins:
            return None
        vals.append((b + 0.5) / float(bins))
    return (vals[0], vals[1], vals[2], vals[3])


def parse_boxes(ids, digit_ids, sep_id: int, eos_id: int, noise_id: int, bins: int = COORD_BINS) -> List[_UnitBox]:
    """A box list (CDet, or Det without its labels): one box per item, in order."""
    boxes = []
    for item in split_items(ids, sep_id, eos_id):
        if not item or noise_id in item:
            continue
        box = parse_box(item, digit_ids, bins)
        if box is not None:
            boxes.append(box)
    return boxes


def parse_detections(ids, tok, bins: int = COORD_BINS) -> List[Tuple[_UnitBox, Optional[str], str]]:
    """A Det answer -> (box, kind, phrase) per item. The tokens after an item's 12th digit decode to
    ` : {Kind} : {phrase}`; kind is None when the item states no known kind. The phrase's whitespace is collapsed.
    A final item whose phrase was cut by the token budget keeps the cut phrase."""
    digit_set = set(tok.digit_ids)
    out = []
    for item in split_items(ids, tok.det_sep_id, tok.eos_id):
        if not item or tok.det_noise_id in item:
            continue
        box = parse_box(item, tok.digit_ids, bins)
        if box is None:
            continue
        seen, cut = 0, len(item)
        for j, t in enumerate(item):
            if t in digit_set:
                seen += 1
                if seen == _DIGITS_PER_BOX:
                    cut = j + 1
                    break
        rest = tok.decode(item[cut:])
        m = _DETECTION_RE.match(rest)
        if m:
            kind, text = m.group(1), m.group(2)
        else:
            kind, text = None, rest.strip()
            if text.startswith(':'):
                text = text[1:].strip()
        out.append((box, kind, ' '.join(text.split())))
    return out


def parse_points(ids, digit_ids, sep_id: int, eos_id: int, absent_id: int, bins: int = COORD_BINS,
                 n_points: int = len(KEYPOINT_NAMES)) -> List[torch.Tensor]:
    """A Kpt / Kpt-Det answer -> one (n_points, 2) float32 tensor of unit points per person, NaN for an absent
    point. Digits group by three into a number, and two numbers make a point; `absent_id` stands for a whole
    point. Other tokens are skipped; points after the n_points-th are ignored."""
    digit = {int(t): d for d, t in enumerate(digit_ids)}
    out = []
    for item in split_items(ids, sep_id, eos_id):
        points, nums, cur, bad = [], [], [], False
        for t in item:
            if t in digit:
                cur.append(digit[t])
                if len(cur) == _DIGITS_PER_COORD:
                    nums.append((cur[0] * 100 + cur[1] * 10 + cur[2] + 0.5) / bins)
                    cur = []
                    if len(nums) == 2:
                        points.append((nums[0], nums[1]))
                        nums = []
            elif t == absent_id:
                if cur or nums:
                    bad = True
                    break
                points.append((float('nan'), float('nan')))
            if len(points) >= n_points:
                break
        if bad or len(points) < n_points:
            continue
        out.append(torch.tensor(points[:n_points], dtype=torch.float32))
    return out


def parse_text(ids, tok) -> str:
    """The ids before the first EOS, decoded and stripped."""
    ids = [int(t) for t in ids]
    if tok.eos_id in ids:
        ids = ids[:ids.index(tok.eos_id)]
    return tok.decode(ids).strip()


def parse_region_caption(ids, tok) -> Tuple[Optional[str], str]:
    """(kind, text) of a region caption. An untyped prompt's answer states the kind first, `{Kind} : {text}`;
    kind is None when the answer does not start that way."""
    text = parse_text(ids, tok)
    head, sep, tail = text.partition(' : ')
    if sep and head.strip() in KINDS:
        return head.strip(), tail.strip()
    return None, text
