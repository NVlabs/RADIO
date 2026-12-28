# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""The caption decoder's task formats: coordinates, query scrubbing, inference prompts and training rows.

A training row is `[BOS] + encode(prefix) + encode(body) + [EOS]`, with the prefix and the body encoded in
separate calls. The prefix has no trailing space: the body's own word-start piece supplies it.

| task             | prefix                          | body                                             |
|------------------|---------------------------------|--------------------------------------------------|
| caption          | `Cap:`                          | `{text}`                                         |
| ground           | `ARef:`, `ARef(K):`             | `{phrase} : {box}`                               |
| region_caption   | `GCap(K):`, `GCap:`             | `{box} : {text}`; untyped `{box} : {K} : {text}` |
| detect           | `Det:`                          | items `{box} : {K} : {phrase}`                   |
| detect_phrase    | `CDet: {q} :`, `CDet(K): {q} :` | boxes; with none, the answer is EOS alone        |
| keypoints        | `Kpt:`, `Kpt({q}):`             | 19 points                                        |
| detect_keypoints | `Kpt-Det:`, `Kpt-Det({q}):`     | 19 points per person                             |

- Items are joined by DET_SEP with no spaces around it.
- A box is `xxx yyy xxx yyy` (xyxy); a point is `xxx yyy`, or KPT_ABSENT. Points are space-joined.
- K is one of KINDS.

An inference prompt is its row cut where the answer starts, so it is a token prefix of the row. For `ground`
and `region_caption` the cut is inside the body, after `{phrase} :` or `{box} :`.

Coordinates are unit values: pixels / max(H, W) of the image, on both axes. A value is written as its bin,
`min(bins - 1, floor(v * bins))` with 3 digits, and read back as the bin centre `(bin + 0.5) / bins`.
"""
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from .tokenizer import DET_NOISE, DET_SEP, KPT_ABSENT

KINDS = ('Text', 'LaTeX', 'Markdown', 'Caption', 'Object', 'Part')
COORD_BINS = 500
KEYPOINT_NAMES = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
                  'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
                  'right_knee', 'left_ankle', 'right_ankle', 'left_hand', 'right_hand')
# Each point's OKS sigma: COCO's for the 17 COCO points; the hand centres take the wrists' (0.062), the point they sit
# next to, as COCO's evaluation never scores them.
KEYPOINT_SIGMAS = (0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087,
                   0.087, 0.089, 0.089, 0.062, 0.062)
# detect_keypoints' default `dedup_oks`. On COCO val2017 person keypoints through the release API,
# 0.6 raises OKS AP from 41.60 to 44.56 for C-RADIOv5-H and from 36.47 to 39.84 for C-RADIOv5-B, while the distinct
# people it merges stay on their plateau: -H 3 in 2,346 images from 0.85 down to 0.50, -B 4 from 0.80 down to 0.60
# (both 2 at 0.95, more below). It removes the four players the -H decoder repeats on a volleyball frame, whose lowest
# OKS is 0.603.
DEDUP_OKS: Optional[float] = 0.6
TASKS = ('caption', 'ground', 'region_caption', 'detect', 'detect_phrase', 'keypoints', 'detect_keypoints')
# detect_keypoints: 2048. A fully visible person (19 points) takes about 150 tokens, so 2048 stops
# after about 13 of them; people with absent points take fewer. The decoder's own kdet limit, 4096, lowered COCO val2017
# keypoint AP at dedup_oks 0.6 (-1.22 for -H, -0.52 for -B); pass max_new_tokens=4096 for crowded scenes.
MAX_NEW_TOKENS = {'caption': 4096, 'ground': 20, 'region_caption': 4096, 'detect': 2048, 'detect_phrase': 1024,
                  'keypoints': 1024, 'detect_keypoints': 2048}
# The key of each task's total-length limit in the decoder config's `max_len`.
TASK_MAX_LEN_KEY = {'caption': 'cap', 'ground': 'aref', 'region_caption': 'gcap', 'detect': 'det',
                    'detect_phrase': 'cdet', 'keypoints': 'kpt', 'detect_keypoints': 'kdet'}


# ---- coordinates ---------------------------------------------------------------------------------------------

def bin_coord(v: float, bins: int = COORD_BINS) -> int:
    """Unit coordinate -> its bin, `floor(v * bins)` clamped to [0, bins - 1]."""
    return min(bins - 1, max(0, int(float(v) * bins)))


def format_box(box_unit, bins: int = COORD_BINS) -> str:
    """Unit xyxy box -> 'xxx yyy xxx yyy'."""
    box = [float(v) for v in box_unit]
    if len(box) != 4:
        raise ValueError(f'A box has 4 values (xyxy), got {len(box)}.')
    return ' '.join(f'{bin_coord(v, bins):03d}' for v in box)


def _format_points(points_unit, bins: int) -> Tuple[str, List[Tuple[int, int]]]:
    """The text of `format_points` and the character spans of its 3-digit numbers."""
    points = [[float(c) for c in p] for p in points_unit]
    if len(points) != len(KEYPOINT_NAMES) or any(len(p) != 2 for p in points):
        raise ValueError(f'Expected {len(KEYPOINT_NAMES)} (x, y) points in KEYPOINT_NAMES order, got {len(points)} '
                         f'points of sizes {sorted({len(p) for p in points})}.')
    parts, spans, pos = [], [], 0
    for x, y in points:
        if math.isnan(x) or math.isnan(y):
            text = KPT_ABSENT
        else:
            text = f'{bin_coord(x, bins):03d} {bin_coord(y, bins):03d}'
            spans += [(pos, pos + 3), (pos + 4, pos + 7)]
        parts.append(text)
        pos += len(text) + 1
    return ' '.join(parts), spans


def format_points(points_unit, bins: int = COORD_BINS) -> str:
    """19 unit (x, y) points in KEYPOINT_NAMES order -> 'xxx yyy' per point, KPT_ABSENT for a NaN point,
    space-joined."""
    return _format_points(points_unit, bins)[0]


def to_unit(values_px, image_hw) -> Tuple[float, ...]:
    """Pixel coordinates (x and y alike) -> unit coordinates: divided by max(H, W) of `image_hw` = (H, W)."""
    m = float(max(image_hw))
    return tuple(float(v) / m for v in values_px)


def to_pixels(values_unit, image_hw) -> Tuple[float, ...]:
    """Unit coordinates -> pixels: multiplied by max(H, W) of `image_hw` = (H, W)."""
    m = float(max(image_hw))
    return tuple(float(v) * m for v in values_unit)


def _point_box_area(points: torch.Tensor) -> float:
    """The area of the bounding box of the present (non-NaN) rows of an (N, 2) tensor; 0 with fewer than one."""
    present = points[~points.isnan().any(dim=1)]
    if present.shape[0] == 0:
        return 0.0
    extent = present.max(dim=0).values - present.min(dim=0).values
    return float(extent[0] * extent[1])


def keypoint_oks(a: torch.Tensor, b: torch.Tensor) -> float:
    """Object keypoint similarity of two persons' (19, 2) points in pixels (NaN = absent), as COCO defines it with
    each person standing for the other's ground truth: the mean, over the points both have, of
    exp(-d^2 / (2 s^2 k^2)) with k = 2 sigma (`KEYPOINT_SIGMAS`) and s^2 the mean of the two persons' point-box
    areas. 0 when they share no point."""
    both = ~(a.isnan().any(dim=1) | b.isnan().any(dim=1))
    if not bool(both.any()):
        return 0.0
    area = (_point_box_area(a) + _point_box_area(b)) / 2
    k2 = (2 * torch.tensor(KEYPOINT_SIGMAS, dtype=torch.float64)[both]) ** 2
    d2 = ((a[both].double() - b[both].double()) ** 2).sum(dim=1)
    # COCO's cocoeval: e = d^2 / vars / (area + eps) / 2, vars = (2 sigma)^2.
    e = d2 / k2 / (area + torch.finfo(torch.float64).eps) / 2
    return float(torch.exp(-e).mean())


# ---- queries and kinds ---------------------------------------------------------------------------------------

def scrub_keypoint_query(q: str) -> str:
    """A Kpt / Kpt-Det query as training wrote it: DET_SEP, DET_NOISE, KPT_ABSENT and parentheses become spaces,
    then every whitespace run becomes one space (which also strips)."""
    for ch in (DET_SEP, DET_NOISE, KPT_ABSENT, '(', ')'):
        q = q.replace(ch, ' ')
    return ' '.join(q.split())


def scrub_detection_query(q: str) -> str:
    """A CDet query or a Det phrase as training wrote it: stripped, then DET_SEP and DET_NOISE become spaces."""
    return q.strip().replace(DET_SEP, ' ').replace(DET_NOISE, ' ')


def check_kind(kind: Optional[str]) -> Optional[str]:
    """`kind` itself; raises `ValueError` unless it is None or one of KINDS."""
    if kind is not None and kind not in KINDS:
        raise ValueError(f'Unknown kind {kind!r}; expected None or one of {KINDS}.')
    return kind


def _string(text, what: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f'{what} must be a string, got {type(text).__name__}.')
    return text


def _text(text, what: str) -> str:
    """`text` stripped; raises when it is not a string or is empty."""
    text = _string(text, what).strip()
    if not text:
        raise ValueError(f'{what} must not be empty.')
    return text


def _prefix(word: str, kind: Optional[str]) -> str:
    return f'{word}({kind}):' if check_kind(kind) is not None else f'{word}:'


def _detect_phrase_prefix(query: str, kind: Optional[str]) -> str:
    return f'{_prefix("CDet", kind)} {scrub_detection_query(_text(query, "query"))} :'


def _keypoint_prefix(word: str, query: Optional[str]) -> str:
    q = '' if query is None else scrub_keypoint_query(_string(query, 'query'))
    return f'{word}({q}):' if q else f'{word}:'


# ---- inference prompts ---------------------------------------------------------------------------------------

def caption_prompt(tok) -> List[int]:
    return [tok.bos_id] + tok.encode('Cap:')


def ground_prompt(tok, phrase: str, kind: Optional[str] = None) -> List[int]:
    return [tok.bos_id] + tok.encode(_prefix('ARef', kind)) + tok.encode(f'{_text(phrase, "phrase")} :')


def region_caption_prompt(tok, box_unit, kind: Optional[str] = None) -> List[int]:
    return [tok.bos_id] + tok.encode(_prefix('GCap', kind)) + tok.encode(f'{format_box(box_unit)} :')


def detect_prompt(tok) -> List[int]:
    return [tok.bos_id] + tok.encode('Det:')


def detect_phrase_prompt(tok, query: str, kind: Optional[str] = None) -> List[int]:
    return [tok.bos_id] + tok.encode(_detect_phrase_prefix(query, kind))


def keypoints_prompt(tok, query: Optional[str] = None) -> List[int]:
    return [tok.bos_id] + tok.encode(_keypoint_prefix('Kpt', query))


def detect_keypoints_prompt(tok, query: Optional[str] = None) -> List[int]:
    return [tok.bos_id] + tok.encode(_keypoint_prefix('Kpt-Det', query))


# ---- training rows -------------------------------------------------------------------------------------------

_IGNORE_INDEX = -100  # the cross-entropy ignore index (losses.IGNORE_INDEX)


@dataclass
class TaskRow:
    """One training row. The first `prefix_len` ids (BOS and the encoded prefix) are unsupervised."""
    ids: List[int]          # BOS ... EOS
    prefix_len: int
    coords: List[int]       # per id: place * 10 + digit for a coordinate digit (place 0 = hundreds), else -1


def _row(tok, prefix: str, body: str, spans: Sequence[Tuple[int, int]] = ()) -> TaskRow:
    """Assemble a row. A body token whose start offset lies in a coordinate span and whose id is a digit is
    annotated; its place is its offset from the span start modulo 4 (3 digits and a space per coordinate)."""
    p_ids = [tok.bos_id] + tok.encode(prefix)
    body_ids, offsets = tok.encode_with_offsets(body) if body else ([], [])
    digit = {t: d for d, t in enumerate(tok.digit_ids)}
    span_start = {c: start for start, end in spans for c in range(start, end)}
    coords = [-1] * len(p_ids)
    for t, (s, _) in zip(body_ids, offsets):
        start = span_start.get(s)
        coords.append(((s - start) % 4) * 10 + digit[t] if start is not None and t in digit else -1)
    return TaskRow(ids=p_ids + body_ids + [tok.eos_id], prefix_len=len(p_ids), coords=coords + [-1])


def _join_items(items: Sequence[Tuple[str, Sequence[Tuple[int, int]]]]) -> Tuple[str, List[Tuple[int, int]]]:
    """DET_SEP-join (text, coordinate spans) items; the spans move to body positions."""
    spans, pos = [], 0
    for text, item_spans in items:
        spans += [(pos + a, pos + b) for a, b in item_spans]
        pos += len(text) + len(DET_SEP)
    return DET_SEP.join(text for text, _ in items), spans


def caption_row(tok, text: str) -> TaskRow:
    return _row(tok, 'Cap:', _text(text, 'text'))


def ground_row(tok, phrase: str, box_unit, kind: Optional[str] = None) -> TaskRow:
    phrase, box = _text(phrase, 'phrase'), format_box(box_unit)
    start = len(phrase) + 3                                   # after '{phrase} : '
    return _row(tok, _prefix('ARef', kind), f'{phrase} : {box}', [(start, start + len(box))])


def region_caption_row(tok, box_unit, text: str, kind: str, typed: bool = True) -> TaskRow:
    """`GCap(K):` + `{box} : {text}`, or untyped `GCap:` + `{box} : {K} : {text}`."""
    if check_kind(kind) is None:
        raise ValueError('region_caption_row needs a kind: an untyped row states it in the body.')
    box = format_box(box_unit)
    middle = '' if typed else f'{kind} : '
    return _row(tok, _prefix('GCap', kind if typed else None), f'{box} : {middle}{_text(text, "text")}',
                [(0, len(box))])


def detect_row(tok, items) -> TaskRow:
    """`Det:` + one `{box} : {K} : {phrase}` item per (box_unit, kind, phrase), in the given order.
    A None kind is written as `Object`."""
    segments = []
    for box_unit, kind, phrase in items:
        box = format_box(box_unit)
        text = f'{box} : {check_kind(kind) or "Object"} : {scrub_detection_query(_text(phrase, "phrase"))}'
        segments.append((text, [(0, len(box))]))
    if not segments:
        raise ValueError('detect_row needs at least one item: training never builds an empty Det answer.')
    return _row(tok, 'Det:', *_join_items(segments))


def detect_phrase_row(tok, query: str, boxes_unit, kind: Optional[str] = None) -> TaskRow:
    """The CDet row; with no boxes the answer is EOS alone."""
    boxes = [format_box(b) for b in boxes_unit]
    return _row(tok, _detect_phrase_prefix(query, kind), *_join_items([(b, [(0, len(b))]) for b in boxes]))


def keypoints_row(tok, points_unit, query: Optional[str] = None) -> TaskRow:
    """One person's 19 unit points (NaN = absent)."""
    body, spans = _format_points(points_unit, COORD_BINS)
    if not spans:
        raise ValueError('Every point is absent: training never builds such a row.')
    return _row(tok, _keypoint_prefix('Kpt', query), body, spans)


def detect_keypoints_row(tok, persons_unit, query: Optional[str] = None) -> TaskRow:
    """Every person's 19 unit points (NaN = absent), in the given order. Persons without a present point are
    skipped, as in training."""
    persons = [p for p in (_format_points(points, COORD_BINS) for points in persons_unit) if p[1]]
    if not persons:
        raise ValueError('detect_keypoints_row needs a person with a present point: training never builds an '
                         'empty Kpt-Det answer.')
    return _row(tok, _keypoint_prefix('Kpt-Det', query), *_join_items(persons))


def shift_for_training(rows: Sequence[TaskRow], pad_id: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded teacher-forcing batch, each (B, T) with T = the longest row minus one:
    input_ids = ids[:-1]; labels = ids[1:], -100 over the prefix and the padding; coords = coords[1:], -1 over
    the padding. A label and its coords entry describe the same token."""
    rows = list(rows)
    if not rows:
        raise ValueError('shift_for_training needs at least one row.')
    T = max(len(r.ids) for r in rows) - 1
    input_ids = torch.full((len(rows), T), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), T), _IGNORE_INDEX, dtype=torch.long)
    coords = torch.full((len(rows), T), -1, dtype=torch.long)
    for b, row in enumerate(rows):
        ids, n = torch.tensor(row.ids, dtype=torch.long), len(row.ids) - 1
        input_ids[b, :n] = ids[:-1]
        labels[b, :n] = ids[1:]
        labels[b, :max(row.prefix_len - 1, 0)] = _IGNORE_INDEX
        coords[b, :n] = torch.tensor(row.coords[1:], dtype=torch.long)
    return input_ids, labels, coords
