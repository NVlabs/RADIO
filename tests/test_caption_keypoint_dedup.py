# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""Keypoint similarity (OKS) between two decoded persons, and the duplicate filter of `detect_keypoints`."""
import math

import pytest
import torch

from radio.caption.captioner import Person, dedup_persons
from radio.caption.tasks import DEDUP_OKS, KEYPOINT_NAMES, KEYPOINT_SIGMAS, keypoint_oks

NAN = float('nan')
COCO_SIGMAS = (.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89)


def _person(dx=0.0, dy=0.0, absent=(), scale=1.0):
    """A standing person about 100 x 200 px, shifted by (dx, dy); `absent` points are NaN."""
    base = torch.tensor([[50 + 7 * ((i * 5) % 13 - 6), 10 * i + 5] for i in range(19)], dtype=torch.float32)
    points = base * scale + torch.tensor([dx, dy])
    points[list(absent)] = NAN
    return points


def test_sigmas():
    assert len(KEYPOINT_SIGMAS) == len(KEYPOINT_NAMES) == 19
    assert KEYPOINT_SIGMAS[:17] == pytest.approx([s / 10 for s in COCO_SIGMAS])
    # The hand centres take the wrists' sigma.
    wrists = KEYPOINT_SIGMAS[KEYPOINT_NAMES.index('left_wrist')], KEYPOINT_SIGMAS[KEYPOINT_NAMES.index('right_wrist')]
    assert (KEYPOINT_SIGMAS[KEYPOINT_NAMES.index('left_hand')], KEYPOINT_SIGMAS[KEYPOINT_NAMES.index('right_hand')]) \
        == wrists


def test_oks_of_a_person_with_itself_is_one():
    assert keypoint_oks(_person(), _person()) == pytest.approx(1.0)
    assert keypoint_oks(_person(absent=(0, 5)), _person()) == pytest.approx(1.0)


def test_oks_matches_coco_formula():
    a, b = _person(), _person(dx=4.0)
    area = lambda p: float((p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min()))
    s2 = (area(a) + area(b)) / 2
    want = sum(math.exp(-16.0 / (2 * s2 * (2 * s) ** 2)) for s in KEYPOINT_SIGMAS) / 19
    assert keypoint_oks(a, b) == pytest.approx(want, rel=1e-5)
    assert keypoint_oks(b, a) == pytest.approx(want, rel=1e-5)  # symmetric


def test_oks_falls_with_distance_and_ignores_points_one_side_lacks():
    near, far = keypoint_oks(_person(), _person(dx=3.0)), keypoint_oks(_person(), _person(dx=60.0))
    assert 0.9 < near < 1.0 and far < 0.05
    # Points absent in either person do not count, wherever the other's are.
    moved = _person()
    moved[[0, 1]] += 500.0
    assert keypoint_oks(_person(absent=(0, 1)), moved) == pytest.approx(1.0)


def test_oks_without_shared_points_is_zero():
    assert keypoint_oks(_person(absent=range(10)), _person(absent=range(10, 19))) == 0.0
    assert keypoint_oks(_person(absent=range(19)), _person()) == 0.0


def test_dedup_keeps_the_earlier_person():
    a, a_dup, b = Person(_person()), Person(_person(dx=2.0, dy=1.0)), Person(_person(dx=300.0))
    assert dedup_persons([a, a_dup, b], None) == [a, a_dup, b]
    assert dedup_persons([a, a_dup, b], 0.8) == [a, b]
    assert dedup_persons([b, a, a_dup], 0.8) == [b, a]
    assert dedup_persons([], 0.8) == []


def test_dedup_compares_with_the_kept_persons_only():
    # c is close to the dropped b but not to the kept a: it stays.
    a, b, c = Person(_person()), Person(_person(dx=3.0)), Person(_person(dx=9.0))
    oks_ab, oks_ac, oks_bc = (keypoint_oks(x.points, y.points) for x, y in ((a, b), (a, c), (b, c)))
    t = (oks_ac + min(oks_ab, oks_bc)) / 2
    assert oks_ac < t <= min(oks_ab, oks_bc)
    assert dedup_persons([a, b, c], t) == [a, c]


def test_dedup_keeps_overlapping_people_with_different_poses():
    # Same box, a different pose: two people embracing or a crowd, not a duplicate.
    a = _person()
    b = _person()
    b[:, 0] = b[:, 0].flip(0)
    assert keypoint_oks(a, b) < 0.5
    assert len(dedup_persons([Person(a), Person(b)], 0.5)) == 2


def test_default_threshold():
    # From COCO val2017 through the release API: 0.6 removes the four repeated volleyball players
    # (their lowest OKS is 0.603) while the distinct people it merges stay on their plateau on both release models.
    assert DEDUP_OKS == 0.6
