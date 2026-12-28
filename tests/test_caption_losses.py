# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import math

import pytest
import torch
import torch.nn.functional as F

from caption_fixtures import stub_tokenizer, tiny_caption_decoder
from radio.caption import tasks
from radio.caption.losses import (IGNORE_INDEX, caption_loss, coordinate_loss, coordinate_soft_targets,
                                  token_cross_entropy)
from radseg_fixtures import EMBED_DIM

V = 40
# Token ids of '0'..'9': neither sorted nor contiguous, as in real vocabularies.
DIGIT_IDS = (21, 14, 33, 19, 27, 15, 38, 22, 30, 11)
EOS = 2


def _example(seed=0):
    """Two right-padded rows (T = 9) with coordinate digits; `coords` is aligned with `labels`.

    Row 0 supervises 6 positions: text 5 and 6, the digits 1 (hundreds), 3 (tens) and 7 (units), then EOS.
    Row 1 supervises 4 positions: text 7, the digits 4 (hundreds) and 0 (tens), then EOS.
    """
    D, X = DIGIT_IDS, IGNORE_INDEX
    labels = torch.tensor([[X, 5, 6, D[1], D[3], D[7], EOS, X, X],
                           [X, X, 7, D[4], D[0], EOS, X, X, X]])
    coords = torch.tensor([[-1, -1, -1, 1, 13, 27, -1, -1, -1],
                           [-1, -1, -1, 4, 10, -1, -1, -1, -1]])
    logits = 2 * torch.randn(2, 9, V, generator=torch.Generator().manual_seed(seed))
    return logits, labels, coords


def _reference(logits, labels, coords, **kw):
    """Token by token: CE, or `coordinate_loss` at a coordinate digit; mean per row, then over rows."""
    rows = []
    for b in range(labels.shape[0]):
        terms = []
        for t in range(labels.shape[1]):
            if labels[b, t] == IGNORE_INDEX:
                continue
            if coords[b, t] >= 0:
                c = coords[b, t:t + 1]
                terms.append(coordinate_loss(logits[b, t:t + 1], c % 10, c // 10, DIGIT_IDS, **kw)[0])
            else:
                terms.append(F.cross_entropy(logits[b, t], labels[b, t]))
        rows.append(torch.stack(terms).mean())
    return torch.stack(rows).mean()


def _pad(x, n, value):
    return torch.cat([x, torch.full((x.shape[0], n) + x.shape[2:], value, dtype=x.dtype)], dim=1)


@pytest.mark.parametrize('digit,place,bins,expected', [
    (0, 0, 500, {0: 0.92, 1: 0.08}),            # hundreds: one neighbour
    (4, 0, 500, {3: 0.08, 4: 0.92}),            # hundreds: 5 is not a hundreds digit with 500 bins
    (5, 1, 500, {4: 0.04, 5: 0.92, 6: 0.04}),   # tens
    (9, 2, 500, {8: 0.08, 9: 0.92}),            # units
    (4, 0, 1000, {3: 0.04, 4: 0.92, 5: 0.04}),  # 1000 bins: every hundreds digit is valid
    (0, 0, 100, {0: 1.0}),                      # 100 bins: the hundreds digit is always 0, so no neighbour
])
def test_soft_targets_hand_cases(digit, place, bins, expected):
    want = torch.zeros(1, 10)
    for d, q in expected.items():
        want[0, d] = q
    got = coordinate_soft_targets(torch.tensor([digit]), torch.tensor([place]), eta=0.08, bins=bins)
    torch.testing.assert_close(got, want)


def test_ntl_hand_case():
    """NTL-WAS is sum_d p_d |d - d*| under the softmax of the ten digit logits only. With digit logits log(d + 1),
    p_d = (d + 1) / 55, and for d* = 3 the sum is 185 / 55, at the hundreds place too (all ten digits count).
    The other logits are random and do not change it."""
    rows = 5 * torch.randn(2, V, generator=torch.Generator().manual_seed(1))
    rows[:, list(DIGIT_IDS)] = torch.log(torch.arange(1.0, 11.0))
    digits, places = torch.tensor([3, 3]), torch.tensor([0, 1])
    ntl = (coordinate_loss(rows, digits, places, DIGIT_IDS, ntl_weight=1.0)
           - coordinate_loss(rows, digits, places, DIGIT_IDS, ntl_weight=0.0))
    torch.testing.assert_close(ntl, torch.full((2,), 185 / 55))


def test_coordinate_loss_hand_case():
    """Zero logits: the full-vocabulary soft CE is log(V) for any target that sums to 1, and the uniform digit
    distribution gives NTL = mean_d |d - d*|, 2.7 for d* = 3 and 2.5 for d* = 4."""
    got = coordinate_loss(torch.zeros(2, V), torch.tensor([3, 4]), torch.tensor([0, 1]), DIGIT_IDS)
    torch.testing.assert_close(got, torch.tensor([math.log(V) + 0.15 * 2.7, math.log(V) + 0.15 * 2.5]))


def test_coordinate_loss_is_token_ce_at_eta_zero():
    """With eta = 0 and ntl_weight = 0, the soft CE is the full-vocabulary CE of the digit's token."""
    rows = 3 * torch.randn(5, V, generator=torch.Generator().manual_seed(2))
    digits, places = torch.tensor([0, 4, 9, 7, 8]), torch.tensor([0, 0, 1, 2, 1])
    got = coordinate_loss(rows, digits, places, DIGIT_IDS, eta=0.0, ntl_weight=0.0)
    torch.testing.assert_close(got, F.cross_entropy(rows, torch.tensor(DIGIT_IDS)[digits], reduction='none'))


def test_coordinate_loss_reads_the_soft_targets():
    """Digit 4 at the hundreds place, eta 0.3, no NTL. With 500 bins 4 is the last hundreds digit, so 3 takes all of
    eta; with 1000 bins, 3 and 5 share it. Each target weights the full-vocabulary log-softmax."""
    rows = 3 * torch.randn(1, V, generator=torch.Generator().manual_seed(4))
    logp, D = rows.log_softmax(-1)[0], DIGIT_IDS
    for bins, want in ((500, 0.7 * logp[D[4]] + 0.3 * logp[D[3]]),
                       (1000, 0.7 * logp[D[4]] + 0.15 * logp[D[3]] + 0.15 * logp[D[5]])):
        got = coordinate_loss(rows, torch.tensor([4]), torch.tensor([0]), DIGIT_IDS, eta=0.3, ntl_weight=0.0,
                              bins=bins)
        torch.testing.assert_close(got, -want.reshape(1))


def test_caption_loss_without_coordinates_is_token_ce():
    logits, labels, coords = _example()
    want = torch.stack([F.cross_entropy(logits[b], labels[b], ignore_index=IGNORE_INDEX) for b in range(2)]).mean()
    plain = token_cross_entropy(logits, labels)
    torch.testing.assert_close(plain, want)
    assert torch.equal(caption_loss(logits, labels), plain)
    assert torch.equal(caption_loss(logits, labels, torch.full_like(coords, -1), DIGIT_IDS), plain)
    # Coordinate annotations at unsupervised positions are ignored.
    on_ignored = torch.where(labels == IGNORE_INDEX, 13, -1)
    assert torch.equal(caption_loss(logits, labels, on_ignored, DIGIT_IDS), plain)


def test_coordinate_digits_hand_case():
    """Zero logits: every term is log(V), plus 0.15 * NTL at a digit (uniform NTL 3.7, 2.7, 3.1 for the digits
    1, 3, 7 and 2.5, 4.5 for 4, 0). Each row is averaged first, over 6 and 4 positions."""
    _, labels, coords = _example()
    got = caption_loss(torch.zeros(2, 9, V), labels, coords, DIGIT_IDS)
    want = math.log(V) + 0.15 * ((3.7 + 2.7 + 3.1) / 6 + (2.5 + 4.5) / 4) / 2
    assert got.item() == pytest.approx(want, abs=1e-5)


@pytest.mark.parametrize('kw', [{}, dict(eta=0.3, ntl_weight=0.5, bins=1000)])
def test_caption_loss_matches_token_by_token_reference(kw):
    logits, labels, coords = _example()
    torch.testing.assert_close(caption_loss(logits, labels, coords, DIGIT_IDS, **kw),
                               _reference(logits, labels, coords, **kw))


def test_sequence_loss_is_independent_of_padding_and_batch():
    logits, labels, coords = _example()
    alone = [caption_loss(logits[b:b + 1, :n], labels[b:b + 1, :n], coords[b:b + 1, :n], DIGIT_IDS)
             for b, n in ((0, 7), (1, 6))]
    batch = caption_loss(logits, labels, coords, DIGIT_IDS)
    # Each row weighs the same, whatever its length.
    torch.testing.assert_close(batch, (alone[0] + alone[1]) / 2)
    # Longer padding, and the rows in the other order.
    padded = caption_loss(_pad(logits, 4, 9.0), _pad(labels, 4, IGNORE_INDEX), _pad(coords, 4, -1), DIGIT_IDS)
    torch.testing.assert_close(padded, batch)
    torch.testing.assert_close(caption_loss(logits.flip(0), labels.flip(0), coords.flip(0), DIGIT_IDS), batch)


def test_ignored_labels_contribute_nothing():
    logits, labels, coords = _example()
    base = caption_loss(logits, labels, coords, DIGIT_IDS)
    ignored = (labels == IGNORE_INDEX)[..., None]
    noise = 50 * torch.randn(logits.shape, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(caption_loss(torch.where(ignored, noise, logits), labels, coords, DIGIT_IDS), base)
    # A row without supervised positions is left out of the mean.
    empty = (torch.zeros(1, 9, V), torch.full((1, 9), IGNORE_INDEX), torch.full((1, 9), -1))
    batch = [torch.cat([x, e]) for x, e in zip((logits, labels, coords), empty)]
    torch.testing.assert_close(caption_loss(*batch, DIGIT_IDS), base)
    # Nothing supervised: the loss is zero and backward still runs.
    x = logits.clone().requires_grad_()
    zero = caption_loss(x, torch.full_like(labels, IGNORE_INDEX), coords, DIGIT_IDS)
    zero.backward()
    assert zero.item() == 0.0 and not x.grad.any()


def test_gradients_flow():
    logits, labels, coords = _example()
    x = logits.clone().requires_grad_()
    caption_loss(x, labels, coords, DIGIT_IDS).backward()
    per_position = x.grad.abs().sum(-1)
    supervised = labels != IGNORE_INDEX
    assert torch.isfinite(x.grad).all()
    assert (per_position[supervised] > 0).all() and (per_position[~supervised] == 0).all()
    x64 = logits.double().requires_grad_()
    assert torch.autograd.gradcheck(lambda z: caption_loss(z, labels, coords, DIGIT_IDS), (x64,), fast_mode=True)


def test_the_fine_tuning_chain():
    """Training rows -> shift_for_training -> the decoder, teacher-forced on padded memory -> caption_loss -> backward:
    the loss and every gradient are finite."""
    tok, decoder = stub_tokenizer(), tiny_caption_decoder().train()
    rows = [tasks.caption_row(tok, 'a cat'), tasks.ground_row(tok, 'the cat', (0.1, 0.2, 0.5, 0.6)),
            tasks.detect_phrase_row(tok, 'cat', [(0.1, 0.2, 0.5, 0.6), (0.3, 0.3, 0.4, 0.9)])]
    ids, labels, coords = tasks.shift_for_training(rows)
    memory = torch.randn(3, 8, EMBED_DIM, generator=torch.Generator().manual_seed(0))
    memory_mask = torch.ones(3, 8, dtype=torch.bool)
    memory_mask[0, 6:] = False  # the first image has 6 memory tokens, padded to 8
    loss = caption_loss(decoder(memory, ids, memory_mask), labels, coords, digit_ids=tok.digit_ids)
    loss.backward()
    assert (coords >= 0).any() and torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in decoder.parameters())


@pytest.mark.parametrize('call,match', [
    pytest.param(lambda x, y, c: token_cross_entropy(x[0], y[0]), 'logits must be', id='2d-logits'),
    pytest.param(lambda x, y, c: caption_loss(x, y[:, :-1]), 'labels must be', id='labels-length'),
    pytest.param(lambda x, y, c: caption_loss(x, y, c[:1], DIGIT_IDS), 'coords must be', id='coords-batch'),
    pytest.param(lambda x, y, c: caption_loss(x, y, c), 'digit_ids', id='coords-without-digit-ids'),
    pytest.param(lambda x, y, c: caption_loss(x, y, c, DIGIT_IDS[:9]), 'digit_ids', id='nine-digit-ids'),
    pytest.param(lambda x, y, c: caption_loss(x, y, c, (V,) + DIGIT_IDS[1:]), 'digit_ids', id='id-outside-vocab'),
    pytest.param(lambda x, y, c: coordinate_loss(x[0], torch.tensor([1, 2]), torch.tensor([0, 1]), DIGIT_IDS),
                 'digits', id='rows-vs-digits'),
    pytest.param(lambda x, y, c: coordinate_soft_targets(torch.tensor([1, 2]), torch.tensor([0])), 'places',
                 id='digits-vs-places'),
    pytest.param(lambda x, y, c: coordinate_soft_targets(torch.tensor([1]), torch.tensor([0]), eta=1.5), 'eta',
                 id='eta'),
    pytest.param(lambda x, y, c: coordinate_loss(x[0, :1], torch.tensor([1]), torch.tensor([0]), DIGIT_IDS,
                                                 ntl_weight=-1.0), 'ntl_weight', id='ntl-weight'),
    pytest.param(lambda x, y, c: coordinate_soft_targets(torch.tensor([1]), torch.tensor([0]), bins=1001), 'bins',
                 id='bins'),
])
def test_bad_inputs_raise(call, match):
    with pytest.raises(ValueError, match=match):
        call(*_example())


def test_unshifted_coords_raise():
    """coords left in the input frame (row.coords[:-1] instead of row.coords[1:]) sit one position early, where the
    label is not the annotated digit's token."""
    logits, labels, coords = _example()
    unshifted = torch.cat([torch.full((2, 1), -1), coords[:, :-1]], dim=1)
    with pytest.raises(ValueError, match='shift_for_training'):
        caption_loss(logits, labels, unshifted, DIGIT_IDS)
