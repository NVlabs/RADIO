import math

import pytest
import torch

from caption_fixtures import make_tokenizer, stub_tokenizer
from radio.caption.parsers import (
    parse_box, parse_boxes, parse_detections, parse_points, parse_region_caption, parse_text, split_items,
)
from radio.caption.tasks import (
    caption_row, detect_keypoints_row, detect_phrase_prompt, detect_phrase_row, detect_row, ground_prompt, ground_row,
    keypoints_row, region_caption_prompt, region_caption_row,
)
from radio.caption.tokenizer import DET_NOISE, DET_SEP

DIGITS = list(range(100, 110))           # stand-in digit token ids
SEP, EOS, NOISE, ABSENT, WS = 900, 901, 902, 903, 300
NAN = float('nan')
HALF_BIN = 0.5 / 500 + 1e-9               # a bin centre is within half a bin of the binned value


@pytest.fixture(params=['stub', 'mistral'])
def tok(request):
    return make_tokenizer(request.param)


def _seg(digit_str):
    """'037 374' -> stand-in ids: digits map to DIGITS, every other character to token 7."""
    return [DIGITS[int(ch)] if ch.isdigit() else 7 for ch in digit_str]


def _num(v):
    """A 3-digit number as Mistral emits it: a word-start piece, then the digits."""
    return [WS] + [DIGITS[int(c)] for c in f'{v:03d}']


def _close(got, want):
    return len(got) == len(want) and all(abs(g - w) <= HALF_BIN for g, w in zip(got, want))


def _answer(row, prompt):
    """The ids a decoder would generate after `prompt` to reproduce `row`."""
    assert row.ids[:len(prompt)] == prompt
    return row.ids[len(prompt):]


# ---- stand-in ids --------------------------------------------------------------------------------------------

def test_split_items():
    assert split_items([1, SEP, SEP, 2, EOS, 3, SEP], SEP, EOS) == [[1], [], [2]]
    assert split_items([], SEP, EOS) == [[]]


def test_parse_box():
    box = parse_box([7] + _seg('037 374 129 499'), DIGITS)
    assert box == ((37 + .5) / 500, (374 + .5) / 500, (129 + .5) / 500, (499 + .5) / 500)
    assert parse_box(_seg('037 374'), DIGITS) is None                  # early EOS / too few digits: a miss
    assert parse_box(_seg('937 374 129 499'), DIGITS) is None          # a bin >= 500: a miss, not a wild box
    assert parse_box(_seg('037 374 129 499 111'), DIGITS) is not None  # digits after the 12th are ignored


def test_parse_boxes_multi_noise_and_eos():
    seq = (_seg('050 050 200 250') + [SEP]
           + _seg('012 344 311 400') + [NOISE] + [SEP]       # noise-labelled: dropped
           + _seg('100 100 300 300') + [EOS]
           + _seg('499 499 499 499'))                        # after EOS: ignored
    boxes = parse_boxes(seq, DIGITS, SEP, EOS, NOISE)
    assert len(boxes) == 2 and boxes[0] == (50.5 / 500, 50.5 / 500, 200.5 / 500, 250.5 / 500)
    assert parse_boxes([EOS], DIGITS, SEP, EOS, NOISE) == []          # immediate EOS: the no-target answer
    seq2 = _seg('050 050 200 250') + [SEP] + _seg('012 344')           # budget ran out mid-box
    assert len(parse_boxes(seq2, DIGITS, SEP, EOS, NOISE)) == 1


def test_first_box_of_a_cdet_answer():
    seq = _seg('050 050 200 250') + [SEP] + _seg('012 344 400 400') + [EOS]
    assert parse_boxes(seq, DIGITS, SEP, EOS, NOISE)[0] == (50.5 / 500, 50.5 / 500, 200.5 / 500, 250.5 / 500)


def test_parse_points_reads_numbers_and_absent_tokens_per_item():
    seg1 = _num(125) + _num(375) + [WS, ABSENT] + _num(10) + _num(20)      # (125, 375), absent, (10, 20)
    seg2 = _num(1) + _num(2) + _num(3) + _num(4) + _num(5) + _num(6)
    out = parse_points(seg1 + [SEP] + seg2 + [EOS] + _num(999), DIGITS, SEP, EOS, ABSENT, n_points=3)
    assert len(out) == 2 and out[0].shape == (3, 2) and out[0].dtype == torch.float32
    torch.testing.assert_close(out[0][0], torch.tensor([125.5 / 500, 375.5 / 500]))
    assert torch.isnan(out[0][1]).all() and torch.isfinite(out[0][2]).all()
    torch.testing.assert_close(out[1][2], torch.tensor([5.5 / 500, 6.5 / 500]))


def test_parse_points_drops_short_items_and_ignores_extra_points():
    short = _num(1) + _num(2)
    extra = _num(1) + _num(2) + _num(3) + _num(4) + _num(5) + _num(6) + _num(7) + _num(8)
    out = parse_points(short + [SEP] + extra, DIGITS, SEP, EOS, ABSENT, n_points=3)
    assert len(out) == 1 and out[0].shape == (3, 2)
    assert parse_points([EOS], DIGITS, SEP, EOS, ABSENT, n_points=3) == []
    assert parse_points(_num(1) + [ABSENT] + _num(2), DIGITS, SEP, EOS, ABSENT, n_points=2) == []   # inside a point
    (big,) = parse_points(_num(999) + _num(0), DIGITS, SEP, EOS, ABSENT, n_points=1)                 # no range check
    assert big[0, 0].item() == pytest.approx(999.5 / 500)


# ---- text ----------------------------------------------------------------------------------------------------

def test_parse_text_and_region_caption():
    tok = stub_tokenizer()
    ids = tok.encode(' Object : a man in a red shirt ') + [tok.eos_id] + tok.encode('junk')
    assert parse_text(ids, tok) == 'Object : a man in a red shirt'
    assert parse_region_caption(ids, tok) == ('Object', 'a man in a red shirt')
    assert parse_region_caption(tok.encode(' EXIT'), tok) == (None, 'EXIT')              # no EOS: budget ran out
    assert parse_region_caption(tok.encode(' Ratio : 3 to 1'), tok) == (None, 'Ratio : 3 to 1')


# ---- the real formats (stub and Mistral) ---------------------------------------------------------------------

def test_parse_detections_round_trips_a_det_text_row(tok):
    boxes = [(0.1, 0.1, 0.4, 0.5), (0.5, 0.2, 0.9, 0.8), (0.05, 0.6, 0.3, 0.95)]
    phrases = ['EXIT', 'Mozart: Requiem', '42 Main St.']
    row = detect_row(tok, [(b, 'Text', p) for b, p in zip(boxes, phrases)])
    out = parse_detections(row.ids[row.prefix_len:], tok)
    assert [(k, p) for _, k, p in out] == [('Text', p) for p in phrases]
    assert all(_close(b, gt) for (b, _, _), gt in zip(out, boxes))


def test_parse_detections_mixed_kinds_kindless_part_noise_and_cut(tok):
    row = detect_row(tok, [((0.1, 0.1, 0.4, 0.5), 'Text', 'EXIT: now'), ((0.5, 0.2, 0.9, 0.8), 'Object', 'a red car')])
    assert [(k, p) for _, k, p in parse_detections(row.ids[row.prefix_len:], tok)] == [('Text', 'EXIT: now'),
                                                                                      ('Object', 'a red car')]
    ((_, kind, text),) = parse_detections(tok.encode('012 345 067 089 : hello there'), tok)     # no kind stated
    assert kind is None and text == 'hello there'
    ((_, kind, text),) = parse_detections(tok.encode('012 345 067 089 : Part : left hand'), tok)
    assert kind == 'Part' and text == 'left hand'
    ids = tok.encode(f'050 050 200 250 : Object : a dog{DET_SEP}012 344 400 400 : {DET_NOISE}{DET_SEP}100 100 300')
    ((box, kind, text),) = parse_detections(ids, tok)                     # noise and the partial box dropped
    assert (kind, text) == ('Object', 'a dog')
    ((_, _, text),) = parse_detections(tok.encode('050 050 200 250 : Object : a big red'), tok)  # cut by the budget
    assert text == 'a big red'


def test_round_trip_boxes(tok):
    box = (0.0746, 0.75, 0.258, 0.999)
    assert _close(parse_box(_answer(ground_row(tok, 'the dog', box, 'Object'), ground_prompt(tok, 'the dog', 'Object')),
                            tok.digit_ids), box)
    boxes = [(0.1, 0.2, 0.4, 0.7), (0.0, 0.5, 1.0, 1.0), (0.333, 0.25, 0.5, 0.4)]
    ans = _answer(detect_phrase_row(tok, 'person', boxes, 'Object'), detect_phrase_prompt(tok, 'person', 'Object'))
    got = parse_boxes(ans, tok.digit_ids, tok.det_sep_id, tok.eos_id, tok.det_noise_id)
    assert len(got) == 3 and all(_close(g, b) for g, b in zip(got, boxes))
    empty = _answer(detect_phrase_row(tok, 'a red car', []), detect_phrase_prompt(tok, 'a red car'))
    assert empty == [tok.eos_id]
    assert parse_boxes(empty, tok.digit_ids, tok.det_sep_id, tok.eos_id, tok.det_noise_id) == []


def test_round_trip_points(tok):
    p1 = [(NAN, NAN) if i in (0, 9) else (0.01 * i, 1.0 - 0.02 * i) for i in range(19)]
    p2 = [(0.5, 0.3)] * 18 + [(NAN, NAN)]
    for persons, row in (([p1], keypoints_row(tok, p1, 'a man')), ([p1, p2], detect_keypoints_row(tok, [p1, p2]))):
        got = parse_points(row.ids[row.prefix_len:], tok.digit_ids, tok.det_sep_id, tok.eos_id, tok.kpt_absent_id)
        assert len(got) == len(persons)
        for g, want in zip(got, persons):
            want = torch.tensor(want, dtype=torch.float32)
            assert g.shape == (19, 2) and torch.equal(torch.isnan(g), torch.isnan(want))
            ok = ~torch.isnan(want)
            assert ((g[ok] - want[ok]).abs() <= HALF_BIN + 1e-6).all()


def test_round_trip_text(tok):
    text = 'A man in a red shirt stands beside a dog under an EXIT sign.'
    row = caption_row(tok, text)
    assert parse_text(row.ids[row.prefix_len:], tok) == text
    box = (0.1, 0.2, 0.4, 0.7)
    for typed, want in ((True, (None, 'EXIT now')), (False, ('Text', 'EXIT now'))):
        prompt = region_caption_prompt(tok, box, 'Text' if typed else None)
        assert parse_region_caption(_answer(region_caption_row(tok, box, 'EXIT now', 'Text', typed=typed), prompt),
                                    tok) == want
