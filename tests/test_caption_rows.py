import pytest
import torch

from caption_fixtures import make_tokenizer, stub_tokenizer
from radio.caption.tasks import (
    caption_prompt, caption_row, detect_keypoints_prompt, detect_keypoints_row, detect_phrase_prompt, detect_phrase_row,
    detect_prompt, detect_row, ground_prompt, ground_row, keypoints_prompt, keypoints_row, region_caption_prompt,
    region_caption_row, shift_for_training,
)
from radio.caption.tokenizer import DET_NOISE, DET_SEP, KPT_ABSENT

NAN = float('nan')
MAN, EXIT, DOG = (0.1, 0.2, 0.4, 0.7), (0.55, 0.05, 0.7, 0.12), (0.45, 0.5, 0.6, 0.66)
POINTS = [(NAN, NAN)] * 3 + [(0.25, 0.75)] * 16                 # the first three absent
POINTS_TEXT = ' '.join([KPT_ABSENT] * 3 + ['125 375'] * 16)
PERSON2 = [(0.5, 0.25)] * 19
PHRASES = ('a man in a red shirt', 'guy in a red 4x4 truck', 'EXIT: now', 'left', 'café au lait', 'man (left) of it')


@pytest.fixture(params=['stub', 'mistral'])
def tok(request):
    return make_tokenizer(request.param)


def _decoded(tok, row):
    return tok.decode(row.ids[:row.prefix_len]), tok.decode(row.ids[row.prefix_len:])


def test_rows_match_the_training_formats():
    tok = stub_tokenizer()            # one token per character, so a decode shows the exact training string
    man = 'a man in a red shirt'
    rows = {
        'cap': caption_row(tok, 'A man in a red shirt stands beside a dog under an EXIT sign.'),
        'aref': ground_row(tok, man, MAN),
        'aref typed': ground_row(tok, 'EXIT', EXIT, 'Text'),
        'gcap': region_caption_row(tok, MAN, man, 'Object', typed=False),
        'gcap typed': region_caption_row(tok, EXIT, 'EXIT', 'Text'),
        'det': detect_row(tok, [(MAN, 'Object', man), (DOG, None, 'a dog'), (EXIT, 'Text', 'EXIT')]),
        'cdet': detect_phrase_row(tok, 'a dog', [DOG]),
        'cdet typed': detect_phrase_row(tok, man, [MAN], 'Object'),
        'cdet multi': detect_phrase_row(tok, 'person', [MAN, DOG]),
        'cdet empty': detect_phrase_row(tok, 'a red car', [], 'Object'),
        'kpt': keypoints_row(tok, POINTS),
        'kpt query': keypoints_row(tok, POINTS, man),
        'kdet': detect_keypoints_row(tok, [POINTS, PERSON2]),
        'kdet query': detect_keypoints_row(tok, [POINTS], 'man (left)'),
    }
    expected = {
        'cap': ('Cap:', 'A man in a red shirt stands beside a dog under an EXIT sign.'),
        'aref': ('ARef:', 'a man in a red shirt : 050 100 200 350'),
        'aref typed': ('ARef(Text):', 'EXIT : 275 025 350 060'),
        'gcap': ('GCap:', '050 100 200 350 : Object : a man in a red shirt'),
        'gcap typed': ('GCap(Text):', '275 025 350 060 : EXIT'),
        'det': ('Det:', '050 100 200 350 : Object : a man in a red shirt\x1e225 250 300 330 : Object : a dog'
                        '\x1e275 025 350 060 : Text : EXIT'),
        'cdet': ('CDet: a dog :', '225 250 300 330'),
        'cdet typed': ('CDet(Object): a man in a red shirt :', '050 100 200 350'),
        'cdet multi': ('CDet: person :', '050 100 200 350\x1e225 250 300 330'),
        'cdet empty': ('CDet(Object): a red car :', ''),
        'kpt': ('Kpt:', POINTS_TEXT),
        'kpt query': ('Kpt(a man in a red shirt):', POINTS_TEXT),
        'kdet': ('Kpt-Det:', POINTS_TEXT + DET_SEP + ' '.join(['250 125'] * 19)),
        'kdet query': ('Kpt-Det(man left):', POINTS_TEXT),
    }
    for name, row in rows.items():
        prefix, body = expected[name]
        assert _decoded(tok, row) == ('<s>' + prefix, body + '</s>'), name
        assert len(row.ids) == len(row.coords)


@pytest.mark.parametrize('typed', [False, True])
def test_prompt_is_a_token_prefix_of_the_row(tok, typed):
    kind = 'Object' if typed else None
    pairs = [('caption', caption_prompt(tok), caption_row(tok, 'A dog on a red sofa.')),
             ('detect', detect_prompt(tok), detect_row(tok, [(MAN, kind, PHRASES[0]), (DOG, 'Text', 'EXIT')]))]
    for phrase in PHRASES:
        pairs += [
            ('ground', ground_prompt(tok, phrase, kind), ground_row(tok, phrase, MAN, kind)),
            ('region_caption', region_caption_prompt(tok, MAN, kind),
             region_caption_row(tok, MAN, phrase, 'Object', typed=typed)),
            ('detect_phrase', detect_phrase_prompt(tok, phrase, kind),
             detect_phrase_row(tok, phrase, [MAN, DOG], kind)),
            ('detect_phrase', detect_phrase_prompt(tok, phrase, kind), detect_phrase_row(tok, phrase, [], kind)),
        ]
        query = phrase if typed else None              # Kpt / Kpt-Det: a query instead of a kind
        pairs += [
            ('keypoints', keypoints_prompt(tok, query), keypoints_row(tok, POINTS, query)),
            ('detect_keypoints', detect_keypoints_prompt(tok, query),
             detect_keypoints_row(tok, [POINTS, PERSON2], query)),
        ]
    for task, prompt, row in pairs:
        assert row.ids[:len(prompt)] == prompt, (task, typed)
        if task in ('ground', 'region_caption'):     # the prompt ends inside the body
            assert len(prompt) > row.prefix_len, task
        else:
            assert len(prompt) == row.prefix_len, task


def test_typed_prefix_is_the_unsupervised_prefix(tok):
    rows = {'ARef(Text):': ground_row(tok, 'Related Work', MAN, 'Text'),
            'GCap(Text):': region_caption_row(tok, MAN, 'Related Work', 'Text'),
            'CDet(Text): Related Work :': detect_phrase_row(tok, 'Related Work', [MAN], 'Text'),
            'Det:': detect_row(tok, [(MAN, 'Text', 'Related Work')])}
    for prefix, row in rows.items():
        assert row.ids[:row.prefix_len] == [tok.bos_id] + tok.encode(prefix), prefix
    assert ' : Text : ' not in tok.decode(rows['GCap(Text):'].ids)          # typed GCap: no kind in the body
    assert ' : Text : Related Work' in tok.decode(rows['Det:'].ids)         # Det states the kind per item


@pytest.mark.parametrize('typed', [False, True])
def test_untyped_region_caption_states_the_kind(tok, typed):
    text = tok.decode(region_caption_row(tok, EXIT, 'EXIT', 'Text', typed=typed).ids)
    assert (' : Text : EXIT' in text) == (not typed)


def test_keypoint_rows(tok):
    for query, prefix in ((None, 'Kpt:'), ('a man in blue', 'Kpt(a man in blue):'), ('  ', 'Kpt:')):
        row = keypoints_row(tok, PERSON2, query)
        assert row.ids[:row.prefix_len] == [tok.bos_id] + tok.encode(prefix) and row.ids[-1] == tok.eos_id
        assert sum(c >= 0 for c in row.coords) == 19 * 6      # 19 points x 2 numbers x 3 digits
    row = keypoints_row(tok, [(NAN, NAN) if i in (9, 10) else (0.3, 0.6) for i in range(19)])
    assert row.ids.count(tok.kpt_absent_id) == 2                                # both wrists absent
    assert sum(c >= 0 for c in row.coords) == 17 * 6
    assert all(c == -1 for t, c in zip(row.ids, row.coords) if t == tok.kpt_absent_id)


def test_detect_keypoints_row_skips_persons_without_points(tok):
    absent = [(NAN, NAN)] * 19
    row = detect_keypoints_row(tok, [absent, PERSON2, absent])
    assert row.ids == detect_keypoints_row(tok, [PERSON2]).ids and row.ids.count(tok.det_sep_id) == 0
    assert detect_keypoints_row(tok, [PERSON2, POINTS]).ids.count(tok.det_sep_id) == 1
    with pytest.raises(ValueError):
        detect_keypoints_row(tok, [absent])


def test_coordinate_annotation_covers_box_digits_only(tok):
    one_box = [0, 15, 20, 1, 10, 20, 2, 10, 20, 3, 15, 20]          # '050 100 200 350': place * 10 + digit
    row = ground_row(tok, '2 dogs and 3 cats', MAN)
    assert [c for c in row.coords if c >= 0] == one_box
    row = detect_row(tok, [(MAN, None, '42 Main St.'), (MAN, 'Text', '7')])
    assert [c for c in row.coords if c >= 0] == one_box * 2
    row = detect_phrase_row(tok, '3 cats', [MAN, MAN, MAN])
    assert [c for c in row.coords if c >= 0] == one_box * 3
    assert all(c == -1 for c in caption_row(tok, 'At 10:30, 2 dogs.').coords)


def test_detect_row_scrubs_phrases_and_defaults_the_kind():
    tok = stub_tokenizer()
    row = detect_row(tok, [(MAN, None, f' a{DET_SEP}b{DET_NOISE}c ')])
    assert _decoded(tok, row)[1] == '050 100 200 350 : Object : a b c</s>'


def test_row_input_checks():
    tok = stub_tokenizer()
    with pytest.raises(ValueError, match='Unknown kind'):
        ground_row(tok, 'a dog', MAN, 'object')
    with pytest.raises(ValueError, match='needs a kind'):
        region_caption_row(tok, MAN, 'a dog', None)
    with pytest.raises(ValueError):
        caption_row(tok, ' ')
    with pytest.raises(ValueError):
        detect_row(tok, [])
    with pytest.raises(ValueError):
        keypoints_row(tok, [(NAN, NAN)] * 19)


def test_shift_for_training():
    tok = stub_tokenizer()
    short, long = detect_phrase_row(tok, 'a red car', []), ground_row(tok, 'dog', MAN)
    inputs, labels, coords = shift_for_training([short, long], pad_id=0)
    T = len(long.ids) - 1
    assert inputs.shape == labels.shape == coords.shape == (2, T) and inputs.dtype == torch.long
    assert inputs[1].tolist() == long.ids[:-1]
    assert labels[1].tolist() == [-100] * (long.prefix_len - 1) + long.ids[long.prefix_len:]
    assert coords[1].tolist() == long.coords[1:]
    n = len(short.ids) - 1                                   # the CDet negative supervises only its EOS
    assert inputs[0].tolist() == short.ids[:-1] + [0] * (T - n)
    assert labels[0].tolist() == [-100] * (n - 1) + [tok.eos_id] + [-100] * (T - n)
    assert coords[0].tolist() == [-1] * T
    with pytest.raises(ValueError):
        shift_for_training([])
