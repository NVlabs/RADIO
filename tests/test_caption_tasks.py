import pytest

from caption_fixtures import make_tokenizer, stub_tokenizer
from radio.caption.tasks import (
    KEYPOINT_NAMES, KINDS, MAX_NEW_TOKENS, TASK_MAX_LEN_KEY, TASKS, bin_coord, caption_prompt, check_kind,
    detect_keypoints_prompt, detect_phrase_prompt, detect_prompt, format_box, format_points, ground_prompt,
    keypoints_prompt, region_caption_prompt, scrub_detection_query, scrub_keypoint_query, to_pixels, to_unit,
)
from radio.caption.tokenizer import DET_SEP, KPT_ABSENT

NAN = float('nan')
MAN = (0.1, 0.2, 0.4, 0.7)                                       # '050 100 200 350'
POINTS = [(NAN, NAN)] * 3 + [(0.25, 0.75)] * 16                 # the first three absent


@pytest.fixture(params=['stub', 'mistral'])
def tok(request):
    return make_tokenizer(request.param)


def test_bin_and_format():
    assert bin_coord(0.0) == 0 and bin_coord(1.0) == 499 and bin_coord(0.75) == 375      # clamped, never 500
    assert [bin_coord(v) for v in (-0.01, 0.0019, 0.002, 0.999, 1.2)] == [0, 0, 1, 499, 499]
    assert format_box([0.075, 0.749, 0.259, 1.0]) == '037 374 129 499'
    assert format_points(POINTS) == ' '.join([KPT_ABSENT] * 3 + ['125 375'] * 16)
    with pytest.raises(ValueError):
        format_box((0.1, 0.2, 0.3))
    with pytest.raises(ValueError):
        format_points(POINTS[:17])


def test_unit_and_pixel_coordinates_use_the_long_edge():
    hw = (200, 100)                                          # H = 200, W = 100
    assert to_pixels((0.1, 0.2, 0.5, 0.4), hw) == (20.0, 40.0, 100.0, 80.0)
    assert to_unit((20.0, 40.0, 100.0, 80.0), hw) == (0.1, 0.2, 0.5, 0.4)


def test_scrubbing():
    assert scrub_keypoint_query('man (left)') == 'man left'
    assert scrub_keypoint_query('a(b)c') == 'a b c'
    assert scrub_keypoint_query('x\x1ey\x1fz\x1dw') == 'x y z w'
    assert scrub_keypoint_query('tab\there\nnl') == 'tab here nl'
    assert scrub_keypoint_query('  spaced   out  ') == 'spaced out'
    assert scrub_detection_query('x\x1ey\x1fz(w)') == 'x y z(w)'          # parentheses and inner spacing kept
    assert scrub_detection_query('  two  spaces ') == 'two  spaces'


def test_check_kind():
    assert [check_kind(k) for k in KINDS] == list(KINDS) and check_kind(None) is None
    with pytest.raises(ValueError, match='Unknown kind'):
        check_kind('object')


def test_task_tables():
    assert set(MAX_NEW_TOKENS) == set(TASK_MAX_LEN_KEY) == set(TASKS) and len(KEYPOINT_NAMES) == 19
    # detect_keypoints: 2048 (back from 4096, which lowered COCO keypoint AP); it stops after about 13 fully visible
    # people.
    assert MAX_NEW_TOKENS == {'caption': 4096, 'ground': 20, 'region_caption': 4096, 'detect': 2048,
                              'detect_phrase': 1024, 'keypoints': 1024, 'detect_keypoints': 2048}


def test_prompts_are_the_training_prefixes():
    tok = stub_tokenizer()            # one token per character, so a decode shows the exact prompt string
    prompts = {
        '<s>Cap:': caption_prompt(tok),
        '<s>ARef:a dog :': ground_prompt(tok, '  a dog '),
        '<s>ARef(Text):EXIT :': ground_prompt(tok, 'EXIT', 'Text'),
        '<s>GCap:050 100 200 350 :': region_caption_prompt(tok, MAN),
        '<s>GCap(Object):050 100 200 350 :': region_caption_prompt(tok, MAN, 'Object'),
        '<s>Det:': detect_prompt(tok),
        '<s>CDet: a dog :': detect_phrase_prompt(tok, f'a{DET_SEP}dog '),
        '<s>CDet(Object): a man (left) :': detect_phrase_prompt(tok, 'a man (left)', 'Object'),
        '<s>Kpt:': keypoints_prompt(tok),
        '<s>Kpt(a man left):': keypoints_prompt(tok, ' a man (left)'),
        '<s>Kpt-Det:': detect_keypoints_prompt(tok, '  '),
        '<s>Kpt-Det(person):': detect_keypoints_prompt(tok, 'person'),
    }
    for text, prompt in prompts.items():
        assert tok.decode(prompt) == text


def test_ground_prompt_is_a_prefix_of_the_training_body(tok):
    # The decode prompt must be exactly the leading tokens of the body '{phrase} : {box}', and the answer opens
    # with the word-start piece or a digit.
    for phrase in ('zebra in the middle', 'guy in a red 4x4 truck', 'left'):
        prompt = ground_prompt(tok, phrase)
        full = [tok.bos_id] + tok.encode('ARef:') + tok.encode(f'{phrase} : 037 374 129 499')
        assert prompt == full[:len(prompt)]
        assert full[len(prompt)] in tok.digit_ids or full[len(prompt)] == tok.encode(' 0')[0]


def test_typed_and_cdet_prompts_follow_the_training_assembly(tok):
    expr = 'guy in a red 4x4 truck'
    full = [tok.bos_id] + tok.encode('ARef(Object):') + tok.encode(f'{expr} : 037 374 129 499')
    p = ground_prompt(tok, expr, 'Object')
    assert p == full[:len(p)] and len(p) > len(tok.encode('ARef(Object):')) + 1
    assert ground_prompt(tok, expr) == [tok.bos_id] + tok.encode('ARef:') + tok.encode(f'{expr} :')
    assert detect_phrase_prompt(tok, expr) == [tok.bos_id] + tok.encode(f'CDet: {expr} :')
    assert detect_phrase_prompt(tok, expr, 'Object') == [tok.bos_id] + tok.encode(f'CDet(Object): {expr} :')
    box = [tok.bos_id] + tok.encode('GCap(Text):') + tok.encode('050 100 200 350 : EXIT')
    p = region_caption_prompt(tok, MAN, 'Text')
    assert p == box[:len(p)] and len(p) < len(box)


def test_prompt_input_checks():
    tok = stub_tokenizer()
    with pytest.raises(ValueError):
        ground_prompt(tok, '   ')
    with pytest.raises(TypeError):
        ground_prompt(tok, None)
    with pytest.raises(ValueError):
        detect_phrase_prompt(tok, f' {DET_SEP} ')                 # scrubs to nothing
    with pytest.raises(ValueError, match='Unknown kind'):
        region_caption_prompt(tok, MAN, 'object')
    with pytest.raises(TypeError):
        keypoints_prompt(tok, 3)
