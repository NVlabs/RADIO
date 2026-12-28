import pytest
import torch
import torch.nn.functional as F

from radio.radseg import OPENAI_IMAGENET_TEMPLATES, default_text_adaptor, encode_labels, encode_prompts
from radseg_fixtures import stub_text_adaptor
from radseg_reference import encode_labels as ref_encode_labels, openai_imagenet_template

CLIP = {'name': 'clip', 'type': 'open_clip', 'model': 'ViT-H-14-378-quickgelu'}
SIGLIP = {'name': 'siglip', 'type': 'open_clip', 'model': 'ViT-SO400M-14-SigLIP-384'}
SIGLIP2 = {'name': 'siglip2', 'type': 'siglip2', 'model': 'siglip2-so400m'}
DINO = {'name': 'dino_v2', 'type': 'dino_v2'}


def test_templates_match_reference():
    assert [t.format('cat') for t in OPENAI_IMAGENET_TEMPLATES] == [t('cat') for t in openai_imagenet_template]


@pytest.mark.parametrize('teachers,expected', [
    ([CLIP, SIGLIP2, DINO], 'siglip2'),
    ([CLIP, SIGLIP, DINO], 'siglip'),
    ([CLIP, DINO], 'clip'),
    ([dict(SIGLIP2, use_summary=False), CLIP], 'clip'),
])
def test_default_text_adaptor(teachers, expected):
    assert default_text_adaptor(teachers) == expected


def test_no_text_teacher_raises():
    with pytest.raises(ValueError, match='No text-capable teacher'):
        default_text_adaptor([DINO, dict(SIGLIP2, use_summary=False)])


def test_prompts_are_unit_norm():
    emb = encode_prompts(stub_text_adaptor(), ['a photo of a cat.', 'a dog'])
    assert emb.shape == (2, 32) and emb.dtype == torch.float32
    torch.testing.assert_close(emb.norm(dim=-1), torch.ones(2))


def test_labels_match_reference_direction():
    adaptor = stub_text_adaptor()
    got = encode_labels(adaptor, ['cat', 'base-cabinet'])
    exp = ref_encode_labels(adaptor, ['cat', 'base-cabinet'])
    torch.testing.assert_close(got, F.normalize(exp, dim=-1), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got.norm(dim=-1), torch.ones(2))


@pytest.mark.parametrize('bad,exc', [('cat', TypeError), ([], ValueError)])
def test_label_input_checks(bad, exc):
    with pytest.raises(exc):
        encode_labels(stub_text_adaptor(), bad)
