import importlib.util
from pathlib import Path

import pytest

# Load the helper by path: importing the `examples/common` package pulls in the model loader and its deps.
_path = Path(__file__).resolve().parents[1] / 'examples' / 'common' / 'model_kwargs.py'
_spec = importlib.util.spec_from_file_location('example_model_kwargs', _path)
model_kwargs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model_kwargs)


def test_values_are_literals_or_strings():
    pairs = ['pos_embed_mode=crop', 'vitdet_window_size=16', 'use_ema=False', 'neck=None', 'size=(2, 3)', 'tag=a=b']
    assert model_kwargs.parse_model_kwargs(pairs) == {
        'pos_embed_mode': 'crop', 'vitdet_window_size': 16, 'use_ema': False, 'neck': None, 'size': (2, 3),
        'tag': 'a=b',
    }


def test_no_pairs():
    assert model_kwargs.parse_model_kwargs() == {}
    assert model_kwargs.parse_model_kwargs(None) == {}
    assert model_kwargs.parse_model_kwargs([]) == {}


@pytest.mark.parametrize('bad', ['novalue', '=crop'])
def test_malformed_pair_raises(bad):
    with pytest.raises(ValueError, match='KEY=VALUE'):
        model_kwargs.parse_model_kwargs([bad])
