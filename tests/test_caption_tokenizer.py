import ast
import sys
import types
from pathlib import Path

import pytest

from caption_fixtures import (
    STUB_TOKEN_IDS, STUB_VOCAB_SIZE, StubHFTokenizer, make_tokenizer, real_tokenizer, stub_tokenizer,
)
from radio.caption import tokenizer
from radio.caption.tokenizer import MISTRAL_7B_TOKEN_IDS, CaptionTokenizer


@pytest.fixture(params=['stub', 'mistral'])
def tok(request):
    return make_tokenizer(request.param)


def test_stub_token_ids_are_small_and_distinct():
    tok = stub_tokenizer()
    assert tok.token_ids() == STUB_TOKEN_IDS
    ids = [tok.bos_id, tok.eos_id, tok.det_sep_id, tok.det_noise_id, tok.kpt_absent_id, *tok.digit_ids]
    assert len(set(ids)) == len(ids) and max(ids) < STUB_VOCAB_SIZE <= 256
    assert tok.encode('Cap: 037') == [tok.encode(c)[0] for c in 'Cap: 037']


def test_mistral_token_ids():
    tok = real_tokenizer()
    assert tok.token_ids() == MISTRAL_7B_TOKEN_IDS
    tok.check_token_ids(MISTRAL_7B_TOKEN_IDS)
    # Mistral splits digits: '037' -> word-start piece, 0, 3, 7
    assert tok.encode('037')[-3:] == [tok.digit_ids[0], tok.digit_ids[3], tok.digit_ids[7]]
    assert tok.encode('кот ไทย 猫').count(0) == 0           # byte fallback: never <unk>


def test_encode_with_offsets_locates_every_digit(tok):
    text = 'a dog : 037 374\x1e129 499'
    ids, offsets = tok.encode_with_offsets(text)
    assert ids == tok.encode(text) and len(offsets) == len(ids)
    digits = [(t, s) for t, (s, _) in zip(ids, offsets) if t in tok.digit_ids]
    assert ''.join(text[s] for _, s in digits) == '037374129499'
    assert all(text[s] == str(tok.digit_ids.index(t)) for t, s in digits)
    assert tok.decode(tok.encode('a dog : 037')).strip() == 'a dog : 037'


def test_check_token_ids_names_every_mismatch():
    tok = stub_tokenizer()
    tok.check_token_ids(dict(STUB_TOKEN_IDS, digits=list(STUB_TOKEN_IDS['digits'])))   # lists as stored in YAML
    with pytest.raises(ValueError) as e:
        tok.check_token_ids(MISTRAL_7B_TOKEN_IDS)
    msg = str(e.value)
    assert all(k in msg for k in ('det_sep', 'det_noise', 'kpt_absent', 'digits')) and 'bos' not in msg
    with pytest.raises(ValueError, match='eos'):
        tok.check_token_ids({k: v for k, v in STUB_TOKEN_IDS.items() if k != 'eos'})


def test_from_pretrained_imports_transformers_lazily_and_passes_kwargs(monkeypatch):
    calls = []

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))
            return StubHFTokenizer()

    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoTokenizer=AutoTokenizer))
    tok = CaptionTokenizer.from_pretrained(local_files_only=True, revision='abc')
    assert calls == [('mistralai/Mistral-7B-v0.1', {'local_files_only': True, 'revision': 'abc'})]
    assert tok.token_ids() == STUB_TOKEN_IDS


def test_slow_tokenizer_is_rejected():
    slow = StubHFTokenizer()
    slow.is_fast = False
    with pytest.raises(ValueError, match='fast tokenizer'):
        CaptionTokenizer(slow)


def _import_time_modules(tree):
    """Top-level names of the absolute imports that run at import time (outside function bodies)."""
    names, stack = set(), list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            names |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split('.')[0])
        stack.extend(ast.iter_child_nodes(node))
    return names


def test_caption_package_imports_only_stdlib_numpy_torch_timm_and_radio():
    probe = 'import scipy.linalg\nclass A:\n    from transformers import X\n    def f(self):\n        import mmseg\n'
    assert _import_time_modules(ast.parse(probe)) == {'scipy', 'transformers'}
    allowed = set(sys.stdlib_module_names) | {'numpy', 'torch', 'timm', 'radio'}
    for path in sorted(Path(tokenizer.__file__).parent.glob('*.py')):
        extra = _import_time_modules(ast.parse(path.read_text())) - allowed
        assert not extra, f'radio/caption/{path.name} imports {sorted(extra)} at import time'
