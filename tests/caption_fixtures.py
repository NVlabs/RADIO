"""Caption-decoder test fixtures: a character-level stand-in for the HF tokenizer, the cached real tokenizer, tiny
captioner parts for the tiny RADIO model of radseg_fixtures, every task once with a check of its result type
(`TASK_CHECKS`), scripted answers with boxes and a person for segment=True (`segment_requests`), and a tiny checkpoint
for radio_captioner.

Importable without transformers. The stub's ids:
- 0 `<unk>` (every character outside the table), 1 `<s>`, 2 `</s>`;
- 3..97 printable ASCII ' '..'~', so the digits '0'..'9' are 19..28;
- 98 KPT_ABSENT, 99 DET_SEP, 100 DET_NOISE.
"""
import functools
from argparse import Namespace

import pytest
import torch

from radio.adaptor_generic import GenericAdaptor
from radio.caption import tasks
from radio.caption.captioner import Box, Detection, Person, RegionCaption
from radio.caption.decoder import CaptionDecoder, CaptionDecoderConfig
from radio.caption.tokenizer import DET_NOISE, DET_SEP, KPT_ABSENT, TOKENIZER_NAME, CaptionTokenizer
from radio.sam import RADIOSamDecoder
from radseg_fixtures import EMBED_DIM, adaptor_state, tiny_checkpoint

_SPECIAL = ('<unk>', '<s>', '</s>')
_CHARS = tuple(chr(c) for c in range(0x20, 0x7f)) + (KPT_ABSENT, DET_SEP, DET_NOISE)
STUB_VOCAB_SIZE = len(_SPECIAL) + len(_CHARS)    # 101
STUB_TOKEN_IDS = {'bos': 1, 'eos': 2, 'det_sep': 99, 'det_noise': 100, 'kpt_absent': 98,
                  'digits': tuple(range(19, 29))}


class StubHFTokenizer:
    """The subset of a fast HF tokenizer that CaptionTokenizer uses: one token per character, deterministic."""
    is_fast = True
    unk_token_id, bos_token_id, eos_token_id = 0, 1, 2

    def __init__(self):
        self._pieces = _SPECIAL + _CHARS
        self._ids = {piece: i for i, piece in enumerate(self._pieces)}

    def _encode(self, text, add_special_tokens):
        ids = [self._ids.get(c, self.unk_token_id) for c in text]
        offsets = [(i, i + 1) for i in range(len(text))]
        if add_special_tokens:
            return [self.bos_token_id] + ids, [(0, 0)] + offsets
        return ids, offsets

    def encode(self, text, add_special_tokens=False):
        return self._encode(text, add_special_tokens)[0]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = self._encode(text, add_special_tokens)
        out = {'input_ids': ids}
        if return_offsets_mapping:
            out['offset_mapping'] = offsets
        return out

    def decode(self, ids):
        return ''.join(self._pieces[int(i)] for i in ids)

    def convert_tokens_to_ids(self, token):
        return self._ids.get(token, self.unk_token_id)


def stub_tokenizer() -> CaptionTokenizer:
    return CaptionTokenizer(StubHFTokenizer())


@functools.lru_cache(maxsize=None)
def _cached_real_tokenizer() -> CaptionTokenizer:
    return CaptionTokenizer.from_pretrained(TOKENIZER_NAME, local_files_only=True)


def real_tokenizer() -> CaptionTokenizer:
    """The Mistral-7B tokenizer from the local HF cache (never downloaded); skips the calling test without it."""
    try:
        return _cached_real_tokenizer()
    except (ImportError, OSError) as e:
        pytest.skip(f'{TOKENIZER_NAME} tokenizer not available offline ({type(e).__name__})')


def make_tokenizer(name: str) -> CaptionTokenizer:
    """'stub' or 'mistral' (skips when the real tokenizer is not cached)."""
    return stub_tokenizer() if name == 'stub' else real_tokenizer()


# ---- tiny captioner parts, for tiny_radio's 192-d tokens and the stub tokenizer ----------------------------------

TINY_DECODER = dict(dim=32, depth=2, num_heads=4)


def tiny_caption_decoder(seed: int = 0, **config) -> CaptionDecoder:
    """TINY_DECODER on EMBED_DIM memory with the stub vocabulary; `config` overrides CaptionDecoderConfig fields.
    Seeded random LayerNorms and head (the default init zeroes the head)."""
    torch.manual_seed(seed)
    decoder = CaptionDecoder(CaptionDecoderConfig(**{**TINY_DECODER, 'memory_dim': EMBED_DIM,
                                                     'vocab_size': STUB_VOCAB_SIZE, **config}))
    with torch.no_grad():
        for module in decoder.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.normal_(1.0, 0.1)
                module.bias.normal_(0.0, 0.1)
        decoder.lm_head.weight.normal_(0.0, 0.5)
    return decoder.eval()


# in_chans: the 16-d `sam` feature head of `adaptor_state`. num_heads is SAM's 8, the RADIOSamDecoder default.
TINY_SAM = dict(in_chans=16, embed_dim=32, mlp_dim=64, num_heads=8, depth=2, mask_in_chans=8, iou_head_depth=3,
                iou_head_hidden_dim=16)


def tiny_sam_decoder(seed: int = 0) -> RADIOSamDecoder:
    """TINY_SAM with the default init plus seeded noise."""
    torch.manual_seed(seed)
    decoder = RADIOSamDecoder(**TINY_SAM)
    with torch.no_grad():
        for p in decoder.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return decoder.eval()


def tiny_sam_adaptor(seed: int = 0) -> GenericAdaptor:
    """A `sam` teacher's adaptor: no summary head, and the 16-d feature head of `adaptor_state(seed)`."""
    return GenericAdaptor(Namespace(mlp_version='v2'), None, adaptor_state(seed, with_summary=False))


# ---- every task once, with a check of its documented result type ---------------------------------------------------

TASK_CHECKS = [  # (task, arguments, the check)
    ('caption', {}, lambda r: isinstance(r, str)),
    ('ground', dict(phrase='the cat'), lambda r: r is None or isinstance(r, Box)),
    ('region_caption', dict(box=(4.0, 4.0, 20.0, 30.0)),
     lambda r: isinstance(r, RegionCaption) and isinstance(r.text, str)),
    ('detect', {}, lambda r: isinstance(r, list) and all(isinstance(d, Detection) for d in r)),
    ('detect_phrase', dict(query='cat'), lambda r: isinstance(r, list) and all(isinstance(b, Box) for b in r)),
    ('keypoints', dict(query='man'),
     lambda r: r is None or (isinstance(r, Person) and r.points.dtype == torch.float32 and not r.points.is_cuda)),
    ('detect_keypoints', {}, lambda r: isinstance(r, list) and all(
        isinstance(p, Person) and p.points.dtype == torch.float32 and not p.points.is_cuda for p in r)),
]


def segment_requests():
    """(task, arguments, scripted answer ids) for segment=True with the stub tokenizer: answers with two boxes, one
    box, and a person whose first two keypoints are absent. Coordinates are bin centres, which survive binning and
    parsing exactly."""
    tok = stub_tokenizer()

    def unit(*bins):
        return tuple((b + 0.5) / tasks.COORD_BINS for b in bins)

    boxes = [unit(5, 5, 50, 50), unit(60, 70, 300, 200)]
    points = torch.tensor([unit(10 * i, 20 * i) for i in range(19)])
    points[[0, 1]] = float('nan')
    requests = [
        ('detect_phrase', dict(query='cat'), tasks.detect_phrase_row(tok, 'cat', boxes),
         tasks.detect_phrase_prompt(tok, 'cat')),
        ('ground', dict(phrase='cat'), tasks.ground_row(tok, 'cat', boxes[1]), tasks.ground_prompt(tok, 'cat')),
        ('detect_keypoints', {}, tasks.detect_keypoints_row(tok, [points]), tasks.detect_keypoints_prompt(tok)),
    ]
    assert all(row.ids[:len(prompt)] == prompt for _, _, row, prompt in requests)
    return [(task, args, row.ids[len(prompt):]) for task, args, row, prompt in requests]


# ---- a tiny checkpoint for hubconf.radio_captioner ----------------------------------------------------------------

CAPTIONER_TEACHERS = [{'name': 'siglip2', 'type': 'siglip2', 'model': 'siglip2-so400m'},
                      {'name': 'sam', 'type': 'sam', 'use_summary': False}]


def tiny_captioner_checkpoint(path, segmentation=True, ema=False, checkpoint_args=None, **overrides) -> str:
    """`tiny_checkpoint` with teachers siglip2 and sam, plus what `radio_captioner` loads:
    - `caption_decoder.*` from `tiny_caption_decoder()`, and the training config block `args.caption_decoder`,
      holding the stub tokenizer's ids under `token_ids` (lists, as the export writes them);
    - with `segmentation`, `sam_decoder.*` from `tiny_sam_decoder()`.

    overrides: `args.caption_decoder` entries; None removes the entry.
    ema: also write `state_dict_ema`, which is `state_dict` with the decoder tensors shifted by 1.
    checkpoint_args: `tiny_args` overrides for the checkpoint (e.g. `navit_overrides()` for a NaViT backbone).
    """
    tiny_checkpoint(path, CAPTIONER_TEACHERS, ema_head_offset=0.0 if ema else None, **(checkpoint_args or {}))
    chk = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(TINY_DECODER, heterogeneous_memory=True, vocab_size=STUB_VOCAB_SIZE, tokenizer=TOKENIZER_NAME,
               coord_bins=500, max_len={'cap': 64, 'kpt': 40},
               token_ids={**STUB_TOKEN_IDS, 'digits': list(STUB_TOKEN_IDS['digits'])})
    for key, value in overrides.items():
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    chk['args'].caption_decoder = cfg
    decoder = {f'caption_decoder.{k}': v for k, v in tiny_caption_decoder().state_dict().items()}
    sam = {f'sam_decoder.{k}': v for k, v in tiny_sam_decoder().state_dict().items()} if segmentation else {}
    chk['state_dict'].update({**decoder, **sam})
    if ema:
        chk['state_dict_ema'].update({**{k: v + 1.0 for k, v in decoder.items()}, **sam})
    torch.save(chk, path)
    return str(path)
