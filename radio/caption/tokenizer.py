# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""The caption decoder's tokenizer: a thin wrapper over the Mistral-7B fast tokenizer."""
from typing import Any, Dict, List, Sequence, Tuple

from ..utils import rank_gate

TOKENIZER_NAME = 'mistralai/Mistral-7B-v0.1'

# Item separator (Det, CDet, Kpt-Det), Det noise label and absent keypoint. Each is one vocabulary token.
DET_SEP, DET_NOISE, KPT_ABSENT = '\x1e', '\x1f', '\x1d'

# The ids of the Mistral-7B-v0.1 tokenizer the decoder was trained with; `digits` are the tokens '0'..'9'.
MISTRAL_7B_TOKEN_IDS = {'bos': 1, 'eos': 2, 'det_sep': 31150, 'det_noise': 31217, 'kpt_absent': 31236,
                        'digits': (28734, 28740, 28750, 28770, 28781, 28782, 28784, 28787, 28783, 28774)}


class CaptionTokenizer:
    """The decoder's text interface over a fast HF tokenizer. `encode` adds no special tokens.

    A control id is the last token of the character encoded alone (the tokenizer puts a word-start piece
    before it); the digit ids are the vocabulary tokens '0'..'9'.
    """

    def __init__(self, hf_tokenizer):
        if not getattr(hf_tokenizer, 'is_fast', False):
            raise ValueError('CaptionTokenizer needs a fast tokenizer: coordinate annotation reads its offset mapping.')
        self.hf_tokenizer = hf_tokenizer
        self.bos_id = int(hf_tokenizer.bos_token_id)
        self.eos_id = int(hf_tokenizer.eos_token_id)
        self.det_sep_id = self.encode(DET_SEP)[-1]
        self.det_noise_id = self.encode(DET_NOISE)[-1]
        self.kpt_absent_id = self.encode(KPT_ABSENT)[-1]
        self.digit_ids: Tuple[int, ...] = tuple(int(hf_tokenizer.convert_tokens_to_ids(str(d))) for d in range(10))

    @classmethod
    def from_pretrained(cls, name: str = TOKENIZER_NAME, **kwargs) -> 'CaptionTokenizer':
        """Load with `transformers.AutoTokenizer.from_pretrained(name, **kwargs)`, rank 0 first."""
        from transformers import AutoTokenizer
        with rank_gate():
            hf_tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        return cls(hf_tokenizer)

    def encode(self, text: str) -> List[int]:
        return [int(t) for t in self.hf_tokenizer.encode(text, add_special_tokens=False)]

    def encode_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Ids and their character spans in `text`, from one tokenizer call."""
        enc = self.hf_tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [int(t) for t in enc['input_ids']], [(int(a), int(b)) for a, b in enc['offset_mapping']]

    def decode(self, ids: Sequence[int]) -> str:
        return self.hf_tokenizer.decode([int(t) for t in ids])

    def token_ids(self) -> Dict[str, Any]:
        """The control ids, with the same keys as `MISTRAL_7B_TOKEN_IDS`."""
        return {'bos': self.bos_id, 'eos': self.eos_id, 'det_sep': self.det_sep_id, 'det_noise': self.det_noise_id,
                'kpt_absent': self.kpt_absent_id, 'digits': self.digit_ids}

    def check_token_ids(self, expected: Dict[str, Any]) -> None:
        """Raise `ValueError` naming every key of `token_ids()` whose id differs from `expected` (or is missing)."""
        bad = []
        for key, value in self.token_ids().items():
            want = expected.get(key)
            if want is not None:
                want = tuple(int(t) for t in want) if key == 'digits' else int(want)
            if want != value:
                bad.append(f'{key} (tokenizer {value}, expected {expected.get(key)})')
        if bad:
            raise ValueError(f"The tokenizer does not match the decoder's token ids: {', '.join(bad)}.")
