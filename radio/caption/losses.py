# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Caption-decoder training losses, for fine-tuning.

Inputs:
- `logits` (B, T, V): the decoder's teacher-forced output, in fp32.
- `labels` (B, T): the next-token targets, with `IGNORE_INDEX` where nothing is supervised (prompt prefix, padding).
- `coords` (B, T), optional and aligned with `labels`: -1, or `place * 10 + digit` where the label is a coordinate
  digit (place 0 = hundreds, 1 = tens, 2 = units). At a supervised position with `coords >= 0`, the label must be
  the token of that digit; `caption_loss` raises `ValueError` otherwise.

Losses:
- A text token's loss is its cross entropy.
- A coordinate digit's loss is a soft cross entropy plus `ntl_weight` times NTL-WAS. The soft target puts
  `1 - eta` on the digit and spreads `eta` over its valid +-1 neighbours, and the cross entropy reads the
  full-vocabulary log-softmax at the ten digit tokens. NTL-WAS is the expected |predicted digit - digit| under
  the softmax over the ten digit logits.
- A sequence's loss is the mean over its supervised positions. The batch loss is the mean over the sequences that
  have at least one.

The defaults (eta 0.08, ntl_weight 0.15, 500 bins) are the values of the released decoder's last training stage.
The rest of its training recipe is not reproduced: no PRIOR token reweighting, no enumeration-position weights, no
special handling of detection noise boxes, no loss-weight schedule and no distributed-batch scaling. To leave a
position unsupervised (a noise-box digit, for example), set its label to `IGNORE_INDEX`.
"""
from typing import Optional, Sequence, Union

import torch
from torch import Tensor
import torch.nn.functional as F

IGNORE_INDEX = -100
_NUM_DIGITS = 10

_DigitIds = Union[Sequence[int], Tensor]


def _digit_index(digit_ids: _DigitIds, vocab_size: int, device: torch.device) -> Tensor:
    ids = [int(i) for i in digit_ids]
    if len(ids) != _NUM_DIGITS or not all(0 <= i < vocab_size for i in ids):
        raise ValueError(f'digit_ids must be {_NUM_DIGITS} token ids in [0, {vocab_size}), got {ids}')
    return torch.tensor(ids, dtype=torch.long, device=device)


def _check_batch(logits: Tensor, labels: Tensor) -> None:
    if logits.dim() != 3:
        raise ValueError(f'logits must be (B, T, V), got shape {tuple(logits.shape)}')
    if labels.shape != logits.shape[:2]:
        raise ValueError(f'labels must be (B, T) = {tuple(logits.shape[:2])} like logits, got {tuple(labels.shape)}')


def _token_ce(logits: Tensor, labels: Tensor) -> Tensor:
    """(B, T) cross entropy, 0 where the label is IGNORE_INDEX."""
    B, T, V = logits.shape
    ce = F.cross_entropy(logits.reshape(B * T, V), labels.reshape(B * T), ignore_index=IGNORE_INDEX,
                         reduction='none')
    return ce.view(B, T)


def _mean_over_sequences(per_token: Tensor, valid: Tensor) -> Tensor:
    """Mean over each row's valid positions, then over the rows that have any. Zero when no row has any."""
    counts = valid.sum(dim=1)
    seq_loss = (per_token * valid).sum(dim=1) / counts.clamp_min(1)
    has = counts > 0
    return (seq_loss * has).sum() / has.sum().clamp_min(1)


def _ntl_was(digit_logits: Tensor, digits: Tensor) -> Tensor:
    """(N,) expected |d - digit| under the softmax over the ten digit logits (N, 10)."""
    p = digit_logits.softmax(-1)
    vals = torch.arange(_NUM_DIGITS, device=p.device, dtype=p.dtype)
    dist = (vals[None, :] - digits[:, None].to(p.dtype)).abs()
    return (p * dist).sum(-1)


def token_cross_entropy(logits: Tensor, labels: Tensor) -> Tensor:
    """Cross entropy over the supervised tokens: mean per sequence, then mean over sequences."""
    _check_batch(logits, labels)
    return _mean_over_sequences(_token_ce(logits, labels), labels != IGNORE_INDEX)


def coordinate_soft_targets(digits: Tensor, places: Tensor, eta: float = 0.08, bins: int = 500) -> Tensor:
    """(N, 10) fp32 soft targets for N coordinate digits.

    `1 - eta` goes on the digit and `eta` on its +-1 neighbours that are valid for the place, split evenly, then the
    row is renormalized; a digit with no valid neighbour gets a one-hot target. The valid hundreds digits are
    0..(bins - 1) // 100 (0..4 for 500 bins); tens and units take 0..9.
    """
    if digits.dim() != 1 or digits.shape != places.shape:
        raise ValueError(f'digits and places must be 1-D with the same shape, got {tuple(digits.shape)} '
                         f'and {tuple(places.shape)}')
    if not 0.0 <= eta <= 1.0:
        raise ValueError(f'eta must be in [0, 1], got {eta}')
    if not 1 <= bins <= 1000:
        raise ValueError(f'bins must be in [1, 1000] for three-digit coordinates, got {bins}')
    d = torch.arange(_NUM_DIGITS, dtype=torch.float32, device=digits.device)
    valid_hi = torch.where(places == 0, torch.full_like(places, (bins - 1) // 100),
                           torch.full_like(places, _NUM_DIGITS - 1))
    tri = torch.clamp(1.0 - (d[None, :] - digits.to(torch.float32)[:, None]).abs() / 2.0, min=0.0)
    onehot = torch.zeros_like(tri).scatter(1, digits[:, None].long(), 1.0)
    tri = tri * (1.0 - onehot)
    tri = tri * (d[None, :] <= valid_hi.to(torch.float32)[:, None])
    tri_sum = tri.sum(-1, keepdim=True)
    spread = torch.where(tri_sum > 0, tri / tri_sum.clamp_min(1e-12), onehot)
    out = (1.0 - eta) * onehot + eta * spread
    return out / out.sum(-1, keepdim=True)


def coordinate_loss(logits_rows: Tensor, digits: Tensor, places: Tensor, digit_ids: _DigitIds, eta: float = 0.08,
                    ntl_weight: float = 0.15, bins: int = 500) -> Tensor:
    """(N,) loss at N coordinate-digit positions: soft CE + ntl_weight * NTL-WAS.

    `logits_rows` (N, V) are the full-vocabulary logits there, `digits` and `places` (N,) the targets, and
    `digit_ids` the token ids of '0'..'9'. The soft CE keeps the full-vocabulary normalization (log-softmax read at
    the digit tokens); NTL-WAS uses the softmax over the ten digit logits only.
    """
    if logits_rows.dim() != 2 or digits.shape != (logits_rows.shape[0],):
        raise ValueError(f'logits_rows must be (N, V) and digits (N,), got {tuple(logits_rows.shape)} '
                         f'and {tuple(digits.shape)}')
    if ntl_weight < 0:
        raise ValueError(f'ntl_weight must be >= 0, got {ntl_weight}')
    soft = coordinate_soft_targets(digits, places, eta=eta, bins=bins)
    digit_logits = logits_rows.index_select(1, _digit_index(digit_ids, logits_rows.shape[1], logits_rows.device))
    lse = torch.logsumexp(logits_rows, dim=-1)
    soft_ce = -(soft * (digit_logits - lse[:, None])).sum(-1)
    return soft_ce + ntl_weight * _ntl_was(digit_logits, digits)


def caption_loss(logits: Tensor, labels: Tensor, coords: Optional[Tensor] = None,
                 digit_ids: Optional[_DigitIds] = None, eta: float = 0.08, ntl_weight: float = 0.15,
                 bins: int = 500) -> Tensor:
    """The decoder's training loss: per-token CE, with `coordinate_loss` instead at the coordinate digits (supervised
    positions where `coords >= 0`), averaged per sequence, then over sequences. Without `coords`, this is
    `token_cross_entropy`.

    Raises ValueError if the label at a coordinate digit is not `digit_ids[coords % 10]`, which is what coords left in
    the input frame (one position early) produce."""
    _check_batch(logits, labels)
    valid = labels != IGNORE_INDEX
    per_token = _token_ce(logits, labels)
    if coords is not None:
        if coords.shape != labels.shape:
            raise ValueError(f'coords must be (B, T) = {tuple(labels.shape)} like labels, got {tuple(coords.shape)}')
        if digit_ids is None:
            raise ValueError("coords needs digit_ids, the token ids of '0'..'9'")
        is_coord = (coords >= 0) & valid
        coord = coords[is_coord]
        ids = _digit_index(digit_ids, logits.shape[-1], logits.device)
        n_bad = int((labels[is_coord] != ids[coord % 10]).sum())
        if n_bad:
            raise ValueError(f'coords do not match labels at {n_bad} supervised position(s): where coords >= 0, the '
                             'label must be digit_ids[coords % 10]. The coords are probably not shifted to the labels '
                             'frame (see radio.caption.tasks.shift_for_training: coords = row.coords[1:]).')
        term = coordinate_loss(logits[is_coord], coord % 10, coord // 10, ids, eta=eta, ntl_weight=ntl_weight,
                               bins=bins)
        per_token = per_token.masked_scatter(is_coord, term)
    return _mean_over_sequences(per_token, valid)
