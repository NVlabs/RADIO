# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""RADIO checkpoints as safetensors files.

A torch.hub checkpoint is a dict: `state_dict` (tensors), `args` (an argparse.Namespace) and a few other entries, such
as `arch` and `version`. A safetensors file holds tensors plus a header of string metadata, so `save_checkpoint`
stores `state_dict` as the file's tensors and the rest as JSON in the header:
- `args`: the args' attributes;
- `entries`: every other top-level entry;
- `key_order`: the order of the state dict's keys, which `load_checkpoint` restores.
In `args` and `entries`, a torch.dtype is stored as {"__dtype__": "float32"} and a tuple as {"__tuple__": [...]}, so
that both come back as they were.

Loading a safetensors file reads tensors and JSON; unlike unpickling a .pth.tar, it runs no code from the file.
"""
import json
from argparse import Namespace
from typing import Any, Dict

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_DTYPE = '__dtype__'
_TUPLE = '__tuple__'


def _encode(value: Any, where: str) -> Any:
    """`value` as JSON-ready data. Raises TypeError, naming `where`, for anything that would not come back as it is."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.dtype):
        return {_DTYPE: str(value).split('.')[-1]}
    if isinstance(value, tuple):
        return {_TUPLE: [_encode(v, f'{where}[{i}]') for i, v in enumerate(value)]}
    if isinstance(value, list):
        return [_encode(v, f'{where}[{i}]') for i, v in enumerate(value)]
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f'{where}: the dict key {key!r} is not a string (JSON would make it one)')
        return {k: _encode(v, f'{where}.{k}') for k, v in value.items()}
    raise TypeError(f'{where}: a {type(value).__name__} cannot be stored in the safetensors header')


def _decode(obj: Dict[str, Any]) -> Any:
    if obj.keys() == {_DTYPE}:
        return getattr(torch, obj[_DTYPE])
    if obj.keys() == {_TUPLE}:
        return tuple(obj[_TUPLE])
    return obj


def save_checkpoint(chk: Dict[str, Any], path: str) -> None:
    """Write the checkpoint `chk` to `path` as a safetensors file.

    Raises before writing when part of `chk` would not come back as it is: a `state_dict` value that is not a tensor,
    or an `args` attribute or other entry holding anything but None, bools, numbers, strings and torch dtypes, in
    lists, tuples and string-keyed dicts (a second state dict, for example).
    """
    state_dict = chk['state_dict']
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            raise ValueError(f'state_dict entry {key!r} is a {type(value).__name__}, not a tensor')
    metadata = {
        'format': 'pt',
        'args': json.dumps(_encode(vars(chk['args']), 'args')),
        'entries': json.dumps({k: _encode(v, k) for k, v in chk.items() if k not in ('state_dict', 'args')}),
        'key_order': json.dumps(list(state_dict)),
    }
    save_file({k: v.contiguous() for k, v in state_dict.items()}, path, metadata=metadata)


def load_checkpoint(path: str) -> Dict[str, Any]:
    """The checkpoint that `save_checkpoint` wrote to `path`: `state_dict` (on the CPU, in its saved key order), `args`
    as an argparse.Namespace, and the other entries."""
    with safe_open(path, framework='pt') as f:
        metadata = f.metadata()
    tensors = load_file(path)
    chk = json.loads(metadata['entries'], object_hook=_decode)
    chk['args'] = Namespace(**json.loads(metadata['args'], object_hook=_decode))
    chk['state_dict'] = {k: tensors[k] for k in json.loads(metadata['key_order'])}
    return chk
