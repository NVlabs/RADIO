# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Registries for RADSeg's components and the named presets built from them.

- A last-block modifier is `build(block, **kwargs) -> nn.Module`, where `block` is the backbone's last timm `Block`.
  The built module's `forward(x, patch_grid)` computes the modified block's output tokens from the (B, N, C) tokens
  entering the block; `patch_grid` is the input's (h, w) patch grid, and the first N - h*w tokens are prefix
  tokens. The module holds the block's own submodules (nothing is copied) and does not change `block`.
- A feature aggregator is `aggregate(feat_map, **kwargs) -> feat_map` on (B, C, h, w) backbone features.
- A preset names one modifier and at most one aggregator, with their keyword arguments.
"""
import copy
import warnings
from typing import Any, Callable, Dict, Optional

_MODIFIERS: Dict[str, Callable[..., Any]] = dict()
_AGGREGATORS: Dict[str, Callable[..., Any]] = dict()
_PRESETS: Dict[str, Dict[str, Any]] = dict()

PRESET_SETTINGS = ('modifier', 'modifier_kwargs', 'aggregator', 'aggregator_kwargs')

# Modifier names before 2026-11-18, when SCRA v1 and v2 became SCRA-c (as RADSeg's released code implements it) and
# SCRA-p (as the RADSeg paper's equations give it). They still work, with a FutureWarning.
OLD_MODIFIER_NAMES = {'scra_v1': 'scra_c', 'scra_v2': 'scra_p'}


def current_modifier_name(name: Optional[str]) -> Optional[str]:
    """`name`, or for an old modifier name (`OLD_MODIFIER_NAMES`) its current one, with a FutureWarning."""
    if name in OLD_MODIFIER_NAMES:
        warnings.warn(f"RADSeg modifier {name!r} is now {OLD_MODIFIER_NAMES[name]!r} (SCRA v1 and v2 are SCRA-c and "
                      "SCRA-p); the old name is deprecated.", FutureWarning, stacklevel=3)
        return OLD_MODIFIER_NAMES[name]
    return name


def _register(table: Dict[str, Callable[..., Any]], kind: str, name: str):
    def decorator(fn):
        if name in table:
            raise ValueError(f'A {kind} named {name!r} is already registered.')
        table[name] = fn
        return fn
    return decorator


def register_last_block_modifier(name: str):
    """Decorator: register `build(block, **kwargs) -> nn.Module` under `name`."""
    return _register(_MODIFIERS, 'last-block modifier', name)


def register_feature_aggregator(name: str):
    """Decorator: register `aggregate(feat_map, **kwargs) -> feat_map` under `name`."""
    return _register(_AGGREGATORS, 'feature aggregator', name)


def _lookup(table: Dict[str, Any], kind: str, name: str):
    if name not in table:
        raise ValueError(f'Unknown {kind} {name!r}. Registered: {sorted(table)}')
    return table[name]


def get_last_block_modifier(name: str) -> Callable[..., Any]:
    return _lookup(_MODIFIERS, 'last-block modifier', current_modifier_name(name))


def get_feature_aggregator(name: str) -> Callable[..., Any]:
    return _lookup(_AGGREGATORS, 'feature aggregator', name)


def register_preset(name: str, modifier: Optional[str], modifier_kwargs: Optional[dict] = None,
                    aggregator: Optional[str] = None, aggregator_kwargs: Optional[dict] = None):
    """Register a named configuration. Component names are checked when the preset is resolved."""
    if name in _PRESETS:
        raise ValueError(f'A preset named {name!r} is already registered.')
    _PRESETS[name] = dict(modifier=modifier, modifier_kwargs=copy.deepcopy(modifier_kwargs or {}),
                          aggregator=aggregator, aggregator_kwargs=copy.deepcopy(aggregator_kwargs or {}))


def resolve_preset(name: str, **overrides) -> Dict[str, Any]:
    """The preset's settings with `overrides` applied.

    `modifier_kwargs` / `aggregator_kwargs` overrides are merged into the preset's. Naming a different
    `modifier` or `aggregator` starts that component's keyword arguments from empty.
    """
    cfg = copy.deepcopy(_lookup(_PRESETS, 'preset', name))
    unknown = set(overrides) - set(PRESET_SETTINGS)
    if unknown:
        raise ValueError(f'Unknown preset settings {sorted(unknown)}. Known: {list(PRESET_SETTINGS)}')
    # An old modifier name counts as its current one, so it keeps the preset's kwargs when it names the same modifier.
    cfg['modifier'] = current_modifier_name(cfg['modifier'])
    if 'modifier' in overrides:
        overrides = dict(overrides, modifier=current_modifier_name(overrides['modifier']))
    for comp in ('modifier', 'aggregator'):
        if comp in overrides and overrides[comp] != cfg[comp]:
            cfg[comp] = overrides[comp]
            cfg[f'{comp}_kwargs'] = dict()
        cfg[f'{comp}_kwargs'].update(overrides.get(f'{comp}_kwargs') or {})
        if cfg[comp] is None and cfg[f'{comp}_kwargs']:
            raise ValueError(f'{comp}_kwargs were given, but there is no {comp}.')
    if cfg['modifier'] is not None:
        get_last_block_modifier(cfg['modifier'])
    if cfg['aggregator'] is not None:
        get_feature_aggregator(cfg['aggregator'])
    return cfg


register_preset('2d', 'scra_c', dict(tau=10.0), 'scga', dict(tau=10.0))
register_preset('3d', 'scra_p', dict(tau=10.0))
register_preset('naradio', 'naradio', dict(attn='kk', gauss_std=7.0))
