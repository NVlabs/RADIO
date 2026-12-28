# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""Every test starts from the same timm model registry.

A trust_remote_code load through transformers runs the HF code bundle again as `transformers_modules.*`, and its
`@register_model` decorators replace timm's entries for every model the bundle defines (`navit_*`, the `vit_*` of
`extra_timm_models`, ...). Without the restore, later tests in the same process build the bundle's classes instead of
radio's, and `isinstance` checks against radio's classes fail."""
import pytest
from timm.models import _registry


@pytest.fixture(autouse=True)
def _restore_timm_registry():
    entrypoints = dict(_registry._model_entrypoints)
    yield
    _registry._model_entrypoints.clear()
    _registry._model_entrypoints.update(entrypoints)
