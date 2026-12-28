# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""`disable_spectral_reparam`, which hubconf.radio_model runs on a raw (non-EMA) checkpoint trained with spectral
reparam, merges the parametrizations into the weights the model computes with in eval mode. In training mode, reading
a spectral-reparam weight runs a power-iteration step, which a merge in training mode would bake into the weights."""
import torch
from torch import nn
from torch.nn.utils import parametrize

from radio.enable_spectral_reparam import disable_spectral_reparam, enable_spectral_reparam


def test_a_model_in_training_mode_is_merged_with_its_eval_mode_weights():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4))
    enable_spectral_reparam(model, init_norm_to_current=True)
    # As in a trained model, the power iteration's vectors lag the weights, so one more step changes the scale.
    with torch.no_grad():
        for linear in (model[0], model[2]):
            original = linear.parametrizations.weight.original
            original.add_(0.5 * torch.randn_like(original))
    model.eval()
    with torch.no_grad():
        want = [model[0].weight.clone(), model[2].weight.clone()]
    model.train()

    disable_spectral_reparam(model)

    assert not any(parametrize.is_parametrized(m) for m in model.modules())
    assert torch.equal(model[0].weight, want[0]) and torch.equal(model[2].weight, want[1])
    assert all(m.training for m in model.modules())  # the model's mode is kept
