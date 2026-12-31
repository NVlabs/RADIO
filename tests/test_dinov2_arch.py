"""DINOv2 LayerScale checkpoint compatibility."""
import pytest
import torch
from torch import nn

from radio.dinov2_arch import LayerScale


@pytest.mark.parametrize("key", ["gamma", "grandma"])
def test_layerscale_partial_load(key):
    model = nn.Sequential(LayerScale(3), LayerScale(3))
    first = torch.tensor([2., 3., 4.])
    second = torch.tensor([5., 6., 7.])
    untouched = model[1].grandma.detach().clone()

    result = model.load_state_dict({f"0.{key}": first}, strict=False)
    assert result.missing_keys == ["1.grandma"]
    assert result.unexpected_keys == []
    assert torch.equal(model[0].grandma, first)
    assert torch.equal(model[1].grandma, untouched)

    result = model.load_state_dict({f"1.{key}": second}, strict=False)
    assert result.missing_keys == ["0.grandma"]
    assert result.unexpected_keys == []
    x = torch.tensor([[1., -2., 3.]])
    assert torch.equal(model(x), x * first * second)


def test_layerscale_strict_missing_key():
    with pytest.raises(RuntimeError, match=r"0\.grandma"):
        nn.Sequential(LayerScale(3)).load_state_dict({})


def test_layerscale_legacy_key_takes_precedence():
    layer = LayerScale(3)
    state = {"gamma": torch.arange(3.), "grandma": torch.ones(3)}
    layer.load_state_dict(state)
    assert torch.equal(layer.grandma, state["gamma"])
    assert torch.equal(state["grandma"], torch.ones(3))
