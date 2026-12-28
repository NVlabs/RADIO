import pytest
import torch

from radio.radseg import scga
from radio.radseg.registry import get_feature_aggregator
from radseg_reference import self_correlating_global_aggregation


@pytest.mark.parametrize('tau', [10.0, 3.0])
def test_matches_reference_for_one_image(tau):
    torch.manual_seed(0)
    x = torch.randn(1, 24, 3, 5)
    torch.testing.assert_close(scga(x, tau=tau), self_correlating_global_aggregation(x.clone(), tau),
                               rtol=1e-5, atol=1e-5)


def test_batch_equals_per_image():
    # RADSeg centres by the mean over the whole batch; the port centres per image.
    torch.manual_seed(0)
    x = torch.randn(3, 24, 4, 6)
    per_image = torch.cat([scga(x[i:i + 1]) for i in range(3)])
    torch.testing.assert_close(scga(x), per_image, rtol=1e-5, atol=1e-5)


def test_registered_and_shape_preserving():
    assert get_feature_aggregator('scga') is scga
    assert scga(torch.randn(2, 8, 2, 7)).shape == (2, 8, 2, 7)
