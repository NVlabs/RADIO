import copy

import torch
from torch import nn
from timm.models import VisionTransformer

from radio.enable_cpe_support import enable_cpe
from radio.radio1d import RADIO1D
from radio.vit_patch_generator import ViTPatchGenerator


def _vit():
    torch.manual_seed(0)
    m = VisionTransformer(img_size=64, patch_size=16, embed_dim=32, depth=2, num_heads=4, num_classes=0)
    enable_cpe(m, 128)
    return m.eval()


def test_cpe_methods_live_on_the_class():
    m = _vit()
    assert type(m).__name__ == 'CPE_VisionTransformer'
    assert 'forward_features' not in m.__dict__
    assert m.forward_features(torch.randn(2, 3, 64, 96)).shape == (2, 1 + 24, 32)


def test_replica_uses_its_own_submodules():
    # nn.DataParallel replicas are shallow copies with their own submodules; instance-bound
    # methods would keep calling into the original module.
    m = _vit()
    replica = copy.copy(m)
    replica._modules = dict(m._modules)
    replica.patch_generator = copy.deepcopy(m.patch_generator)
    with torch.no_grad():
        replica.patch_generator.embedder.weight.zero_()
    x = torch.randn(1, 3, 64, 64)
    assert not torch.allclose(m.forward_features(x), replica.forward_features(x))


def test_video_mode_context():
    m = _vit()
    with m.cpe_video_mode(4):
        assert m.patch_generator.num_video_frames == 4
    assert m.patch_generator.num_video_frames is None


def test_radio1d_gets_video_mode_only():
    obj = RADIO1D.__new__(RADIO1D)
    nn.Module.__init__(obj)
    obj.patch_generator = ViTPatchGenerator(16, 32, 64, max_input_dims=128)
    enable_cpe(obj, 128)
    assert type(obj).__name__ == 'CPE_RADIO1D'
    with obj.cpe_video_mode(3):
        assert obj.patch_generator.num_video_frames == 3
    assert obj.patch_generator.num_video_frames is None
