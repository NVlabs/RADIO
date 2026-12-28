from argparse import Namespace

import torch

from radio.adaptor_base import AdaptorInput
from radio.adaptor_generic import GenericAdaptor
from radio.adaptor_mlp import MLP, MLP2


def _adaptor_state(with_summary: bool = True):
    torch.manual_seed(0)
    state = {}
    if with_summary:
        state.update({f'summary.{k}': v for k, v in MLP2(64, 128, 32).state_dict().items()})
    state.update({f'feature.{k}': v for k, v in MLP2(64, 128, 16).state_dict().items()})
    return state


def _input(**kwargs):
    return AdaptorInput(images=torch.zeros(1, 3, 32, 48), summary=torch.randn(1, 64),
                        features=torch.randn(1, 6, 64), feature_fmt='NCHW', patch_size=16, **kwargs)


def test_adaptor_input_without_patch_shape():
    ada = GenericAdaptor(Namespace(mlp_version='v2'), None, _adaptor_state())
    out = ada(_input())
    assert out.summary.shape == (1, 32)
    assert out.features.shape == (1, 16, 2, 3)


def test_adaptor_without_summary_head():
    ada = GenericAdaptor(Namespace(mlp_version='v2'), None, _adaptor_state(with_summary=False))
    assert ada.head_mlp is None
    out = ada(_input())
    assert out.summary is None
    assert out.features.shape == (1, 16, 2, 3)
    assert out.to(torch.float32).summary is None


def test_teacher_mlp_version_sets_the_summary_head():
    # Checkpoints whose teacher config has `mlp_version` but no `summary_mlp_version` build the summary head from it.
    torch.manual_seed(0)
    state = {f'summary.{k}': v for k, v in MLP(64, 128, 32).state_dict().items()}
    state.update({k: v for k, v in _adaptor_state(with_summary=False).items()})
    ada = GenericAdaptor(Namespace(mlp_version='v2'), {'mlp_version': 'v1'}, state)
    assert type(ada.head_mlp) is MLP
    assert type(ada.feat_mlp) is MLP2
    out = ada(_input())
    assert out.summary.shape == (1, 32)
    assert out.features.shape == (1, 16, 2, 3)


def test_teacher_summary_mlp_version_comes_before_mlp_version():
    config = {'mlp_version': 'v1', 'summary_mlp_version': 'v2', 'spatial_mlp_version': 'v2'}
    ada = GenericAdaptor(Namespace(mlp_version='v1'), config, _adaptor_state())
    assert type(ada.head_mlp) is MLP2
    assert type(ada.feat_mlp) is MLP2


def test_adaptor_dtype_anchor_is_a_buffer():
    ada = GenericAdaptor(Namespace(mlp_version='v2'), None, _adaptor_state())
    assert '_dtype_anchor' in dict(ada.named_buffers())
    assert '_dtype_anchor' not in ada.state_dict()
    for p in ada.parameters():
        p.requires_grad_(False)
    ada.to(torch.bfloat16)
    assert ada._dtype_anchor.dtype == torch.bfloat16


def test_navit_block_fp32_cpu_returns_fp32():
    from radio.vision_transformer_navit import NaViTBlock, RoPE2D
    torch.manual_seed(0)
    blk = NaViTBlock(dim=64, num_heads=4, rope=RoPE2D(16), mlp_ratio=4.0, qkv_bias=True,
                     proj_drop=0.0, init_values=1e-5).eval()
    rows, cols = torch.meshgrid(torch.arange(3.), torch.arange(4.), indexing='ij')
    pos = torch.stack([rows.flatten(), cols.flatten()], dim=-1).unsqueeze(0)
    y = blk(torch.randn(1, 12, 64), position_ids=pos, attn_info={})
    assert y.dtype == torch.float32


def test_xattn_target_buffer_on_cpu():
    from radio.adaptor_xattn_all import XAttnAllAdaptor
    ada = XAttnAllAdaptor(64, 128, 32, num_heads=4, num_layers=1)
    tgt, pos = ada._create_tgt_buffer(torch.randn(2, 64), torch.randn(2, 16, 64), None, [(4, 4), (4, 4)])
    assert tgt.device.type == 'cpu'


def test_xattn_forward_fp32_cpu_returns_fp32():
    from radio.adaptor_xattn_all import XAttnAllAdaptor
    torch.manual_seed(0)
    ada = XAttnAllAdaptor(64, 128, 32, num_heads=4, num_layers=1).eval()
    summary, features = ada(torch.randn(2, 64), torch.randn(2, 16, 64), grid_sizes=[(4, 4), (4, 4)])
    assert summary.dtype == torch.float32
    assert features.dtype == torch.float32


def test_homography_grid_per_call():
    # Two calls of the same size build their own base grid: a cached one would keep the first call's dtype and device.
    from radio.adaptor_xattn_all import generate_homography_grid
    eye = torch.eye(3).expand(2, 3, 3)
    g32 = generate_homography_grid(eye.float(), (2, 1, 4, 4))
    g64 = generate_homography_grid(eye.double(), (2, 1, 4, 4))
    assert torch.equal(g32, g64)
