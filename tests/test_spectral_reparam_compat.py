from argparse import Namespace

import torch
import torch.nn.functional as F
from torch import nn

from radio.enable_spectral_reparam import (
    _SNReweight, configure_spectral_reparam_from_args, enable_spectral_reparam,
)

ALPHA = 0.05
EPS = 1e-6
QKV = 'blk.attn.qkv'


class Tiny(nn.Module):
    """Module names follow timm: `<block>.attn.qkv`, `<block>.attn.proj`, plus one plain linear."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.blk = nn.Module()
        self.blk.attn = nn.Module()
        self.blk.attn.qkv = nn.Linear(dim, 3 * dim)
        self.blk.attn.proj = nn.Linear(dim, dim)
        self.blk.fc = nn.Linear(dim, dim)


def _expected(w, u, v, s, version):
    sigma = torch.dot(u, torch.mv(w, v))
    scale = s if version == 1 else F.softplus(s) + ALPHA
    return w * (scale / (sigma + EPS))


def _plain(sd, ref, names):
    for name in names:
        mod = ref.get_submodule(name)
        sd[f'{name}.weight'] = mod.weight.detach().clone()
        sd[f'{name}.bias'] = mod.bias.detach().clone()


def _tiny(seed: int = 0) -> Tiny:
    """A Tiny whose weights do not depend on the global RNG state that other tests leave behind."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Tiny()


def _top_singular_pair(w):
    """Unit u, v with u^T w v equal to the top singular value of w.

    With random unit u, v, sigma = u^T w v can land near 0. Dividing by it then magnifies the
    float differences between the implementation's batched bmm and the reference dot / mv
    beyond assert_close's tolerance.
    """
    U, _, Vh = torch.linalg.svd(w)
    return U[:, 0].contiguous(), Vh[0].contiguous()


def _old_qkv_state(with_version: bool, drop_value_chunk: bool):
    """qkv as written by the per-chunk (`parts.{i}`) implementation; proj and fc plain."""
    g = torch.Generator().manual_seed(0)
    ref = _tiny()
    sd, chunks = {}, []
    w = ref.blk.attn.qkv.weight.detach().clone()
    sd[f'{QKV}.parametrizations.weight.original'] = w
    sd[f'{QKV}.bias'] = ref.blk.attn.qkv.bias.detach().clone()
    for i in range(3):
        if drop_value_chunk and i == 2:
            chunks.append(None)  # the old code used nn.Identity for V when renorm_values=False
            continue
        u, v = _top_singular_pair(w[8 * i: 8 * (i + 1)])
        s = torch.rand(1, 1, generator=g) + 0.5
        p = f'{QKV}.parametrizations.weight.0.parts.{i}.'
        sd[p + '_u'], sd[p + '_v'], sd[p + 'scale'] = u, v, s
        if with_version:
            sd[p + '_sn_version'] = torch.tensor(2)
        chunks.append((u, v, s))
    _plain(sd, ref, ['blk.attn.proj', 'blk.fc'])
    return sd, w, chunks


def _load(sd):
    # Seed 1, unlike the seed-0 references the fixtures store: a loader that skipped the stored
    # `.original`, `_u` or `_v` would keep this model's own values and fail the checks.
    model = _tiny(seed=1)
    enable_spectral_reparam(model, state_dict_guidance=sd)
    model.load_state_dict(sd, strict=True)
    return model.eval()


def _check_qkv(model, w, chunks, version):
    got = model.blk.attn.qkv.weight.detach()
    for i, (w_i, c) in enumerate(zip(w.split(8, dim=0), chunks)):
        exp = w_i if c is None else _expected(w_i, c[0], c[1], c[2][0, 0], version)
        torch.testing.assert_close(got[8 * i: 8 * (i + 1)], exp, msg=f'chunk {i}')


def test_old_per_chunk_layout_loads():
    sd, w, chunks = _old_qkv_state(with_version=True, drop_value_chunk=False)
    _check_qkv(_load(sd), w, chunks, version=2)


def test_old_layout_without_value_chunk_passes_v_through():
    sd, w, chunks = _old_qkv_state(with_version=True, drop_value_chunk=True)
    _check_qkv(_load(sd), w, chunks, version=2)


def test_old_layout_without_sn_version_uses_version_1():
    sd, w, chunks = _old_qkv_state(with_version=False, drop_value_chunk=False)
    _check_qkv(_load(sd), w, chunks, version=1)


def test_snreweight_1x1_scale_without_version_uses_version_1():
    ref = _tiny()
    sd = {}
    _plain(sd, ref, ['blk.attn.qkv', 'blk.attn.proj'])
    w = ref.blk.fc.weight.detach().clone()
    u, v = _top_singular_pair(w)
    s = torch.tensor([[1.7]])
    sd['blk.fc.parametrizations.weight.original'] = w
    sd['blk.fc.bias'] = ref.blk.fc.bias.detach().clone()
    sd['blk.fc.parametrizations.weight.0._u'] = u
    sd['blk.fc.parametrizations.weight.0._v'] = v
    sd['blk.fc.parametrizations.weight.0.scale'] = s
    model = _load(sd)
    torch.testing.assert_close(model.blk.fc.weight.detach(), _expected(w, u, v, s[0, 0], version=1))


def test_guidance_parametrizes_only_listed_layers():
    src = Tiny()
    enable_spectral_reparam(src.blk.fc, init_norm_to_current=True)
    sd = src.state_dict()
    model = Tiny()
    enable_spectral_reparam(model, state_dict_guidance=sd)
    model.load_state_dict(sd, strict=True)
    assert not hasattr(model.blk.attn.qkv, 'parametrizations')
    assert hasattr(model.blk.fc, 'parametrizations')


def test_configure_from_args_passes_guidance():
    src = Tiny()
    enable_spectral_reparam(src.blk.fc, init_norm_to_current=True)
    sd = src.state_dict()
    model = Tiny()
    configure_spectral_reparam_from_args(model, Namespace(spectral_reparam=True), state_dict_guidance=sd)
    model.load_state_dict(sd, strict=True)
    assert not hasattr(model.blk.attn.proj, 'parametrizations')


def test_new_format_round_trip():
    torch.manual_seed(2)
    src = Tiny()
    enable_spectral_reparam(src, init_norm_to_current=True)
    src.train()
    _ = src.blk.attn.qkv.weight  # one power-iteration step updates u and v
    src.eval()
    sd = src.state_dict()
    dst = _load(sd)
    torch.testing.assert_close(dst.blk.attn.qkv.weight, src.blk.attn.qkv.weight)
    torch.testing.assert_close(dst.blk.fc.weight, src.blk.fc.weight)


def test_scale_is_fp32_for_bf16_weight():
    p = _SNReweight(torch.randn(16, 8, dtype=torch.bfloat16), init_norm_to_current=True,
                    n_power_iterations=1, dim=0, eps=EPS)
    assert p.scale.dtype == torch.float32


def test_guidance_skips_layer_without_spectral_state():
    # DAMP registers a stateless parametrization, so a DAMP-only layer stores just `.original`.
    sd = Tiny().state_dict()
    sd['blk.fc.parametrizations.weight.original'] = sd.pop('blk.fc.weight')
    model = Tiny()
    enable_spectral_reparam(model, state_dict_guidance=sd)
    assert not torch.nn.utils.parametrize.is_parametrized(model.blk.fc)
