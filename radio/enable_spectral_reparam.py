# Copyright (c) 2023-2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""Spectral reparametrization of a model's linear layers, and its removal.

As a script, this module writes a copy of a checkpoint with the parametrization removed from its state dict
(`clean_<name>` next to the input by default). Run it from the repository root as
`python -m radio.enable_spectral_reparam --checkpoint <file>`: its `__main__` block imports `radio_model` relatively,
so `python radio/enable_spectral_reparam.py` does not run.
"""
from contextlib import contextmanager
from logging import getLogger
import math
from typing import Dict, List, Optional, Union, Tuple
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import _SpectralNorm

from timm.models.vision_transformer import Attention, Mlp

_EPS = 1e-5
_PROJ_REPARAM = True


# @torch.compile
def _snr_inner_forward(weight: torch.Tensor, sigma: torch.Tensor, self_scale: torch.Tensor, self_alpha: float, self_eps: float, version: int) -> torch.Tensor:
    dtype = weight.dtype

    if version == 1:
        scale = self_scale
    elif version == 2:
        scale = F.softplus(self_scale) + self_alpha
    else:
        raise ValueError(f'Unsupported version: {version}')

    scale = scale.float() / (sigma.float() + self_eps)

    y = weight * scale

    if dtype in (torch.float16, torch.bfloat16):
        y = y.to(dtype)
    return y


class _SNReweight(_SpectralNorm):
    def __init__(self, weight: torch.Tensor, *args, init_norm_to_current: bool = False, alpha: float = 0.05, version: int = 2, **kwargs):
        super().__init__(weight, *args, **kwargs)

        self.alpha = alpha
        self.version = version
        self.register_buffer('_sn_version', torch.tensor(version))

        init_value = self._initialize_scale(weight, init_norm_to_current)

        # 16-byte alignment, for FSDP compatibility
        init_value = init_value.repeat(1, 4)

        # Make 2D so that weight decay gets applied
        self.scale = nn.Parameter(init_value.to(device=weight.device, dtype=torch.float32))

    # Re-implementing this because we need to make division by sigma safe
    def _get_sigma(self, weight: torch.Tensor, n_power_iterations: int | None = None) -> torch.Tensor:
        if not n_power_iterations:
            n_power_iterations = self.n_power_iterations
        if weight.ndim == 1:
            # Faster and more exact path, no need to approximate anything
            sigma = weight.norm()
        else:
            weight_mat = self._reshape_weight_to_matrix(weight)
            if self.training:
                self._power_method(weight_mat, n_power_iterations)
            # See above on why we need to clone
            u = self._u.clone(memory_format=torch.contiguous_format)
            v = self._v.clone(memory_format=torch.contiguous_format)
            # The proper way of computing this should be through F.bilinear, but
            # it seems to have some efficiency issues:
            # https://github.com/pytorch/pytorch/issues/58093
            sigma = torch.dot(u, torch.mv(weight_mat, v))

        return sigma

    def _initialize_scale(self, weight: torch.Tensor, init_norm_to_current: bool, n_power_iterations: int = 20):
        if init_norm_to_current:
            # This will set the numerator to match the denominator, which should preserve the original values
            init_scale = self._get_sigma(weight, n_power_iterations=n_power_iterations) + self.eps
        else:
            init_scale = torch.tensor(1.0, dtype=torch.float32)

        if self.version == 1:
            init_value = init_scale
        elif self.version == 2:
            t = init_scale - self.alpha
            if t < _EPS:
                getLogger("spectral_reparam").warn(f'The initialized spectral norm {init_scale} is too small to be represented. Setting to {_EPS} instead.')
                t = torch.tensor(_EPS, dtype=torch.float32)

            # Numerically-stable inverse softplus: log(exp(t) - 1) overflows
            # fp32 once t > ~88. The identity log(exp(t) - 1) = t + log1p(-exp(-t))
            # holds for all t > 0 and stays finite for any fp32.
            init_value = t + torch.log1p(-torch.exp(-t))
        else:
            raise ValueError(f'Unsupported version: {self.version}')

        self._initialized = True

        return init_value.reshape(1, 1)

    def forward(self, weight: torch.Tensor, *args, **kwargs):
        if not self._initialized:
            self.scale.data[:, :1].copy_(self._initialize_scale(weight, init_norm_to_current=True, n_power_iterations=200))

        sigma = self._get_sigma(weight)

        y = _snr_inner_forward(weight, sigma, self.scale[:, :1], self.alpha, self.eps, self.version)

        return y

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        version_key = f'{prefix}_sn_version'
        if version_key not in state_dict:
            self.version = 1
            state_dict[version_key] = torch.tensor(1)
        scale_key = f'{prefix}scale'
        if scale_key not in state_dict:
            self._initialized = False
        elif state_dict[scale_key].shape != self.scale.shape:
            # Backward compat: old checkpoints have scale as (1, 1), pad to (1, 4)
            old = state_dict[scale_key]
            state_dict[scale_key] = old.expand_as(self.scale).contiguous()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        self.version = int(self._sn_version.item())


class _ChunkedSNReweight(nn.Module):
    """Spectral-norm parametrization for K chunks of a weight matrix.

    Mathematically equivalent to K independent ``_SNReweight`` instances
    applied to ``weight.split(weight.shape[0] // K, dim=0)``, but holds its
    state (u, v, scale) as stacked tensors so power iteration, sigma, and
    scaling all run as batched ``bmm`` ops — one set of kernels for the
    whole chunked layer instead of K separate sets.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        num_chunks: int,
        n_power_iterations: int = 1,
        dim: int = 0,
        eps: float = 1e-6,
        init_norm_to_current: bool = False,
        alpha: float = 0.05,
        version: int = 2,
    ):
        super().__init__()
        assert weight.ndim == 2, f"_ChunkedSNReweight expects a 2D weight, got ndim={weight.ndim}"
        assert weight.shape[0] % num_chunks == 0, (
            f"weight.shape[0]={weight.shape[0]} must be divisible by num_chunks={num_chunks}"
        )

        self.num_chunks = num_chunks
        self.n_power_iterations = n_power_iterations
        self.eps = eps
        self.alpha = alpha
        self.version = version
        # _sn_version mirrors the per-chunk class so checkpoint code that
        # sniffs the version key keeps working.
        self.register_buffer('_sn_version', torch.tensor(version))

        K = num_chunks
        m_per = weight.shape[0] // K
        n = weight.shape[1]
        weight_3d = weight.detach().reshape(K, m_per, n)

        # Burn-in u, v with power iteration on the initial weight so they
        # land near the true singular vectors before training starts.
        u = F.normalize(
            torch.randn(K, m_per, dtype=weight.dtype, device=weight.device),
            dim=-1, eps=eps,
        )
        v = F.normalize(
            torch.randn(K, n, dtype=weight.dtype, device=weight.device),
            dim=-1, eps=eps,
        )
        with torch.no_grad():
            burn_in = 20 if init_norm_to_current else n_power_iterations
            for _ in range(burn_in):
                u = F.normalize(
                    torch.bmm(weight_3d, v.unsqueeze(-1)).squeeze(-1),
                    dim=-1, eps=eps,
                )
                v = F.normalize(
                    torch.bmm(weight_3d.transpose(-2, -1), u.unsqueeze(-1)).squeeze(-1),
                    dim=-1, eps=eps,
                )

        self.register_buffer('_u', u.contiguous())
        self.register_buffer('_v', v.contiguous())

        # Initial scale: if init_norm_to_current, choose scale so the
        # parametrized output equals the original weight (sigma/sigma = 1).
        if init_norm_to_current:
            sigma = torch.bmm(
                u.unsqueeze(1),
                torch.bmm(weight_3d, v.unsqueeze(-1)),
            ).squeeze(-1).squeeze(-1).float() + eps  # (K,)
        else:
            sigma = torch.ones(K, dtype=torch.float32, device=weight.device)

        if version == 1:
            init_value = sigma
        elif version == 2:
            t = (sigma - alpha).clamp_min(_EPS)
            # Numerically-stable inverse softplus: log(exp(t) - 1) overflows
            # fp32 once t > ~88. The identity log(exp(t) - 1) = t + log1p(-exp(-t))
            # holds for all t > 0 and stays finite for any fp32.
            init_value = t + torch.log1p(-torch.exp(-t))
        else:
            raise ValueError(f'Unsupported version: {version}')

        # 16-byte alignment for FSDP: pad the K active scale values up to the
        # next multiple of 4 fp32 elements (= 16 bytes). One pad block per
        # chunked layer total — no per-chunk replication.
        pad_len = ((K + 3) // 4) * 4
        scale_init = torch.zeros(pad_len, dtype=torch.float32, device=weight.device)
        scale_init[:K] = init_value.float()
        self.scale = nn.Parameter(scale_init.view(1, pad_len))

        # Per-chunk renorm mask. 1.0 = apply spectral norm; 0.0 = identity
        # passthrough for that chunk (used by _AttnSNReweight when V should
        # not be renormed). Padded to the same pad_len as `scale` for
        # 16-byte alignment safety; only [:K] is consulted by forward.
        # persistent=False: the mask is fully determined by __init__ from
        # `renorm_values`, so it never needs to survive a checkpoint
        # round-trip and we don't want it surfacing as a missing key when
        # loading older checkpoints.
        mask_init = torch.ones(pad_len, dtype=torch.float32, device=weight.device)
        self.register_buffer('_renorm_mask', mask_init, persistent=False)

    def forward(self, weight: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        K = self.num_chunks
        m_per = weight.shape[0] // K
        n = weight.shape[1]
        dtype = weight.dtype

        # reshape (not view) tolerates non-contiguous weight tensors that
        # parametrize occasionally hands us.
        weight_3d = weight.reshape(K, m_per, n)

        if self.training:
            # Match _SpectralNorm semantics: power iteration runs without
            # autograd tracking; the updated u, v are persisted in buffers.
            with torch.no_grad():
                u = self._u
                v = self._v
                for _ in range(self.n_power_iterations):
                    u = F.normalize(
                        torch.bmm(weight_3d, v.unsqueeze(-1)).squeeze(-1),
                        dim=-1, eps=self.eps,
                    )
                    v = F.normalize(
                        torch.bmm(weight_3d.transpose(-2, -1), u.unsqueeze(-1)).squeeze(-1),
                        dim=-1, eps=self.eps,
                    )
                self._u.copy_(u)
                self._v.copy_(v)

        # Clone u, v out of the buffer so the autograd graph for sigma
        # doesn't see the in-place power-iteration update.
        u_c = self._u.clone(memory_format=torch.contiguous_format)
        v_c = self._v.clone(memory_format=torch.contiguous_format)
        # sigma_k = u_k^T W_k v_k, batched.
        # (K, 1, m) @ (K, m, n) @ (K, n, 1) -> (K, 1, 1) -> (K,)
        sigma = torch.bmm(
            u_c.unsqueeze(1),
            torch.bmm(weight_3d, v_c.unsqueeze(-1)),
        ).squeeze(-1).squeeze(-1)

        # Active scale values are the first K entries of the padded buffer.
        scale = self.scale.view(-1)[:K]  # (K,)
        if self.version == 1:
            pass
        elif self.version == 2:
            scale = F.softplus(scale) + self.alpha
        else:
            raise ValueError(f'Unsupported version: {self.version}')

        # Match _snr_inner_forward semantics: scale in fp32, weight*scale
        # promotes to fp32, then cast back to the original dtype.
        scale_eff = scale.float() / (sigma.float() + self.eps)  # (K,)
        # Apply renorm mask: masked-out chunks (mask=0) pass through with
        # scale_eff=1, equivalent to nn.Identity for those chunks. The mask
        # is padded for alignment; slice off the active K entries.
        mask = self._renorm_mask[:K]
        scale_eff = mask * scale_eff + (1.0 - mask)
        scale_eff = scale_eff.view(K, 1, 1)

        y = weight_3d * scale_eff
        if dtype in (torch.float16, torch.bfloat16):
            y = y.to(dtype)
        return y.reshape(K * m_per, n)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        # Backward compat: convert the per-chunk format (parts.{i}._u / _v / scale / _sn_version)
        # into the stacked tensors this class holds.
        if any(k.startswith(f'{prefix}parts.') for k in state_dict):
            K = self.num_chunks
            u = self._u.detach().clone()
            v = self._v.detach().clone()
            scale_flat = torch.zeros(self.scale.shape[1], dtype=torch.float32, device=self.scale.device)
            versions = set()
            for i in range(K):
                p = f'{prefix}parts.{i}.'
                if f'{p}_u' not in state_dict:
                    # This chunk was an nn.Identity (the V of a qkv trained with renorm_values=False):
                    # pass it through unchanged.
                    self._renorm_mask[i] = 0.0
                    continue
                u[i] = state_dict.pop(f'{p}_u').to(u)
                v[i] = state_dict.pop(f'{p}_v').to(v)
                scale_flat[i] = state_dict.pop(f'{p}scale').reshape(-1)[0].float()
                version = state_dict.pop(f'{p}_sn_version', None)
                # Checkpoints written before `_sn_version` existed use version-1 semantics.
                versions.add(int(version) if version is not None else 1)
            if len(versions) > 1:
                raise ValueError(f'Chunks of {prefix} disagree on the spectral-norm version: {versions}')
            state_dict[f'{prefix}_u'] = u
            state_dict[f'{prefix}_v'] = v
            state_dict[f'{prefix}scale'] = scale_flat.view(1, -1)
            state_dict[f'{prefix}_sn_version'] = torch.tensor(versions.pop() if versions else self.version)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
        self.version = int(self._sn_version.item())


class _AttnSNReweight(_ChunkedSNReweight):
    def __init__(self, weight: torch.Tensor, *args, init_norm_to_current: bool = False, renorm_values: bool = False, **kwargs):
        super().__init__(weight, 3, *args, init_norm_to_current=init_norm_to_current, **kwargs)

        if not renorm_values:
            # V chunk (index 2) should pass through unchanged. Flip the renorm
            # mask in place so the batched forward sets scale_eff[2] = 1.
            self._renorm_mask[2] = 0.0


def enable_spectral_reparam(model: Union[nn.Module, List[nn.Module]],
                            n_power_iterations: int = 1,
                            eps: float = 1e-6,
                            init_norm_to_current: bool = False,
                            renorm_values: bool = True,
                            renorm_mlp: bool = True,
                            renorm_proj: bool = None,
                            state_dict_guidance=None):
    if isinstance(model, (list, tuple)):
        for i, sub in enumerate(model):
            sub_sd = state_dict_guidance[i] if isinstance(state_dict_guidance, (list, tuple)) else state_dict_guidance
            enable_spectral_reparam(sub, n_power_iterations=n_power_iterations, eps=eps,
                                    init_norm_to_current=init_norm_to_current, renorm_values=renorm_values,
                                    renorm_mlp=renorm_mlp, renorm_proj=renorm_proj, state_dict_guidance=sub_sd)
        return

    print('Enabling spectral reparametrization')
    args = dict(n_power_iterations=n_power_iterations, dim=0, eps=eps, init_norm_to_current=init_norm_to_current)
    visited_prefixes = set()

    if renorm_proj is None:
        renorm_proj = _PROJ_REPARAM

    def wanted(name: str, default: bool = True) -> bool:
        # With a state dict, parametrize exactly the layers that hold spectral-norm state in it
        # (batched, per-chunk `parts.*` or version-1 layouts). A layer with only
        # `.parametrizations.weight.original` (e.g. DAMP-only) is not spectral. Otherwise use `default`.
        if state_dict_guidance is None:
            return default
        prefix = f'{name}.parametrizations.weight.'
        return any(k.startswith(prefix) and k.endswith(('._u', '._v', '.scale', '._sn_version'))
                   for k in state_dict_guidance)

    def parametrize_linear(linear: nn.Linear):
        parametrize.register_parametrization(
            linear,
            'weight',
            _SNReweight(linear.weight, **args)
        )

    for name, mod in model.named_modules():
        pref = '.'.join(name.split('.')[:-1])
        if pref in visited_prefixes:
            continue

        if isinstance(mod, Attention) or name.endswith('.attn'):
            if hasattr(mod, 'qkv') and wanted(f'{name}.qkv'):
                parametrize.register_parametrization(
                    mod.qkv,
                    'weight',
                    _AttnSNReweight(mod.qkv.weight, renorm_values=renorm_values, **args),
                )
            if hasattr(mod, 'proj') and wanted(f'{name}.proj', default=renorm_proj):
                parametrize_linear(mod.proj)
            visited_prefixes.add(name)
        elif name.endswith('mlp') and renorm_mlp and hasattr(mod, 'w12'):
            if wanted(f'{name}.w12'):
                parametrize.register_parametrization(
                    mod.w12,
                    'weight',
                    _ChunkedSNReweight(mod.w12.weight, num_chunks=2, **args),
                )
            if wanted(f'{name}.w3'):
                parametrize_linear(mod.w3)
            visited_prefixes.add(name)
        elif isinstance(mod, nn.Linear) and 'patch_generator' not in name and wanted(name):
            parametrize_linear(mod)


def configure_spectral_reparam_from_args(model: nn.Module, args, state_dict_guidance=None):
    spectral_reparam = getattr(args, 'spectral_reparam', False)
    if isinstance(spectral_reparam, bool) and spectral_reparam:
        enable_spectral_reparam(model, init_norm_to_current=True, state_dict_guidance=state_dict_guidance)
    elif isinstance(spectral_reparam, dict):
        enable_spectral_reparam(model, init_norm_to_current=True, state_dict_guidance=state_dict_guidance,
                                **spectral_reparam)


def realize_parametrized_weights(model: nn.Module) -> int:
    """Touch every parametrized attribute once so the `parametrize.cached()`
    cache is populated before the forward runs. Must be called inside a
    `parametrize.cached()` context.

    Why: spectral-norm power iteration runs inside the parametrization's
    forward. With grad checkpointing, the original forward triggers the
    power iteration (saving ~13 tensors per layer), but the recompute hits
    the cache and skips it (saving ~5), producing a tensor-count mismatch
    that crashes `torch.utils.checkpoint`. Pre-realizing makes both paths
    cache-hits with identical saved-tensor counts.
    """
    n = 0
    for sub in model.modules():
        if parametrize.is_parametrized(sub):
            for name in list(sub.parametrizations.keys()):
                getattr(sub, name)
                n += 1
    return n


def disable_parametrizations(model: nn.Module):
    """Merge every weight parametrization in `model` into a plain weight: the weight the model computes with in eval
    mode. In training mode a spectral-reparam weight's forward runs a power-iteration step, so the merge runs with every
    module in eval mode, and each module's training flag is restored afterwards."""
    print('Disabling Parametrizations')
    modes = [(mod, mod.training) for mod in model.modules()]
    model.eval()
    try:
        for name, mod in model.named_modules():
            if parametrize.is_parametrized(mod):
                parametrize.remove_parametrizations(mod, 'weight')
    finally:
        for mod, training in modes:
            mod.training = training


# Backward-compat alias
disable_spectral_reparam = disable_parametrizations


@contextmanager
def allow_proj_reparam(allow: bool = False):
    global _PROJ_REPARAM

    prev = _PROJ_REPARAM
    _PROJ_REPARAM = allow

    yield

    _PROJ_REPARAM = prev


if __name__ == '__main__':
    import argparse
    import os
    from . import radio_model as create_model  # run as `python -m radio.enable_spectral_reparam`

    parser = argparse.ArgumentParser(description='Remove parametrization from state dict')
    parser.add_argument('--checkpoint', type=str, required=True, help='The checkpoint to load')
    parser.add_argument('--output', type=str, default='', help='Where to store the checkpoint')
    parser.add_argument('--release', default=False, action='store_true', help='Prune extraneous checkpoint fields')
    parser.add_argument('--strict', default=False, action='store_true', help='Strictly load the state dict')

    args = parser.parse_args()

    if not args.output:
        chk_dir, chk_name = os.path.split(args.checkpoint)
        args.output = os.path.join(chk_dir, f'clean_{chk_name}')
        print(f'Set output to "{args.output}"')

    chk = torch.load(args.checkpoint, map_location='cpu', mmap=True)

    model = create_model.create_model_from_args(chk['args'])

    key = 'base_model.'
    mod_state = dict()
    extra_state = dict()
    for k, v in chk['state_dict'].items():
        if k.startswith(key):
            mod_state[k[len(key):]] = v
        else:
            extra_state[k] = v

    chk_load_info = model.load_state_dict(mod_state, strict=args.strict)
    if chk_load_info.unexpected_keys or chk_load_info.missing_keys:
        print(chk_load_info)

    if chk['args'].spectral_reparam:
        disable_parametrizations(model)

    if hasattr(chk['args'], 'dtype'):
        model.to(dtype=chk['args'].dtype)

    mod_state = model.state_dict()
    final_state = dict()
    final_state.update({f'{key}{k}': v for k, v in mod_state.items()})
    final_state.update(extra_state)

    chk['state_dict'] = final_state
    chk['args'].spectral_reparam = False

    if args.release:
        chk = {
            'arch': chk['arch'],
            'epoch': chk['epoch'],
            'state_dict': chk['state_dict'],
            'args': chk['args'],
        }

    torch.save(chk, args.output)
    pass
