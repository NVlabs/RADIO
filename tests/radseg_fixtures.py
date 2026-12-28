"""Tiny CPU models and a stub text adaptor for the RADSeg tests (no network, no HF downloads)."""
import os
import tempfile
from argparse import Namespace

import torch
from torch import nn
import torch.nn.functional as F

from radio.adaptor_generic import GenericAdaptor
from radio.adaptor_mlp import MLP2
from radio.feature_normalizer import FeatureNormalizer
from radio.input_conditioner import get_default_conditioner
from radio.radio_model import RADIOModel, create_model_from_args

TEXT_DIM = 32
EMBED_DIM = 192  # vit_tiny_patch16_224: 3 heads of 64


def tiny_args(**overrides) -> Namespace:
    """A 2-block vit_tiny with CPE (canvas 128 px) and 4 registers: 5 prefix tokens."""
    args = Namespace(
        model='vit_tiny_patch16_224', model_kwargs={'depth': 2}, pretrained=False, in_chans=None,
        input_size=None, num_classes=0, drop=0.0, drop_path=None, drop_block=None, gp='token',
        bn_momentum=None, bn_eps=None, torchscript=False, initial_checkpoint=None, model_norm=False,
        cpe_max_size=128, cls_token_per_teacher=False, register_multiple=None, cpe_num_registers=4,
        teachers=[{'name': 'siglip2', 'type': 'siglip2', 'model': 'siglip2-so400m', 'use_summary': True}],
        spectral_reparam=False, damp=None, dtype=torch.float32, mlp_version='v2',
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def navit_overrides() -> dict:
    """`tiny_args` overrides for C-RADIOv5-B's backbone at tiny size: 2 blocks of navit_tiny (width 192), 1 CLS
    token and 4 registers, p-RoPE 0.75, no position table. A new dict per call: model builds may edit `model_kwargs`."""
    return dict(model='navit_tiny',
                model_kwargs=dict(depth=2, patch_size=16, num_cls_tokens=1, num_registers=4, rope_fraction=0.75),
                cpe_max_size=None, cpe_num_registers=None)


def tiny_radio(seed: int = 0, window_size=None, **arg_overrides) -> RADIOModel:
    torch.manual_seed(seed)
    return RADIOModel(create_model_from_args(tiny_args(**arg_overrides)), get_default_conditioner(), patch_size=None,
                      max_resolution=None, preferred_resolution=None, summary_idxs=torch.tensor([0]),
                      window_size=window_size).eval()


def nontrivial_tail(radio: RADIOModel, seed: int = 5) -> RADIOModel:
    """Give `radio` a final norm and a feature normalizer that are not identities, with random parameters.

    `tiny_radio`, like RADIO models built with `model_norm=False`, has an Identity final norm and no feature
    normalizer.
    """
    g = torch.Generator().manual_seed(seed)
    radio.model.norm = nn.LayerNorm(EMBED_DIM, eps=1e-6)
    normalizer = FeatureNormalizer(EMBED_DIM)
    with torch.no_grad():
        radio.model.norm.weight.copy_(1 + 0.3 * torch.randn(EMBED_DIM, generator=g))
        radio.model.norm.bias.copy_(0.2 * torch.randn(EMBED_DIM, generator=g))
        normalizer.mean.copy_(0.1 * torch.randn(EMBED_DIM, generator=g))
        normalizer.tx.copy_(torch.eye(EMBED_DIM) + 0.05 * torch.randn(EMBED_DIM, EMBED_DIM, generator=g))
    radio.feature_normalizer = normalizer
    return radio


def head_per_token(lang: nn.Module, feats: torch.Tensor) -> torch.Tensor:
    """`lang`'s summary head on every token of (B, C, h, w) features -> (B, D, h, w), as RADSeg's reference path
    applies it."""
    B, C, h, w = feats.shape
    return lang.head_mlp(feats.permute(0, 2, 3, 1).reshape(-1, C)).reshape(B, h, w, -1).permute(0, 3, 1, 2)


def last_block_input(radio: RADIOModel, x: torch.Tensor) -> torch.Tensor:
    """The (B, N, C) tokens entering the backbone's last block when `radio` runs on `x`."""
    kept = []
    handle = radio.model.blocks[-1].register_forward_pre_hook(lambda block, args: kept.append(args[0]))
    try:
        with torch.no_grad():
            radio(x)
    finally:
        handle.remove()
    return kept[0]


class StubTokenizer:
    """List[str] -> LongTensor (B, 16): character codes, deterministic."""

    def __call__(self, texts):
        out = torch.zeros(len(texts), 16, dtype=torch.long)
        for i, t in enumerate(texts):
            ids = [(ord(c) % 96) + 1 for c in t][:16]
            out[i, :len(ids)] = torch.tensor(ids)
        return out


class StubTextAdaptor(GenericAdaptor):
    """A text-capable adaptor: real `head_mlp` / `feat_mlp` from the state, a bag-of-characters text encoder."""

    def __init__(self, main_config, adaptor_config, state):
        super().__init__(main_config, adaptor_config, state)
        self.tokenizer = StubTokenizer()
        self.text_embed = nn.Embedding(97, TEXT_DIM)
        with torch.no_grad():
            self.text_embed.weight.copy_(torch.randn(97, TEXT_DIM, generator=torch.Generator().manual_seed(1)))

    def encode_text(self, text, normalize=False):
        mask = (text != 0).unsqueeze(-1).float()
        x = (self.text_embed(text) * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.normalize(x, dim=-1) if normalize else x


def adaptor_state(seed: int = 0, with_summary: bool = True) -> dict:
    torch.manual_seed(seed)
    state = dict()
    if with_summary:
        state.update({f'summary.{k}': v for k, v in MLP2(EMBED_DIM, 64, TEXT_DIM).state_dict().items()})
    state.update({f'feature.{k}': v for k, v in MLP2(EMBED_DIM, 64, 16).state_dict().items()})
    return state


def stub_text_adaptor(seed: int = 0) -> StubTextAdaptor:
    return StubTextAdaptor(Namespace(mlp_version='v2'), None, adaptor_state(seed))


def tiny_checkpoint(path, teachers, ema_head_offset=None, **arg_overrides) -> str:
    """Save a tiny training-style checkpoint with one summary head (`_heads.i`) per `use_summary` teacher.

    ema_head_offset: if given, the checkpoint also has a `state_dict_ema`, equal to `state_dict` except that the
    summary heads' tensors are shifted by this offset.
    """
    args = tiny_args(teachers=teachers, **arg_overrides)
    model = create_model_from_args(tiny_args(teachers=teachers, **arg_overrides))
    sd = {f'base_model.{k}': v for k, v in model.state_dict().items()}
    sd.pop('base_model.patch_generator.pos_usage', None)
    sd.update({f'input_conditioner.{k}': v for k, v in get_default_conditioner().state_dict().items()})
    for i, t in enumerate(teachers):
        for k, v in adaptor_state(seed=i, with_summary=t.get('use_summary', True)).items():
            kind, rest = k.split('.', 1)
            sd[f'_heads.{i}.{rest}' if kind == 'summary' else f'_feature_projections.{i}.{rest}'] = v
    chk = {'args': args, 'state_dict': sd}
    if ema_head_offset is not None:
        chk['state_dict_ema'] = {k: v + ema_head_offset if k.startswith('_heads.') else v for k, v in sd.items()}
    torch.save(chk, path)
    return str(path)


def fake_load_state_dict_from_url(monkeypatch, path) -> list:
    """Replace hubconf's downloads with fakes that serve the checkpoint at `path`: `load_state_dict_from_url` (for a
    .pth.tar URL) loads it, and `download_url_to_file` (for a .safetensors URL) writes it as safetensors to the
    destination. The torch.hub cache is a new empty directory next to `path`, so no cached file is read. Returns the
    list of the URLs the fakes are called with."""
    import hubconf
    from radio.safetensors_checkpoint import save_checkpoint
    urls = []

    def fetch(url, **kwargs):
        urls.append(url)
        return torch.load(path, map_location='cpu', weights_only=False)

    def download(url, destination, *args, **kwargs):
        urls.append(url)
        save_checkpoint(torch.load(path, map_location='cpu', weights_only=False), destination)

    monkeypatch.setattr(hubconf, 'load_state_dict_from_url', fetch)
    monkeypatch.setattr(hubconf, 'download_url_to_file', download)
    monkeypatch.setattr(torch.hub, '_hub_dir', tempfile.mkdtemp(prefix='torch_hub', dir=os.path.dirname(str(path))))
    return urls
