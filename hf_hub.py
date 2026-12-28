# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Export a RADIO checkpoint to the Hugging Face format: `config.json`, the weights, and the `radio/` code that
`trust_remote_code` loads. Check it against the torch.hub model, then save it to a directory or push it.

Usage:

    python3 hf_hub.py --checkpoint-path <file> --version <RESOURCE_MAP name> [--adaptor-names a,b,c]
        [--pos-embed-mode resize|crop] [--compare-sizes HxW,HxW] [--device cuda] [--save-dir DIR]
        [--hf-repo REPO --push [--revision BRANCH] [--commit-message MSG]]

Examples:

    python3 hf_hub.py --checkpoint-path c-radio_v5-h.pth.tar --version c-radio_v5-h \
        --adaptor-names siglip2,dino_v3_7b,sam --save-dir ./c-radio_v5-h_hf
    python3 hf_hub.py --hf-repo nvidia/RADIO --checkpoint-path radio_v2.1_bf16.pth.tar --version radio_v2.1 --push

The model must equal torch.hub's (`hubconf.radio_model`) on one seeded uniform-random image per compared size, or the
script exits with status 1 before saving or pushing. The saved or pushed config lists no adaptors, so the model returns
backbone outputs. The adaptor weights are saved; set `config.adaptor_names` before `from_pretrained` to build them.
"""
import argparse
import functools
import itertools
import json
import os
import sys
from argparse import Namespace
from typing import Dict, List, Optional, Tuple
from warnings import warn as warning

from timm.models import clean_state_dict
import torch
import torch.nn.functional as F

from hubconf import get_prefix_state_dict
from radio.adaptor_base import RadioOutput
from radio.adaptor_module_factory import get_mlp_info_from_state
from radio.hf_model import RADIOConfig, RADIOModel
from radio.enable_spectral_reparam import configure_spectral_reparam_from_args, disable_spectral_reparam
from radio.radio_model import has_cls_token_per_teacher

# Checkpoint args that an HF config cannot hold.
_INVALID_ARGS = ("enable-cudnn-attention", "device", "damp")


def replace_prefix_in_state_dict(state_dict, old_prefix, new_prefix, replace_all=False):
    new_state_dict = {}
    for key, value in state_dict.items():
        if replace_all:
            # Replace all occurrences of the old prefix with the new one
            new_key = key.replace(old_prefix, new_prefix)
        else:
            # Replace only the first occurrence of the old prefix
            new_key = key.replace(old_prefix, new_prefix, 1)
        new_state_dict[new_key] = value
    return new_state_dict


def load_checkpoint(path: str) -> Tuple[Namespace, Dict[str, torch.Tensor]]:
    """The checkpoint's args (without the attributes an HF config cannot hold) and its cleaned state dict. Uses the EMA
    weights when present, whose spectral weights are already realized."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_args = checkpoint["args"]
    for name in _INVALID_ARGS:
        if hasattr(model_args, name):
            print(f'Removing attribute: {name}!')
            delattr(model_args, name)
    if "state_dict_ema" in checkpoint:
        state_dict = checkpoint["state_dict_ema"]
        # Disable spectral reparametrization for EMA model.
        model_args.spectral_reparam = False
        model_args.spectral_heads = False
        model_args.damp = None
    else:
        state_dict = checkpoint["state_dict"]
    return model_args, clean_state_dict(state_dict)


def _head_versions(model_args, tconf: dict, adaptor_state: Dict[str, torch.Tensor]):
    """The summary and feature MLP versions of one teacher's heads, resolved as `GenericAdaptor` resolves them from a
    state dict:
    - the teacher's `summary_mlp_version` / `spatial_mlp_version`;
    - for the summary head, else the teacher's `mlp_version`;
    - else the checkpoint's `mlp_version` / `spatial_mlp_version`;
    - a feature head stored as 'attn' with RoPE keys (`norm_attn_pre`) is 'attn_rope'."""
    summary = tconf.get('summary_mlp_version', tconf.get('mlp_version', model_args.mlp_version))
    feature = tconf.get('spatial_mlp_version',
                        getattr(model_args, 'spatial_mlp_version', None) or model_args.mlp_version)
    if feature == 'attn' and any(k.startswith('feature.') and 'norm_attn_pre' in k for k in adaptor_state):
        feature = 'attn_rope'
    return summary, feature


def adaptor_config(model_args, state_dict: Dict[str, torch.Tensor], adaptor_name: str) -> Tuple[dict, dict]:
    """One adaptor's `RADIOConfig.adaptor_configs` entry, and its weights under `summary.*` / `feature.*`, from the
    teacher named `adaptor_name`. A teacher whose summary head was dropped (`use_summary: False`) gets no 'summary'
    entry."""
    teachers = model_args.teachers
    for tidx, tconf in enumerate(teachers):
        if tconf["name"] == adaptor_name:
            break
    else:
        raise ValueError(
            f'Unable to find the specified adaptor name. Known names: {list(t["name"] for t in teachers)}'
        )

    # The trailing '.' keeps `_heads.1.` from matching `_heads.10.*`.
    pf_idx_head = f"_heads.{tidx}."
    pf_name_head = f"_heads.{adaptor_name}."
    pf_idx_feat = f"_feature_projections.{tidx}."
    pf_name_feat = f"_feature_projections.{adaptor_name}."

    adaptor_state = dict()
    for k, v in state_dict.items():
        if k.startswith(pf_idx_head):
            adaptor_state["summary." + k[len(pf_idx_head):]] = v
        elif k.startswith(pf_name_head):
            adaptor_state["summary." + k[len(pf_name_head):]] = v
        elif k.startswith(pf_idx_feat):
            adaptor_state["feature." + k[len(pf_idx_feat):]] = v
        elif k.startswith(pf_name_feat):
            adaptor_state["feature." + k[len(pf_name_feat):]] = v

    summary_version, feature_version = _head_versions(model_args, tconf, adaptor_state)
    config = dict()
    if any(k.startswith("summary.") for k in adaptor_state):
        info_version = summary_version['type'] if isinstance(summary_version, dict) else summary_version
        input_dim, hidden_dim, output_dim, num_inner = get_mlp_info_from_state(info_version, adaptor_state,
                                                                               "summary.")
        config["summary"] = dict(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim,
                                 num_inner=num_inner, version=summary_version)
    input_dim, hidden_dim, output_dim, num_inner = get_mlp_info_from_state(feature_version, adaptor_state, "feature.")
    config["feature"] = dict(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim, num_inner=num_inner,
                             version=feature_version, upsample_factor=tconf.get("fd_upsample_factor", 1),
                             upsample_rank=tconf.get("fd_upsample_rank", None))
    if has_cls_token_per_teacher(model_args):
        config["head_idx"] = tconf.get('token_slot', tidx)
    else:
        config["head_idx"] = 0
    return config, adaptor_state


def build_hf_model(checkpoint_path: str, version: str, adaptor_names: Optional[List[str]] = None,
                   pos_embed_mode: Optional[str] = None) -> RADIOModel:
    """The HF model of a checkpoint, on CPU in eval mode, with the weights of the backbone, the input conditioner, the
    feature normalizers and the named adaptors."""
    model_args, state_dict = load_checkpoint(checkpoint_path)
    adaptor_names = list(adaptor_names or [])
    adaptor_configs, adaptor_states = dict(), dict()
    for name in adaptor_names:
        adaptor_configs[name], adaptor_states[name] = adaptor_config(model_args, state_dict, name)

    feat_norm_sd = get_prefix_state_dict(state_dict, '_feature_normalizer.')
    feature_normalizer_config = {"embed_dim": feat_norm_sd['mean'].shape[0]} if feat_norm_sd else None
    inter_feat_norm_sd = get_prefix_state_dict(state_dict, '_intermediate_feature_normalizer.')
    inter_feature_normalizer_config = None
    if inter_feat_norm_sd:
        inter_feature_normalizer_config = {
            "num_intermediates": inter_feat_norm_sd['means'].shape[0],
            "embed_dim": inter_feat_norm_sd['means'].shape[1],
            "rot_per_layer": inter_feat_norm_sd['rotation'].ndim == 3,
        }

    config = RADIOConfig(
        vars(model_args),
        version=version,
        adaptor_names=adaptor_names,
        adaptor_configs=adaptor_configs,
        feature_normalizer_config=feature_normalizer_config,
        inter_feature_normalizer_config=inter_feature_normalizer_config,
        pos_embed_mode=pos_embed_mode,
    )
    model = RADIOModel(config)

    # Configure spectral reparametrization if needed before loading weights
    mod_state_dict = get_prefix_state_dict(state_dict, "base_model.")
    spectral = getattr(model_args, 'spectral_reparam', False)
    if spectral:
        configure_spectral_reparam_from_args(model.model, model_args, state_dict_guidance=mod_state_dict)
    key_warn = model.model.load_state_dict(mod_state_dict, strict=False)
    if key_warn.missing_keys:
        warning(f"Missing keys in state dict: {key_warn.missing_keys}")
    if key_warn.unexpected_keys:
        warning(f"Unexpected keys in state dict: {key_warn.unexpected_keys}")
    # Disable spectral reparametrization after loading to materialize the weights
    if spectral:
        disable_spectral_reparam(model.model)
        model_args.spectral_reparam = False

    for name, adaptor_state in adaptor_states.items():
        adaptor_state = replace_prefix_in_state_dict(adaptor_state, "summary.", "head_mlp.")
        adaptor_state = replace_prefix_in_state_dict(adaptor_state, "feature.", "feat_mlp.")
        model.adaptors[name].load_state_dict(adaptor_state)

    model.input_conditioner.load_state_dict(get_prefix_state_dict(state_dict, "input_conditioner."))
    if feat_norm_sd:
        model.radio_model.feature_normalizer.load_state_dict(feat_norm_sd)
    if inter_feat_norm_sd:
        model.radio_model.inter_feature_normalizer.load_state_dict(inter_feat_norm_sd)
    return model.eval()


def _as_dict(out) -> Dict[str, RadioOutput]:
    """Model outputs as {name: RadioOutput}. A model without adaptors gives 'backbone' alone."""
    if isinstance(out, dict):
        return out
    return dict(backbone=RadioOutput(out[0], out[1]))


def _compare(key: str, x: Optional[torch.Tensor], y: Optional[torch.Tensor], atol: float, rtol: float) -> dict:
    """The row of one tensor pair. When either side is None or the shapes differ, nothing is computed: `same_shape`
    and `close` are False, and `max_abs` and `min_cos` are None. `shape` is None when either side is None."""
    if x is None or y is None or tuple(x.shape) != tuple(y.shape):
        shape = None if x is None or y is None else list(x.shape)
        return dict(key=key, shape=shape, same_shape=False, max_abs=None, min_cos=None, close=False)
    xf, yf = x.float(), y.float()
    return dict(key=key, shape=list(x.shape), same_shape=True, max_abs=float((xf - yf).abs().max()),
                min_cos=float(F.cosine_similarity(xf.reshape(-1, xf.shape[-1]), yf.reshape(-1, yf.shape[-1]),
                                                  dim=-1).min()),
                close=bool(torch.allclose(xf, yf, atol=atol, rtol=rtol)))


def compare_outputs(a, b, atol: float = 1e-4, rtol: float = 1e-3) -> List[dict]:
    """One row per summary and feature tensor of `a` and `b`, over the output names of both (`b`'s order, then the
    names only `a` has). List features pair by index, one row per element.

    Each row holds `key`, `shape` (`a`'s; None when a side has no tensor), `same_shape`, the max abs difference
    (`max_abs`), the minimum per-token (last-dim) cosine (`min_cos`), and `close`, which is torch.allclose(atol, rtol).
    A summary that is None on both sides gives no row. Where the sides cannot be compared, the row has `same_shape` and
    `close` False and `max_abs` and `min_cos` None:
    - an output name on one side only (one row, keyed by the name);
    - a tensor that is None on one side only;
    - a list on one side only;
    - a list element without a partner, when the lists differ in length;
    - different shapes."""
    a, b = _as_dict(a), _as_dict(b)
    rows = []
    for name in list(b) + [n for n in a if n not in b]:
        if name not in a or name not in b:
            rows.append(_compare(name, None, None, atol, rtol))
            continue
        for kind in ("summary", "features"):
            key, x, y = f"{name}.{kind}", getattr(a[name], kind), getattr(b[name], kind)
            if x is None and y is None:
                continue
            x_list, y_list = isinstance(x, (list, tuple)), isinstance(y, (list, tuple))
            if x_list and y_list:
                rows.extend(_compare(f"{key}[{i}]", xi, yi, atol, rtol)
                            for i, (xi, yi) in enumerate(itertools.zip_longest(x, y)))
            elif x_list or y_list:
                rows.append(_compare(key, None, None, atol, rtol))
            else:
                rows.append(_compare(key, x, y, atol, rtol))
    return rows


@torch.no_grad()
def compare_with_hub(hf_model: RADIOModel, checkpoint_path: str, adaptor_names: List[str],
                     sizes: List[Tuple[int, int]], device: str) -> List[dict]:
    """`hf_model` against `hubconf.radio_model(version=checkpoint_path)` in the HF model's position-embedding mode
    (`model.patch_generator.pos_embed_mode`, when the backbone has one), on one seeded uniform-random image per (H, W)
    in `sizes` (`torch.rand` from one CPU generator, seed 0). Returns `compare_outputs` rows plus 'size'.

    Moves `hf_model` to `device` in place, in eval mode."""
    from hubconf import radio_model as load_radio_model
    mode = getattr(getattr(hf_model.model, 'patch_generator', None), 'pos_embed_mode', None)
    hub = load_radio_model(version=checkpoint_path, adaptor_names=adaptor_names, pos_embed_mode=mode)
    hub = hub.to(device).eval()
    hf = hf_model.to(device).eval()
    generator = torch.Generator().manual_seed(0)
    rows = []
    for h, w in sizes:
        x = torch.rand((1, 3, h, w), generator=generator).to(device)
        rows.extend(dict(size=[h, w], **row) for row in compare_outputs(hf(x), hub(x)))
    return rows


def preprocessor_config(preferred_resolution) -> dict:
    """The image-processor config published with C-RADIOv4-H. A CLIPImageProcessor that only converts to RGB and
    rescales to [0, 1]; RADIO normalizes inside the model."""
    h, w = preferred_resolution
    return {"crop_size": {"height": h, "width": w}, "do_center_crop": False, "do_convert_rgb": True,
            "do_normalize": False, "do_rescale": True, "do_resize": False,
            "image_processor_type": "CLIPImageProcessor", "processor_class": "CLIPProcessor", "resample": 3,
            "size": {"shortest_edge": min(h, w)}}


def _without_adaptor_names(model: RADIOModel, action):
    """Run `action()` with `model.config.adaptor_names` cleared: the saved config defaults to backbone outputs."""
    RADIOConfig.register_for_auto_class()
    RADIOModel.register_for_auto_class("AutoModel")
    names = model.config.adaptor_names
    model.config.adaptor_names = None
    try:
        return action()
    finally:
        model.config.adaptor_names = names


def _save_with_preprocessor_config(model: RADIOModel, save_dir: str, **kwargs) -> None:
    """The model class's `save_pretrained` (with the code bundle), then `preprocessor_config.json`."""
    type(model).save_pretrained(model, save_dir, **kwargs)
    with open(os.path.join(save_dir, "preprocessor_config.json"), "w") as f:
        json.dump(preprocessor_config(model.config.preferred_resolution), f, indent=2)


def save_hf_model(model: RADIOModel, save_dir: str) -> None:
    """`save_pretrained` with the code bundle, plus `preprocessor_config.json`."""
    _without_adaptor_names(model, lambda: _save_with_preprocessor_config(model, save_dir))


def push_hf_model(model: RADIOModel, repo: str, commit_message: Optional[str] = None,
                  revision: Optional[str] = None) -> str:
    """`push_to_hub` of the files `save_hf_model` writes, `preprocessor_config.json` included: to the branch
    `revision` if given, else as a new pull request."""
    kwargs = {"commit_message": commit_message}
    if revision:
        kwargs["revision"] = revision
        print(f"Pushing to existing branch: {revision}")
    else:
        kwargs["create_pr"] = True
        print("Creating new PR")
    # push_to_hub writes the files it uploads with `self.save_pretrained`; for this push, that also writes
    # preprocessor_config.json.
    model.save_pretrained = functools.partial(_save_with_preprocessor_config, model)
    try:
        return _without_adaptor_names(model, lambda: model.push_to_hub(repo, **kwargs))
    finally:
        del model.save_pretrained


def _sizes(text: str) -> List[Tuple[int, int]]:
    return [tuple(int(v) for v in part.split("x")) for part in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-path", help="Path to the pretrained weights", required=True)
    parser.add_argument("--version", help="(E-)RADIO model version: a RESOURCE_MAP name", required=True)
    parser.add_argument("--adaptor-names", default=None, type=lambda x: x.split(","),
                        help="Comma-separated list of adaptor names")
    parser.add_argument("--pos-embed-mode", default=None, choices=("resize", "crop"),
                        help="Store this mode in the config (default: the version's resource entry, then the "
                             "checkpoint args)")
    parser.add_argument("--compare-sizes", default=None, type=_sizes,
                        help="HxW,HxW,...: sizes to compare with torch.hub (default: the preferred resolution)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", default=None, help="Save the HF model and preprocessor_config.json here")
    parser.add_argument("--hf-repo", default=None, help="The HuggingFace repo to push to (with --push)")
    parser.add_argument("--push", help="Push the model to HuggingFace", action="store_true")
    parser.add_argument("--commit-message", default=None, type=str, help="The commit message")
    parser.add_argument("--revision", default=None, type=str,
                        help="Branch name to push to (for updating existing PR). If not provided, creates a new PR.")
    args = parser.parse_args()
    if args.push and not args.hf_repo:
        parser.error("--push needs --hf-repo")

    model = build_hf_model(args.checkpoint_path, args.version, args.adaptor_names, args.pos_embed_mode)
    sizes = args.compare_sizes or [tuple(model.config.preferred_resolution)]
    rows = compare_with_hub(model, args.checkpoint_path, args.adaptor_names or [], sizes, args.device)
    for row in rows:
        print(row)
    differ = [row for row in rows if not row["close"]]
    if differ:
        print(f"{len(differ)} outputs differ from torch.hub; nothing saved or pushed.", file=sys.stderr)
        sys.exit(1)
    print("All outputs matched!")

    model.cpu()
    if args.save_dir:
        save_hf_model(model, args.save_dir)
        print(f"Saved to {args.save_dir}")
    if args.push:
        print(f"Pushed to {push_hf_model(model, args.hf_repo, args.commit_message, args.revision)}")


if __name__ == "__main__":
    main()
