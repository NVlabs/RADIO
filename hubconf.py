# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

dependencies = ["torch", "timm", "einops"]

import copy
import importlib.util
import inspect
import os
from typing import Dict, Any, Optional, Union, List
from urllib.parse import urlparse
import warnings

import torch
from torch.hub import download_url_to_file, get_dir, load_state_dict_from_url

from timm.models import clean_state_dict

from radio.adaptor_registry import adaptor_registry
from radio.caption import (COORD_BINS, CaptionDecoder, CaptionDecoderConfig, CaptionTokenizer, MISTRAL_7B_TOKEN_IDS,
                           RADIOCaptioner, TOKENIZER_NAME, check_backbone_tokens)
from radio.common import DEFAULT_VERSION, RadioResource, RESOURCE_MAP, resolve_pos_embed_mode
from radio.enable_damp import configure_damp_from_args
from radio.enable_spectral_reparam import disable_spectral_reparam, configure_spectral_reparam_from_args
from radio.feature_normalizer import FeatureNormalizer, IntermediateFeatureNormalizer
from radio.radio_model import RADIOModel, create_model_from_args, has_cls_token_per_teacher, summary_idxs_from_args
from radio.radseg import (RADSeg, PRESET_SETTINGS, default_text_adaptor, resolve_preset,
                          radseg_backbone)
from radio.sam import RADIOSamDecoder
from radio.input_conditioner import get_default_conditioner
from radio.vit_patch_generator import ViTPatchGenerator, set_pos_embed_mode
from radio.vitdet import apply_vitdet_arch, VitDetArgs


def radio_model(
    version: str = "",
    progress: bool = True,
    adaptor_names: Union[str, List[str]] = None,
    neck_name: Optional[str] = None,
    vitdet_window_size: Optional[int] = None,
    return_checkpoint: bool = False,
    use_ema: bool = True,
    pos_embed_mode: Optional[str] = None,
    **kwargs,
) -> RADIOModel:
    """Build a RADIO model from a `RESOURCE_MAP` name or a checkpoint path.

    A checkpoint (a path, or the file of a `RESOURCE_MAP` URL) is either a pickled torch checkpoint (`.pth.tar`) or a
    `.safetensors` file written by `radio.safetensors_checkpoint.save_checkpoint`, which needs the `safetensors`
    package.

    pos_embed_mode: how the `ViTPatchGenerator` maps its learned position-embedding canvas onto an
        input's patch grid. At eval:

        - 'resize': interpolate the whole canvas to (max side, max side), then take the top-left grid
          (the original behaviour).
        - 'crop': take the exact top-left cells of the canvas, as C-RADIOv5 was trained. A grid larger
          than the canvas crops the canvas to the input's aspect ratio and interpolates that.

        The mode is the first of: this argument; the `RadioResource.pos_embed_mode` of `version`; the
        checkpoint's `args.pos_embed_mode`; otherwise 'resize'. Models without a `ViTPatchGenerator`
        (E-RADIO, NaViT) ignore the mode; a mode from this argument or the resource entry then triggers a
        warning that it was not applied. A mode from the checkpoint's own args does not: a NaViT release file
        carries the `navit` flag of its training config, and has no position table to apply it to.
    """
    if not version:
        version = DEFAULT_VERSION

    if os.path.isfile(version):
        chk = _load_checkpoint(version)
        resource = RadioResource(version, patch_size=None, max_resolution=None, preferred_resolution=None)
    else:
        resource = RESOURCE_MAP[version]
        if not resource.supports_vitdet and vitdet_window_size is not None:
            raise ValueError(
                f"vitdet_window_size is not supported for {version}. "
                "Please set it to None or use a different version."
            )
        chk = _fetch_checkpoint(resource.url, progress)

    if use_ema and "state_dict_ema" in chk:
        state_dict = chk["state_dict_ema"]
        chk['args'].spectral_reparam = False
        chk['args'].spectral_heads = False
        chk['args'].damp = None
    else:
        state_dict = chk["state_dict"]

    args = chk["args"]
    mod = create_model_from_args(args)

    mod_state_dict = get_prefix_state_dict(state_dict, "base_model.")
    mode, mode_source = resolve_pos_embed_mode(pos_embed_mode, resource, args)
    num_set = set_pos_embed_mode(mod, mode)
    if mode_source != 'default':
        if num_set:
            print(f'RADIO: pos_embed_mode={mode!r} (from {mode_source})')
        elif mode_source in ('argument', 'resource'):
            warnings.warn(f'RADIO: pos_embed_mode={mode!r} (from {mode_source}) was not applied: '
                          f'{type(mod).__name__} has no ViTPatchGenerator, so there is no position-embedding '
                          'canvas to resize or crop.')

    # Checkpoints from before spectral reparametrization (e.g. radio_v1) have no `spectral_reparam` field.
    if getattr(args, 'spectral_reparam', False):
        configure_spectral_reparam_from_args(mod, args, state_dict_guidance=mod_state_dict)

    if getattr(args, 'damp', None):
        configure_damp_from_args(mod, args)

    state_dict = clean_state_dict(state_dict)

    key_warn = mod.load_state_dict(mod_state_dict, strict=False)
    if key_warn.missing_keys:
        warnings.warn(f'Missing keys in state dict: {key_warn.missing_keys}')
    if key_warn.unexpected_keys:
        warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')

    if getattr(chk['args'], 'spectral_reparam', False):
        # Spectral reparametrization uses PyTorch's "parametrizations" API. The idea behind
        # the method is that instead of there being a `weight` tensor for certain Linear layers
        # in the model, we make it a dynamically computed function. During training, this
        # helps stabilize the model. However, for downstream use cases, it shouldn't be necessary.
        # Disabling it in this context means that instead of having `w' = f(w)`, we just compute `w' = f(w)`
        # once, during this function call, and replace the parametrization with the realized weights.
        # This makes the model run faster, and also use less memory.
        disable_spectral_reparam(mod)
        chk['args'].spectral_reparam = False

    conditioner = get_default_conditioner()
    conditioner.load_state_dict(get_prefix_state_dict(state_dict, "input_conditioner."))

    dtype = getattr(chk['args'], 'dtype', torch.float32)
    mod.to(dtype=dtype)
    conditioner.dtype = dtype

    cls_token_per_teacher = has_cls_token_per_teacher(chk['args'])
    summary_idxs = summary_idxs_from_args(chk['args'])

    if adaptor_names is None:
        adaptor_names = []
    elif isinstance(adaptor_names, str):
        adaptor_names = [adaptor_names]

    adaptors = dict()
    for adaptor_name in adaptor_names:
        adaptors[adaptor_name] = _create_adaptor(chk["args"], state_dict, adaptor_name, cls_token_per_teacher)

    feat_norm_sd = get_prefix_state_dict(state_dict, '_feature_normalizer.')
    feature_normalizer = None
    if feat_norm_sd:
        feature_normalizer = FeatureNormalizer(feat_norm_sd['mean'].shape[0], dtype=dtype)
        feature_normalizer.load_state_dict(feat_norm_sd)

    inter_feat_norm_sd = get_prefix_state_dict(state_dict, '_intermediate_feature_normalizer.')
    inter_feature_normalizer = None
    if inter_feat_norm_sd:
        inter_feature_normalizer = IntermediateFeatureNormalizer(
            *inter_feat_norm_sd['means'].shape[:2],
            rot_per_layer=inter_feat_norm_sd['rotation'].ndim == 3,
            dtype=dtype
        )
        inter_feature_normalizer.load_state_dict(inter_feat_norm_sd)

    radio = RADIOModel(
        mod,
        conditioner,
        summary_idxs=summary_idxs,
        patch_size=resource.patch_size,
        max_resolution=resource.max_resolution,
        window_size=vitdet_window_size,
        preferred_resolution=resource.preferred_resolution,
        adaptors=adaptors,
        neck_name=neck_name,
        feature_normalizer=feature_normalizer,
        inter_feature_normalizer=inter_feature_normalizer,
    )

    if vitdet_window_size is not None:
        apply_vitdet_arch(
            mod,
            VitDetArgs(
                vitdet_window_size,
                radio.num_summary_tokens,
                num_windowed=resource.vitdet_num_windowed,
                num_global=resource.vitdet_num_global,
            ),
        )

    if return_checkpoint:
        return radio, chk
    return radio


def _load_checkpoint(path: str) -> Dict[str, Any]:
    """The checkpoint at `path`: a safetensors file (by its `.safetensors` extension, which needs the `safetensors`
    package), else a pickled torch checkpoint."""
    if path.endswith('.safetensors'):
        from radio.safetensors_checkpoint import load_checkpoint
        return load_checkpoint(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def _fetch_checkpoint(url: str, progress: bool) -> Dict[str, Any]:
    """The checkpoint at a `RESOURCE_MAP` URL. A safetensors file goes where `load_state_dict_from_url` keeps its
    downloads, `<torch.hub.get_dir()>/checkpoints/<file name>`, and is downloaded only when it is not there yet."""
    filename = os.path.basename(urlparse(url).path)
    if not filename.endswith('.safetensors'):
        return load_state_dict_from_url(url, progress=progress, map_location="cpu", weights_only=False)
    cached = os.path.join(get_dir(), 'checkpoints', filename)
    if not os.path.exists(cached):
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        download_url_to_file(url, cached, progress=progress)
    return _load_checkpoint(cached)


def _create_adaptor(args, state_dict: Dict[str, Any], adaptor_name: str, cls_token_per_teacher: bool):
    """Build the adaptor of teacher `adaptor_name` from a cleaned checkpoint state dict."""
    teachers = args.teachers
    for tidx, tconf in enumerate(teachers):
        if tconf["name"] == adaptor_name:
            break
    else:
        raise ValueError(f'Unable to find the specified adaptor name. Known names: {list(t["name"] for t in teachers)}')

    ttype = tconf["type"]

    pf_idx_head = f'_heads.{tidx}'
    pf_name_head = f'_heads.{adaptor_name}'
    pf_idx_feat = f'_feature_projections.{tidx}'
    pf_name_feat = f'_feature_projections.{adaptor_name}'

    adaptor_state = dict()
    for k, v in state_dict.items():
        if k.startswith(pf_idx_head):
            adaptor_state['summary' + k[len(pf_idx_head):]] = v
        elif k.startswith(pf_name_head):
            adaptor_state['summary' + k[len(pf_name_head):]] = v
        elif k.startswith(pf_idx_feat):
            adaptor_state['feature' + k[len(pf_idx_feat):]] = v
        elif k.startswith(pf_name_feat):
            adaptor_state['feature' + k[len(pf_name_feat):]] = v

    adaptor = adaptor_registry.create_adaptor(ttype, args, tconf, adaptor_state)

    if cls_token_per_teacher:
        token_slot = tconf.get('token_slot', tidx)
    else:
        token_slot = 0

    adaptor.head_idx = token_slot
    return adaptor


_RADSEG_SETTINGS = ('prompt_denoising_thresh', 'ignore_thresh', 'templates')
_RADSEG_FORBIDDEN_RADIO_KWARGS = ('adaptor_names', 'neck_name', 'vitdet_window_size', 'return_checkpoint')


def _model_preset_settings(version: str, preset: str, given: Dict[str, Any]) -> Dict[str, Any]:
    """The caller's preset settings (`given`), plus the `RadioResource.radseg_presets[preset]` settings of `version`
    (a `RESOURCE_MAP` name; the default version when empty) for each component, the modifier or the aggregator, that
    `given` does not set (neither the component nor its `*_kwargs`). A checkpoint path has no resource entry."""
    name = version or DEFAULT_VERSION
    resource = None if os.path.isfile(name) else RESOURCE_MAP.get(name)
    model = ((resource.radseg_presets or {}).get(preset) or {}) if resource is not None else {}
    settings = dict(given)
    for comp in ('modifier', 'aggregator'):
        keys = (comp, f'{comp}_kwargs')
        if not any(k in given for k in keys):
            settings.update({k: copy.deepcopy(model[k]) for k in keys if k in model})
    applied = {k: v for k, v in settings.items() if k not in given}
    if applied:
        print(f'RADSeg: preset {preset!r} with the settings of {name}: '
              + ', '.join(f'{k}={v!r}' for k, v in applied.items()))
    return settings


def radseg_model(version: str = "", preset: str = "2d", adaptor_name: Optional[str] = None, **overrides) -> RADSeg:
    """Build RADSeg (open-vocabulary semantic segmentation) on a RADIO model.

    preset: '2d' (SCRA-c + SCGA), '3d' (SCRA-p) or 'naradio' (NACLIP-style key-key attention with a
        Gaussian spatial prior), or any preset registered with `radio.radseg.register_preset`. SCRA-c (`scra_c`) is
        Self-Correlating Recursive Attention as RADSeg's released code implements it, SCRA-p (`scra_p`) as the RADSeg
        paper's equations give it; their old names `scra_v1` and `scra_v2` still work. A `RESOURCE_MAP`
        entry can replace a preset's settings for its model (`RadioResource.radseg_presets`): C-RADIOv5-B runs '2d'
        and '3d' on its raw last-block features, without SCRA or SCGA. A component whose setting or
        `*_kwargs` the caller passes keeps the shared preset's settings with the caller's applied, as below; a
        checkpoint path gets the shared presets.
    adaptor_name: the language adaptor (a teacher name). Default: the first `siglip2` teacher, else the first
        `open_clip` SigLIP teacher, else the first other `open_clip` teacher; teachers with `use_summary: False`
        are skipped.
    overrides:
        - `modifier`, `modifier_kwargs`, `aggregator`, `aggregator_kwargs` replace the preset's settings. The
          `*_kwargs` merge into the preset's only when the component is unchanged; naming a different modifier
          or aggregator starts its kwargs from empty (e.g. preset '2d' with `modifier='scra_p'` drops tau=10);
        - `prompt_denoising_thresh`, `ignore_thresh`, `templates` go to `RADSeg`;
        - every other keyword goes to `radio_model` (e.g. `pos_embed_mode`, `use_ema`, `progress`).
    The returned model is in eval mode.
    """
    preset_kwargs = {k: overrides.pop(k) for k in list(overrides) if k in PRESET_SETTINGS}
    radseg_kwargs = {k: overrides.pop(k) for k in list(overrides) if k in _RADSEG_SETTINGS}
    forbidden = sorted(set(overrides) & set(_RADSEG_FORBIDDEN_RADIO_KWARGS))
    if forbidden:
        raise ValueError(f'radseg_model does not accept {forbidden}.')
    unknown = sorted(set(overrides) - set(inspect.signature(radio_model).parameters))
    if unknown:
        raise ValueError(f'Unknown keyword arguments {unknown}. RADSeg settings: '
                         f'{list(PRESET_SETTINGS) + list(_RADSEG_SETTINGS)}; other keywords go to radio_model.')
    config = resolve_preset(preset, **_model_preset_settings(version, preset, preset_kwargs))

    radio, chk = radio_model(version, return_checkpoint=True, **overrides)
    # The backbone check runs here, before `_create_adaptor` builds the text tower.
    radseg_backbone(radio)
    args = chk['args']
    name = adaptor_name or default_text_adaptor(args.teachers)
    tconf = next((t for t in args.teachers if t['name'] == name), None)
    if tconf is not None and not tconf.get('use_summary', True):
        raise ValueError(f'Teacher {name!r} has no trained summary head (use_summary: False), so it cannot align '
                         'features with text.')
    use_ema = overrides.get('use_ema', True)
    state_dict = clean_state_dict(chk['state_dict_ema'] if use_ema and 'state_dict_ema' in chk else chk['state_dict'])
    lang = _create_adaptor(args, state_dict, name, has_cls_token_per_teacher(args))
    return RADSeg(radio, lang, **config, **radseg_kwargs).eval()


_CAPTIONER_FORBIDDEN_RADIO_KWARGS = ('adaptor_names', 'neck_name', 'vitdet_window_size', 'return_checkpoint')


def radio_captioner(version: str = "", segmentation: bool = False, use_cuda_graph: bool = True,
                    **radio_kwargs) -> RADIOCaptioner:
    """Build `RADIOCaptioner`: captioning, grounding, detection and keypoints with a checkpoint's caption decoder.

    version: a `RESOURCE_MAP` name or a checkpoint path. The checkpoint needs the caption decoder:
        `caption_decoder.*` weights and `args.caption_decoder`.
    segmentation: also load the `sam` adaptor and the SAM decoder (`sam_decoder.*`), for `segment=True`.
    use_cuda_graph: replay the single-token decoding step as a CUDA graph on CUDA.
    radio_kwargs: go to `radio_model` (e.g. `pos_embed_mode`, `use_ema`, `progress`); `adaptor_names`, `neck_name`,
        `vitdet_window_size` and `return_checkpoint` are not accepted. A `pos_embed_mode` that is given (not None)
        goes to `radio_model` as given. Otherwise the backbone's position-embedding tables are set to 'crop', the mode
        the caption decoder was trained and evaluated with, after the build; a backbone without one (NaViT, as in
        C-RADIOv5-B) is left as built.

    The tokenizer that `args.caption_decoder` names is loaded with `transformers` (from the Hugging Face hub), and
    its ids are checked against the ids stored with the decoder; for a checkpoint that stores none, against the
    Mistral-7B ids. The returned captioner is in eval mode.
    """
    forbidden = sorted(set(radio_kwargs) & set(_CAPTIONER_FORBIDDEN_RADIO_KWARGS))
    if forbidden:
        raise ValueError(f'radio_captioner does not accept {forbidden}.')
    passed_on = [name for name, p in inspect.signature(radio_model).parameters.items()
                 if p.kind is not inspect.Parameter.VAR_KEYWORD and name != 'version'
                 and name not in _CAPTIONER_FORBIDDEN_RADIO_KWARGS]
    unknown = sorted(set(radio_kwargs) - set(passed_on))
    if unknown:
        raise ValueError(f'Unknown keyword arguments {unknown}. The keywords radio_captioner passes on to '
                         f'radio_model are {passed_on}.')
    if importlib.util.find_spec('transformers') is None:
        raise ImportError('radio_captioner needs the `transformers` package for the caption tokenizer.')

    crop_by_default = radio_kwargs.get('pos_embed_mode') is None  # not given, or None
    radio, chk = radio_model(version, adaptor_names=['sam'] if segmentation else None, return_checkpoint=True,
                             **radio_kwargs)
    if crop_by_default:
        # 'crop' is the mode the caption decoder was trained and evaluated with. It is set here, on the tables the
        # backbone has, so that a backbone without one gets no warning about a mode nobody passed.
        modes = {m.pos_embed_mode for m in radio.modules() if isinstance(m, ViTPatchGenerator)}
        if modes - {'crop'}:
            set_pos_embed_mode(radio, 'crop')
            print("RADIO: pos_embed_mode='crop' (radio_captioner's default, the caption decoder's mode)")
    # Checks that need the checkpoint run here, before the tokenizer is loaded.
    use_ema = radio_kwargs.get('use_ema', True)
    state_dict = clean_state_dict(chk['state_dict_ema'] if use_ema and 'state_dict_ema' in chk else chk['state_dict'])
    decoder_cfg = getattr(chk['args'], 'caption_decoder', None)
    if not decoder_cfg or not any(k.startswith('caption_decoder.') for k in state_dict):
        raise ValueError('This checkpoint has no caption decoder: it needs `caption_decoder.*` weights and '
                         '`args.caption_decoder`.')
    if segmentation and not any(k.startswith('sam_decoder.') for k in state_dict):
        raise ValueError('segmentation=True needs the SAM decoder weights (`sam_decoder.*`), which this checkpoint '
                         'does not have.')
    check_backbone_tokens(radio)
    config = CaptionDecoderConfig.from_checkpoint_config(decoder_cfg, memory_dim=radio.embed_dim)
    if config.coord_bins != COORD_BINS:
        raise ValueError(f'The decoder uses {config.coord_bins} coordinate bins; the task formats have {COORD_BINS}.')
    token_ids = config.token_ids
    if token_ids is None:
        if config.tokenizer != TOKENIZER_NAME:
            raise ValueError(f'The checkpoint stores no token ids for its tokenizer {config.tokenizer!r}; only those '
                             f'of {TOKENIZER_NAME} are known.')
        token_ids = MISTRAL_7B_TOKEN_IDS
    decoder = CaptionDecoder.from_state_dict(state_dict, config)
    sam_decoder = RADIOSamDecoder.from_state_dict(state_dict) if segmentation else None

    tokenizer = CaptionTokenizer.from_pretrained(config.tokenizer)
    tokenizer.check_token_ids(token_ids)
    return RADIOCaptioner(radio, decoder, tokenizer, sam_adaptor=radio.adaptors['sam'] if segmentation else None,
                          sam_decoder=sam_decoder, use_cuda_graph=use_cuda_graph).eval()


def get_prefix_state_dict(state_dict: Dict[str, Any], prefix: str):
    mod_state_dict = {
        k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)
    }
    return mod_state_dict
