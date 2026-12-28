# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .radio_model import Resolution


@dataclass
class RadioResource:
    url: str
    patch_size: int
    max_resolution: int
    preferred_resolution: Resolution
    supports_vitdet: bool = True
    vitdet_num_windowed: Optional[int] = None
    vitdet_num_global: Optional[int] = None
    pos_embed_mode: Optional[str] = None
    # This model's RADSeg settings, per preset name: `modifier`, `modifier_kwargs`, `aggregator`, `aggregator_kwargs`
    # (`radio.radseg.PRESET_SETTINGS`) that replace the shared preset's. `hubconf.radseg_model` applies a component's
    # settings (the modifier, or the aggregator) unless its caller sets that component.
    radseg_presets: Optional[Dict[str, Dict[str, Any]]] = None


def resolve_pos_embed_mode(explicit: Optional[str], resource: Optional[RadioResource], args) -> Tuple[str, str]:
    """Pick the ViTPatchGenerator position-embedding mode; returns (mode, source).

    Order: explicit argument, resource entry, the checkpoint's `args.pos_embed_mode`, then 'crop' for a checkpoint
    trained with a `navit` config (its training read the table as exact top-left cell windows), otherwise 'resize'.
    """
    if explicit is not None:
        return explicit, 'argument'
    if resource is not None and resource.pos_embed_mode is not None:
        return resource.pos_embed_mode, 'resource'
    mode = getattr(args, 'pos_embed_mode', None)
    if mode is not None:
        return mode, 'checkpoint args'
    if getattr(args, 'navit', None):
        return 'crop', 'checkpoint navit'
    return 'resize', 'default'


RESOURCE_MAP = {
    # RADIOv2.5
    "radio_v2.5-b": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio-v2.5-b_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=(768, 768),
        vitdet_num_global=4,
    ),
    "radio_v2.5-l": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio-v2.5-l_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=(768, 768),
        vitdet_num_global=4,
    ),
    "radio_v2.5-h": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio_v2.5-h.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=(768, 768),
        vitdet_num_global=4,
    ),
    "radio_v2.5-h-norm": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio_v2.5-h-norm.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=(768, 768),
        vitdet_num_global=4,
    ),
    "radio_v2.5-g": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio_v2.5-g.pth.tar?download=true",
        patch_size=14,
        max_resolution=1792,
        preferred_resolution=(896, 896),
        vitdet_num_global=8,
    ),
    # RADIO
    "radio_v2.1": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio_v2.1_bf16.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(432, 432),
        vitdet_num_windowed=5,
    ),
    "radio_v2": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio_v2.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(432, 432),
        vitdet_num_windowed=5,
    ),
    "radio_v1": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/radio_v1.pth.tar?download=true",
        patch_size=14,
        max_resolution=1050,
        preferred_resolution=Resolution(378, 378),
    ),
    # E-RADIO
    "e-radio_v2": RadioResource(
        "https://huggingface.co/nvidia/RADIO/resolve/main/eradio_v2.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
    ),
    # C-RADIO
    "c-radio_v2-g": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv2-g for more information.
        "https://huggingface.co/nvidia/C-RADIOv2-g/resolve/main/c-radio_v2-g_half.pth.tar",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=(768, 768),
        vitdet_num_global=8,
    ),
    "c-radio_v2-vlm-h": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv2-VLM-H for more information.
        "https://huggingface.co/nvidia/C-RADIOv2-VLM-H/resolve/main/c-radio_v2-vlm-h.pth.tar",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=(768, 768),
        vitdet_num_global=8,
    ),
    "c-radio_v3-b": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv3-B for more information.
        "https://huggingface.co/nvidia/C-RADIOv3-B/resolve/main/c-radio_v3-b_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
        supports_vitdet=False,
    ),
    "c-radio_v3-l": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv3-L for more information.
        "https://huggingface.co/nvidia/C-RADIOv3-L/resolve/main/c-radio-v3_l_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
        supports_vitdet=False,
    ),
    "c-radio_v3-h": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv3-H for more information.
        "https://huggingface.co/nvidia/C-RADIOv3-H/resolve/main/c-radio_v3-h_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
        supports_vitdet=False,
    ),
    "c-radio_v3-g": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv3-g for more information.
        "https://huggingface.co/nvidia/C-RADIOv3-g/resolve/main/c-radio_v3-g_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
        supports_vitdet=False,
    ),
    "c-radio_v4-so400m": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv4-SO400M for more information.
        "https://huggingface.co/nvidia/C-RADIOv4-SO400M/resolve/main/c-radio_v4-so400m_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
        supports_vitdet=True,
    ),
    "c-radio_v4-h": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv4-H for more information.
        "https://huggingface.co/nvidia/C-RADIOv4-H/resolve/main/c-radio_v4-h_half.pth.tar?download=true",
        patch_size=16,
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
        supports_vitdet=True,
    ),
    # C-RADIOv5
    "c-radio_v5-h": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv5-H for more information.
        "https://huggingface.co/nvidia/C-RADIOv5-H/resolve/main/c-radio_v5-h_half.safetensors?download=true",
        patch_size=16,
        max_resolution=2192,
        preferred_resolution=Resolution(512, 512),
        supports_vitdet=False,
        # Its training read the position table as exact top-left cell windows (a `navit` config).
        pos_embed_mode='crop',
    ),
    "c-radio_v5-b": RadioResource(
        # NOTE: C-RADIO models are bound by different license terms than that present in the LICENSE file.
        # Please refer to the readme, or to https://huggingface.co/nvidia/C-RADIOv5-B for more information.
        "https://huggingface.co/nvidia/C-RADIOv5-B/resolve/main/c-radio_v5-b_half.safetensors?download=true",
        patch_size=16,
        # Its last training stage took up to 16,384 tokens per image: 2048 px on a square image's side.
        max_resolution=2048,
        preferred_resolution=Resolution(512, 512),
        # A NaViT with RoPE-2D: no ViTDet windows and no position table (so no pos_embed_mode).
        supports_vitdet=False,
        # RADSeg works best on its raw last-block features: no SCRA and no SCGA, in 2D and 3D (raw is the best of the
        # eight settings on the six-dataset 2D mean).
        radseg_presets={'2d': dict(modifier=None, aggregator=None), '3d': dict(modifier=None)},
    ),
}

DEFAULT_VERSION = "c-radio_v5-h"
