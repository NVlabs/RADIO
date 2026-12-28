# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# The radseg package implements RADSeg (https://github.com/RADSeg-OVSS/RADSeg) for RADIO, and portions of it
# are derived from RADSeg's code (MIT License). Each file derived from RADSeg or RayFronts carries its notice.
#
# Copyright 2025 Carnegie Mellon University (Omar Alama, Darshil Jariwala, Avigyan Bhattacharya, Seungchan Kim,
# Wenshan Wang, Sebastian Scherer)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without
# limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so, subject to the following
# conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions
# of the Software.
#
# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
# TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
# CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""RADSeg: open-vocabulary semantic segmentation on RADIO (SCRA, SCGA, NARADIO)."""
from .registry import (register_last_block_modifier, register_feature_aggregator, register_preset,
                       get_last_block_modifier, get_feature_aggregator, resolve_preset, current_modifier_name,
                       OLD_MODIFIER_NAMES, PRESET_SETTINGS)
from .backbone import (AttentionReplacement, LastBlockHead, NaViTAttentionReplacement, ReplacedAttentionBlock,
                       ReplacedAttentionNaViTBlock, radseg_backbone, timm_vit_backbone, unmodified_last_block)
from .scra import (SCRAAttention, SCRANaViTAttention, SCRAPaperBlock, SCRAPaperNaViTBlock, build_scra, build_scra_c,
                   build_scra_p)
from .scra import SCRAv2Block, SCRAv2NaViTBlock  # the names before 2026-11-18 (SCRA v2 is SCRA-p)
from .scga import scga
from .naradio import NARadioAttention, build_naradio, spatial_prior
from .text import OPENAI_IMAGENET_TEMPLATES, TEXT_ADAPTOR_TYPES, default_text_adaptor, encode_labels, encode_prompts
from .model import RADSeg, SegmentationOutput, check_language_adaptor, check_sliding_window, sliding_window
