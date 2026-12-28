# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""SAM ViT-H box-to-mask decoding on RADIO's `sam` adaptor features.

`common.py`, `prompt_encoder.py`, `mask_decoder.py` and `transformer.py` are Meta's segment-anything modules,
unmodified, with Meta's header. `neck.py` and parts of `radio_sam.py` are derived from segment-anything; they carry
NVIDIA's header, Meta's copyright notice and a statement of what NVIDIA changed. segment-anything is licensed under
the Apache License 2.0 (`LICENSE` in this directory).
"""
from .radio_sam import SAM_VIT_H, RADIOSamDecoder, sam_decoder_state_from_meta
