# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""RADIO caption decoder: prompts, decoding, parsing and the captioner API."""
from .tokenizer import DET_NOISE, DET_SEP, KPT_ABSENT, MISTRAL_7B_TOKEN_IDS, TOKENIZER_NAME, CaptionTokenizer
from .tasks import (
    COORD_BINS, DEDUP_OKS, KEYPOINT_NAMES, KEYPOINT_SIGMAS, KINDS, MAX_NEW_TOKENS, TASK_MAX_LEN_KEY, TASKS, TaskRow,
    bin_coord, caption_prompt, caption_row, check_kind, detect_keypoints_prompt, detect_keypoints_row,
    detect_phrase_prompt, detect_phrase_row, detect_prompt, detect_row, format_box, format_points, ground_prompt,
    ground_row, keypoint_oks, keypoints_prompt, keypoints_row, region_caption_prompt, region_caption_row,
    scrub_detection_query, scrub_keypoint_query, shift_for_training, to_pixels, to_unit,
)
from .parsers import (parse_box, parse_boxes, parse_detections, parse_points, parse_region_caption, parse_text,
                      split_items)
from .decoder import (DEFAULT_MAX_LEN, CaptionDecoder, CaptionDecoderConfig, CrossAttention, DecoderBlock, RoPE1D,
                      SelfAttention, apply_rope)
from .generation import KVCache, greedy_decode
from .losses import IGNORE_INDEX, caption_loss, coordinate_loss, coordinate_soft_targets, token_cross_entropy
from .captioner import (Box, Detection, ImageContext, Person, RADIOCaptioner, RegionCaption,
                        check_backbone_tokens, dedup_persons)
