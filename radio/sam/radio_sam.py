# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# Portions of this file are derived from segment-anything (Apache License 2.0; see LICENSE in this directory):
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modified by NVIDIA: the box-prompt embedding of `PromptEncoder._embed_boxes` (segment_anything/modeling/
# prompt_encoder.py) is evaluated at the image's own size instead of the 1024 x 1024 canvas, and masks are
# thresholded at `Sam.mask_threshold` (segment_anything/modeling/sam.py).

"""Box-prompted masks from RADIO's `sam` adaptor features, through SAM ViT-H's neck, prompt encoder and mask decoder.

The `sam` adaptor outputs SAM ViT-H's image-encoder trunk features, so they go straight into SAM's neck. Nothing is
resized to SAM's 1024 x 1024 canvas:
- the neck runs on the image's own (H/16, W/16) patch grid;
- box corners are normalized by the image size (x by W, y by H), and the dense positional encoding is evaluated on
  the same grid;
- of the three multimask outputs, the mask with the best predicted IoU is upsampled to (H, W) and thresholded at 0.
"""
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .mask_decoder import MaskDecoder
from .neck import build_neck
from .prompt_encoder import PromptEncoder
from .transformer import TwoWayTransformer

# SAM ViT-H's decoder-side dimensions (segment_anything/build_sam.py, `_build_sam` with `build_sam_vit_h`).
SAM_VIT_H = dict(in_chans=1280, embed_dim=256, mlp_dim=2048, num_heads=8, depth=2, mask_in_chans=16,
                 iou_head_depth=3, iou_head_hidden_dim=256)

# Prefixes of Meta's SAM state dict -> `RADIOSamDecoder` prefixes.
_META_PREFIXES = (('image_encoder.neck.', 'neck.'), ('prompt_encoder.', 'prompt_encoder.'),
                  ('mask_decoder.', 'mask_decoder.'))


def sam_decoder_state_from_meta(meta_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Selects the decoder-side tensors of a SAM state dict, under `RADIOSamDecoder` names.

    `image_encoder.neck.*` becomes `neck.*`. `prompt_encoder.*` (with the buffer
    `pe_layer.positional_encoding_gaussian_matrix`) and `mask_decoder.*` keep their names. The image-encoder trunk
    and every other key are dropped.
    """
    out = {}
    for key, value in meta_state.items():
        for src, dst in _META_PREFIXES:
            if key.startswith(src):
                out[dst + key[len(src):]] = value
                break
    return out


def _dims_from_state(state: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """The constructor sizes that an unprefixed `RADIOSamDecoder` state dict determines: all but `num_heads`."""
    def count(name):  # the number of `{name}.{i}.*` blocks
        return len({k[len(name) + 1:].split('.', 1)[0] for k in state if k.startswith(name + '.')})

    embed_dim, in_chans = state['neck.0.weight'].shape[:2]  # Conv2d(in_chans, embed_dim, 1)
    return dict(
        in_chans=in_chans,
        embed_dim=embed_dim,
        mlp_dim=state['mask_decoder.transformer.layers.0.mlp.lin1.weight'].shape[0],  # Linear(embed_dim, mlp_dim)
        depth=count('mask_decoder.transformer.layers'),
        # mask_downscaling: Conv(1, c/4), LayerNorm2d, GELU, Conv(c/4, c) at index 3, LayerNorm2d, GELU, Conv(c, embed)
        mask_in_chans=state['prompt_encoder.mask_downscaling.3.weight'].shape[0],
        iou_head_depth=count('mask_decoder.iou_prediction_head.layers'),
        iou_head_hidden_dim=state['mask_decoder.iou_prediction_head.layers.0.weight'].shape[0],
    )


class RADIOSamDecoder(nn.Module):
    """SAM's neck, prompt encoder and mask decoder, prompted with boxes on an image's own patch grid.

    `embed` turns `sam` adaptor features into the image embedding, and `predict` decodes one mask per box. Both run
    with autocast disabled, in the parameters' dtype: fp32, unless the decoder was cast (e.g. `.to(torch.bfloat16)`).
    Each casts its inputs to that dtype; the positional encodings are computed in fp32. Dimensions default to SAM
    ViT-H (`SAM_VIT_H`).
    """
    mask_threshold = 0.0
    patch_size = 16

    def __init__(self, in_chans: int = 1280, embed_dim: int = 256, mlp_dim: int = 2048, num_heads: int = 8,
                 depth: int = 2, mask_in_chans: int = 16, iou_head_depth: int = 3, iou_head_hidden_dim: int = 256):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.neck = build_neck(in_chans, embed_dim)
        # SAM's canvas sizes; `predict` passes the image's own sizes explicitly and never reads these attributes.
        self.prompt_encoder = PromptEncoder(embed_dim=embed_dim, image_embedding_size=(64, 64),
                                            input_image_size=(1024, 1024), mask_in_chans=mask_in_chans)
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=depth, embedding_dim=embed_dim, mlp_dim=mlp_dim, num_heads=num_heads),
            transformer_dim=embed_dim,
            iou_head_depth=iou_head_depth,
            iou_head_hidden_dim=iou_head_hidden_dim,
        )

    def _apply(self, fn, *args, **kwargs):
        # The prompt encoder's random frequencies: its positional encodings are sin / cos of fp32 coordinates times
        # them. A module cast such as `.half()` or `.to(torch.bfloat16)` would round them and mix dtypes in that
        # product, so they stay float32 and only follow the device, as RoPE1D's frequencies do. `predict` casts the
        # encodings to the mask decoder's dtype.
        pe_layer = self.prompt_encoder.pe_layer
        table = pe_layer.positional_encoding_gaussian_matrix
        super()._apply(fn, *args, **kwargs)
        if pe_layer.positional_encoding_gaussian_matrix.dtype != torch.float32:
            pe_layer.positional_encoding_gaussian_matrix = table.to(
                device=pe_layer.positional_encoding_gaussian_matrix.device, dtype=torch.float32)
        return self

    @classmethod
    def from_state_dict(cls, state: Dict[str, torch.Tensor], prefix: str = 'sam_decoder.',
                        **dims) -> 'RADIOSamDecoder':
        """Builds a decoder for the `prefix` keys of `state` and loads them strictly; other keys are ignored.

        The sizes are read from the weights, except `num_heads`, which no weight shape determines: it stays a keyword
        argument with the constructor default, 8 (SAM ViT-H's). A keyword argument overrides the size read from the
        weights, and one that does not match them fails the strict load.
        """
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        model = cls(**{**_dims_from_state(state), **dims})
        model.load_state_dict(state, strict=True)
        return model

    def embed(self, features: torch.Tensor) -> torch.Tensor:
        """`sam` adaptor features (1, in_chans, h, w), NCHW on the image's patch grid -> (1, embed_dim, h, w), in the
        neck's parameter dtype (fp32 unless the decoder was cast)."""
        if features.ndim != 4 or features.shape[1] != self.in_chans:
            raise ValueError(f'Expected NCHW features with {self.in_chans} channels, got shape {tuple(features.shape)}')
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.neck(features.to(self.neck[0].weight.dtype))

    def predict(self, embedding: torch.Tensor, boxes_px: torch.Tensor,
                image_hw: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """One mask per box on one image.

        Args:
            embedding: (1, embed_dim, H/16, W/16), from `embed`.
            boxes_px: (K, 4) xyxy boxes in pixels of the (H, W) image. They are not clamped to the image.
            image_hw: (H, W), multiples of 16.
        Returns:
            masks (K, H, W) bool and scores (K,) fp32 (each mask's predicted IoU), on the embedding's device.
        """
        H, W = (int(v) for v in image_hw)
        if H <= 0 or W <= 0 or H % self.patch_size or W % self.patch_size:
            raise ValueError(f'image_hw must be positive multiples of {self.patch_size}, got {(H, W)}')
        h, w = H // self.patch_size, W // self.patch_size
        if tuple(embedding.shape) != (1, self.embed_dim, h, w):
            raise ValueError(f'Expected an embedding of shape {(1, self.embed_dim, h, w)} for a {H}x{W} image, '
                             f'got {tuple(embedding.shape)}')
        boxes = torch.as_tensor(boxes_px, dtype=torch.float32, device=embedding.device)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f'Expected (K, 4) boxes, got shape {tuple(boxes.shape)}')

        pe = self.prompt_encoder
        dtype = self.mask_decoder.iou_token.weight.dtype  # the mask decoder's inputs are cast to its parameters' dtype
        masks = torch.zeros((boxes.shape[0], H, W), dtype=torch.bool, device=embedding.device)
        scores = torch.zeros((boxes.shape[0],), dtype=torch.float32, device=embedding.device)
        with torch.autocast(device_type=embedding.device.type, enabled=False):
            embedding = embedding.to(dtype)
            # The positional encodings are computed in fp32 (their frequencies stay fp32, `_apply`), then cast.
            image_pe = pe.pe_layer((h, w)).unsqueeze(0).to(dtype)
            dense = pe.no_mask_embed.weight.to(dtype).reshape(1, -1, 1, 1).expand(1, -1, h, w)
            # One box per decoder call: results do not depend on K, and memory does not grow with it.
            for i in range(boxes.shape[0]):
                corners = pe.pe_layer.forward_with_coords(boxes[i:i + 1].reshape(-1, 2, 2) + 0.5, (H, W))
                corners[:, 0, :] += pe.point_embeddings[2].weight
                corners[:, 1, :] += pe.point_embeddings[3].weight
                low_res, iou = self.mask_decoder(image_embeddings=embedding, image_pe=image_pe,
                                                 sparse_prompt_embeddings=corners.to(dtype),
                                                 dense_prompt_embeddings=dense, multimask_output=True)
                best = int(iou[0].argmax())
                logits = F.interpolate(low_res[:, best:best + 1], (H, W), mode='bilinear', align_corners=False)
                masks[i] = logits[0, 0] > self.mask_threshold
                scores[i] = iou[0, best]
        return masks, scores
