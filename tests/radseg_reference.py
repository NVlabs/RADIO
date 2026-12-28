# Portions of this file are copied from RADSeg (MIT License):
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

# Portions of this file are copied from RayFronts (MIT License):
#
# Copyright 2025 Carnegie Mellon University (Omar Alama, Avigyan Bhattacharya, Haoyang He, Seungchan Kim, Yuheng
# Qiu, Wenshan Wang, Cherie Ho, Nikhil Keetha, Sebastian Scherer)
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

# Portions of this file are copied from CLIP (MIT License): the 80 ImageNet prompt templates
# (`openai_imagenet_template`), from its
# `notebooks/Prompt_Engineering_for_ImageNet.ipynb`, by way of RADSeg.
#
# Copyright (c) 2021 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Reference implementations that `radio.radseg` is tested against.

Copied from the RADSeg repository (`radseg/radseg.py`, `radseg/prompt_templates.py`) and from RayFronts
(`rayfronts/image_encoders/naradio.py`), keeping only the code paths RADIO ports. Changes from the
originals: RayFronts' environment switches (`NARADIO_KEEP_QK`, `NARADIO_FIX_GAUSS`,
`NARADIO_NO_GAUSS_ADD`) are constructor arguments, and RADSeg's encoder methods are free functions.

Other edits, none of which changes an output on the code paths kept here:
- Unused constructor parameters are dropped: `device` in `SelfCorrelatingRecursiveAttn` and `chosen_cls_id` in
  `GaussKernelAttn`, which moves its `dim` one positional slot earlier than in RayFronts. The unused
  `fused_attn` attribute of both attention classes is dropped too. None of these is ever read.
- The input checks in `ReferenceSCRAPaperBlock.__init__` and `compute_cos_sim` and the crop-alignment asserts of the
  sliding window are dropped. They only reject invalid inputs.
- `sliding_inference` takes `patch_size` where RADSeg hard-codes 16. It defaults to 16.
- A few statements are reordered, deduplicated or simplified.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class SelfCorrelatingRecursiveAttn(nn.Module):
    """RADSeg's SCRA, `corr_source="sliced"` (the shipped "official" variant), without the Gaussian prior."""

    def __init__(self, orig_attn, dim: int, qk_norm: bool = False, scra_scaling: int = 10) -> None:
        super().__init__()
        num_heads = orig_attn.num_heads
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = orig_attn.qkv
        self.q_norm = orig_attn.q_norm if qk_norm else nn.Identity()
        self.k_norm = orig_attn.k_norm if qk_norm else nn.Identity()
        self.attn_drop = orig_attn.attn_drop
        self.proj = orig_attn.proj
        self.proj_drop = orig_attn.proj_drop
        self.scra_scaling = scra_scaling

    def _route(self, sim_matrix: torch.Tensor) -> torch.Tensor:
        sim_matrix[sim_matrix < 0] = -torch.inf
        return F.softmax(sim_matrix, dim=-1)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        B, N, C = x.shape
        x_out = self.custom_attn(x.permute(1, 0, 2))
        x_out = x_out.permute(1, 0, 2)
        return x_out

    def custom_attn(self, x):
        num_heads = self.num_heads
        num_tokens, bsz, embed_dim = x.size()
        head_dim = embed_dim // num_heads
        scale = head_dim ** -0.5
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)

        attn_weights = torch.bmm(q, k.transpose(1, 2)) * scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.bmm(attn_weights, v)

        proj_out = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
        proj_out = self.proj_drop(self.proj(proj_out))
        sim_tokens = proj_out.view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        sim_tokens = F.normalize(sim_tokens, dim=-1)
        sim_matrix = torch.bmm(sim_tokens, sim_tokens.transpose(1, 2)) * self.scra_scaling
        sim_matrix = self._route(sim_matrix)
        attn_output = torch.bmm(sim_matrix, v)

        attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
        attn_output = self.proj(attn_output)
        attn_output = self.proj_drop(attn_output)
        return attn_output


class ReferenceSCRAPaperBlock(nn.Module):
    """SCRA-p as the RADSeg paper's equations give it (the reference for `radio.radseg.SCRAPaperBlock`), which replaces
    the whole last block."""

    def __init__(self, orig_block, tau: float = 10.0, num_iters: int = 1) -> None:
        super().__init__()
        self.block = orig_block
        self.tau = float(tau)
        self.num_iters = int(num_iters)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        T = self.block(x, *args, **kwargs)
        for _ in range(self.num_iters):
            T = self._scra_step(x, T)
        return T

    def _scra_step(self, x: torch.Tensor, T_l: torch.Tensor) -> torch.Tensor:
        block = self.block
        attn = block.attn

        Tn = F.normalize(T_l, dim=-1)
        C = Tn @ Tn.transpose(-2, -1)
        neg_inf = torch.finfo(C.dtype).min
        C = torch.where(C >= 0, C, torch.full_like(C, neg_inf))
        A = torch.softmax(self.tau * C, dim=-1)

        B, N, D = x.shape
        num_heads = attn.num_heads
        head_dim = getattr(attn, "head_dim", None) or (D // num_heads)
        qkv = attn.qkv(block.norm1(x))
        qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        v = qkv[2]

        attn_out = A.unsqueeze(1) @ v
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)
        attn_out = attn.proj(attn_out)
        proj_drop = getattr(attn, "proj_drop", None)
        if proj_drop is not None:
            attn_out = proj_drop(attn_out)

        ls1 = getattr(block, "ls1", nn.Identity())
        dp1 = getattr(block, "drop_path1", nn.Identity())
        ls2 = getattr(block, "ls2", nn.Identity())
        dp2 = getattr(block, "drop_path2", nn.Identity())
        h = x + dp1(ls1(attn_out))
        h = h + dp2(ls2(block.mlp(block.norm2(h))))
        return h


def self_correlating_global_aggregation(feat_map, scga_scaling=10.0):
    """RADSeg's `RADSegEncoder._self_correlating_global_aggregation` (its mean is over the whole batch)."""
    b, tokens, h, w = feat_map.shape
    feat_map = feat_map.flatten(2, 3).transpose(1, 2)
    sim_tokens = F.normalize(feat_map, dim=-1)
    sim_matrix = torch.bmm(sim_tokens, sim_tokens.transpose(1, 2))
    sim_matrix = (sim_matrix - torch.mean(sim_matrix)) * scga_scaling
    sim_matrix[sim_matrix < 0] = -torch.inf
    sim_matrix = F.softmax(sim_matrix, dim=-1)
    attn_output = torch.bmm(sim_matrix, feat_map)
    attn_output = attn_output.transpose(1, 2).view(b, tokens, h, w)
    return attn_output


def _gaussian_window(dim1: int, dim2: int, std: float, device) -> torch.Tensor:
    c = 1.0 / (std * math.sqrt(2))
    s1 = -(dim1 - 1) / 2.0
    k1 = torch.linspace(s1 * c, (s1 + dim1 - 1) * c, dim1, device=device)
    s2 = -(dim2 - 1) / 2.0
    k2 = torch.linspace(s2 * c, (s2 + dim2 - 1) * c, dim2, device=device)
    d2 = (torch.stack(torch.meshgrid(k1, k2, indexing="ij")) ** 2).sum(0)
    return torch.exp(-d2)


def spatial_prior(h_p: int, w_p: int, std: float, num_prefix: int, device, legacy: bool = False) -> torch.Tensor:
    """RADSeg's axis-corrected prior (`legacy=True` is RayFronts' (W, H) order)."""
    d1, d2 = (w_p, h_p) if legacy else (h_p, w_p)
    win = _gaussian_window(2 * d1 - 1, 2 * d2 - 1, std, device)
    eye = torch.eye(d1, device=device), torch.eye(d2, device=device)
    m = torch.einsum("ij,kl->ijkl", *eye).permute((0, 3, 1, 2)).contiguous()
    out = F.conv2d(m.view(-1, d1, d2).unsqueeze(1), win.unsqueeze(0).unsqueeze(1), padding="same").squeeze(1)
    out = out.view(d1 * d2, d1 * d2)
    if num_prefix > 0:
        n = d1 * d2
        out = torch.vstack([torch.zeros((num_prefix, n), device=device), out])
        out = torch.hstack([torch.zeros((n + num_prefix, num_prefix), device=device), out])
    return out


class GaussKernelAttn(nn.Module):
    """RayFronts' NACLIP attention for RADIO, with its environment switches as arguments."""

    def __init__(self, orig_attn, input_resolution: tuple, gauss_std: float, device, dim: int,
                 qk_norm: bool = False, num_prefix_tokens: int = 8,
                 keep_qk: bool = False, fix_gauss: bool = False, no_gauss_add: bool = False) -> None:
        super().__init__()
        num_heads = orig_attn.num_heads
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.input_resolution = input_resolution
        self.gauss_std = gauss_std
        self.device = device
        self.num_prefix_tokens = num_prefix_tokens
        self.fix_gauss = fix_gauss
        self.no_gauss_add = no_gauss_add
        self.keep_qk = keep_qk
        self.attn_addition = self._build_addition(input_resolution)

        self.qkv = orig_attn.qkv
        self.q_norm = orig_attn.q_norm if qk_norm else nn.Identity()
        self.k_norm = orig_attn.k_norm if qk_norm else nn.Identity()
        self.attn_drop = orig_attn.attn_drop
        self.proj = orig_attn.proj
        self.proj_drop = orig_attn.proj_drop

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        B, N, C = x.shape
        x_out = self.custom_attn(x.permute(1, 0, 2))
        x_out = x_out.permute(1, 0, 2)
        return x_out

    @staticmethod
    def gaussian_window(dim1, dim2, std=5., device="cuda"):
        constant = 1 / (std * math.sqrt(2))
        start = -(dim1 - 1) / 2.0
        k1 = torch.linspace(start=start * constant, end=(start + (dim1 - 1)) * constant, steps=dim1,
                            dtype=torch.float, device=device)
        start = -(dim2 - 1) / 2.0
        k2 = torch.linspace(start=start * constant, end=(start + (dim2 - 1)) * constant, steps=dim2,
                            dtype=torch.float, device=device)
        dist_square_to_mu = (torch.stack(torch.meshgrid(k1, k2, indexing="ij")) ** 2).sum(0)
        return torch.exp(-dist_square_to_mu)

    @staticmethod
    def get_attention_addition(dim1, dim2, window, num_prefix_tokens=8):
        d = window.device
        m = torch.einsum("ij,kl->ijkl", torch.eye(dim1, device=d), torch.eye(dim2, device=d))
        m = m.permute((0, 3, 1, 2)).contiguous()
        out = F.conv2d(m.view(-1, dim1, dim2).unsqueeze(1), window.unsqueeze(0).unsqueeze(1),
                       padding='same').squeeze(1)
        out = out.view(dim1 * dim2, dim1 * dim2)
        if num_prefix_tokens > 0:
            v_adjusted = torch.vstack([torch.zeros((num_prefix_tokens, dim1 * dim2), device=d), out])
            out = torch.hstack([torch.zeros((dim1 * dim2 + num_prefix_tokens, num_prefix_tokens), device=d),
                                v_adjusted])
        return out

    def custom_attn(self, x):
        num_heads = self.num_heads
        num_tokens, bsz, embed_dim = x.size()
        head_dim = embed_dim // num_heads
        scale = head_dim ** -0.5

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)

        if self.keep_qk:
            attn_weights = torch.bmm(q, k.transpose(1, 2)) * scale
        else:
            attn_weights = torch.bmm(k, k.transpose(1, 2)) * scale

        if not self.no_gauss_add:
            attn_weights += self.attn_addition
        attn_weights = F.softmax(attn_weights, dim=-1)

        attn_output = torch.bmm(attn_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
        attn_output = self.proj(attn_output)
        attn_output = self.proj_drop(attn_output)
        return attn_output

    def _build_addition(self, input_resolution):
        h, w = input_resolution
        n_patches = (h // 16, w // 16) if self.fix_gauss else (w // 16, h // 16)
        window_size = [side * 2 - 1 for side in n_patches]
        window = GaussKernelAttn.gaussian_window(*window_size, std=self.gauss_std, device=self.device)
        return GaussKernelAttn.get_attention_addition(*n_patches, window, self.num_prefix_tokens).unsqueeze(0)

    def update_input_resolution(self, input_resolution):
        self.input_resolution = input_resolution
        self.attn_addition = self._build_addition(input_resolution)


def compute_cos_sim(vec1: torch.FloatTensor, vec2: torch.FloatTensor, softmax: bool = False) -> torch.FloatTensor:
    N, C1 = vec1.shape
    M, C2 = vec2.shape
    C = C1
    vec1 = vec1 / vec1.norm(dim=-1, keepdim=True)
    vec1 = vec1.reshape(1, N, 1, C)
    vec2 = vec2 / vec2.norm(dim=-1, keepdim=True)
    vec2 = vec2.reshape(M, 1, C, 1)
    sim = (vec1 @ vec2).reshape(M, N)
    if softmax:
        return torch.softmax(100 * sim, dim=-1)
    return sim


def single_inference(radio, rgb_image):
    """RADSeg's `_single_inference` (snap to a supported resolution, backbone features as (B, C, h, w))."""
    B, C, H, W = rgb_image.shape
    hh, ww = radio.get_nearest_supported_resolution(H, W)
    if (hh, ww) != (H, W):
        rgb_image = F.interpolate(rgb_image, size=(hh, ww), mode="bilinear", align_corners=False)
        H, W = hh, ww
    H_, W_ = H // radio.patch_size, W // radio.patch_size
    out = radio(rgb_image).features
    return out.permute(0, 2, 1).reshape(B, -1, H_, W_)


def preprocess_image(image, stride=16, slide_crop=336):
    longer_side = max(image.shape[2:])
    h, w = image.shape[2:]
    if h % stride == 0 and w % stride == 0:
        return image
    if longer_side % stride != 0:
        dst_longer = (longer_side // stride + 1) * stride
    else:
        dst_longer = longer_side
    new_h = int(h * dst_longer / longer_side)
    new_w = int(w * dst_longer / longer_side)
    if new_h % stride != 0:
        new_h = (new_h // stride + 1) * stride
    if new_w % stride != 0:
        new_w = (new_w // stride + 1) * stride
    new_h, new_w = max(new_h, slide_crop), max(new_w, slide_crop)
    return torch.nn.functional.interpolate(image, (new_h, new_w), mode='bilinear', align_corners=False)


def sliding_inference(single, img, stride, crop_size, patch_size=16):
    """RADSeg's `_sliding_inference` + `_get_windowed_imgs` for one image; `single` is `_single_inference`."""
    img = preprocess_image(img, stride, crop_size)
    h_stride, w_stride = stride, stride
    h_crop, w_crop = crop_size, crop_size
    batch_size, _, h_img, w_img = img.shape
    h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
    crop_imgs, patch_locs = [], []
    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * h_stride
            x1 = w_idx * w_stride
            y2 = min(y1 + h_crop, h_img)
            x2 = min(x1 + w_crop, w_img)
            y1 = max(y2 - h_crop, 0)
            x1 = max(x2 - w_crop, 0)
            crop_imgs.append(img[:, :, y1:y2, x1:x2])
            patch_locs.append(torch.tensor([y1 // patch_size, x1 // patch_size, y2 // patch_size, x2 // patch_size]))
    image_feats = single(torch.cat(crop_imgs, dim=0))
    feat_dim = image_feats.shape[1]
    h_feat = math.ceil(h_img / patch_size)
    w_feat = math.ceil(w_img / patch_size)
    feat_map = torch.zeros((batch_size, feat_dim, h_feat, w_feat), dtype=image_feats.dtype, device=image_feats.device)
    count_mat = torch.zeros((batch_size, 1, h_feat, w_feat), dtype=image_feats.dtype, device=image_feats.device)
    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            coord = patch_locs[h_idx * w_grids + w_idx]
            img_feat = image_feats[h_idx * w_grids + w_idx]
            feat_map[:, :, coord[0]:coord[2], coord[1]:coord[3]] += img_feat
            count_mat[:, :, coord[0]:coord[2], coord[1]:coord[3]] += 1
    return feat_map / count_mat


def predict(seg_probs, orig_img_size, prompt_denoising_thresh=0.5):
    """RADSeg's prediction path after `_get_seg_logits` (no SAM refinement, no ignore label)."""
    seg_probs = nn.functional.interpolate(seg_probs, size=orig_img_size, mode='bilinear', align_corners=False)
    B, C, H, W = seg_probs.shape
    seg_probs = seg_probs.permute(0, 2, 3, 1).reshape(-1, C)
    max_sim_per_class = torch.max(seg_probs, dim=0).values
    low_conf_classes = torch.argwhere(max_sim_per_class < prompt_denoising_thresh)
    seg_probs[:, low_conf_classes] = 0
    seg_probs = seg_probs.reshape(B, H, W, C).permute(0, 3, 1, 2)
    max_sim_per_pixel, seg_pred = torch.max(seg_probs, dim=1, keepdim=True)
    return seg_probs, seg_pred


openai_imagenet_template = [
    lambda c: f'a bad photo of a {c}.',
    lambda c: f'a photo of many {c}.',
    lambda c: f'a sculpture of a {c}.',
    lambda c: f'a photo of the hard to see {c}.',
    lambda c: f'a low resolution photo of the {c}.',
    lambda c: f'a rendering of a {c}.',
    lambda c: f'graffiti of a {c}.',
    lambda c: f'a bad photo of the {c}.',
    lambda c: f'a cropped photo of the {c}.',
    lambda c: f'a tattoo of a {c}.',
    lambda c: f'the embroidered {c}.',
    lambda c: f'a photo of a hard to see {c}.',
    lambda c: f'a bright photo of a {c}.',
    lambda c: f'a photo of a clean {c}.',
    lambda c: f'a photo of a dirty {c}.',
    lambda c: f'a dark photo of the {c}.',
    lambda c: f'a drawing of a {c}.',
    lambda c: f'a photo of my {c}.',
    lambda c: f'the plastic {c}.',
    lambda c: f'a photo of the cool {c}.',
    lambda c: f'a close-up photo of a {c}.',
    lambda c: f'a black and white photo of the {c}.',
    lambda c: f'a painting of the {c}.',
    lambda c: f'a painting of a {c}.',
    lambda c: f'a pixelated photo of the {c}.',
    lambda c: f'a sculpture of the {c}.',
    lambda c: f'a bright photo of the {c}.',
    lambda c: f'a cropped photo of a {c}.',
    lambda c: f'a plastic {c}.',
    lambda c: f'a photo of the dirty {c}.',
    lambda c: f'a jpeg corrupted photo of a {c}.',
    lambda c: f'a blurry photo of the {c}.',
    lambda c: f'a photo of the {c}.',
    lambda c: f'a good photo of the {c}.',
    lambda c: f'a rendering of the {c}.',
    lambda c: f'a {c} in a video game.',
    lambda c: f'a photo of one {c}.',
    lambda c: f'a doodle of a {c}.',
    lambda c: f'a close-up photo of the {c}.',
    lambda c: f'a photo of a {c}.',
    lambda c: f'the origami {c}.',
    lambda c: f'the {c} in a video game.',
    lambda c: f'a sketch of a {c}.',
    lambda c: f'a doodle of the {c}.',
    lambda c: f'a origami {c}.',
    lambda c: f'a low resolution photo of a {c}.',
    lambda c: f'the toy {c}.',
    lambda c: f'a rendition of the {c}.',
    lambda c: f'a photo of the clean {c}.',
    lambda c: f'a photo of a large {c}.',
    lambda c: f'a rendition of a {c}.',
    lambda c: f'a photo of a nice {c}.',
    lambda c: f'a photo of a weird {c}.',
    lambda c: f'a blurry photo of a {c}.',
    lambda c: f'a cartoon {c}.',
    lambda c: f'art of a {c}.',
    lambda c: f'a sketch of the {c}.',
    lambda c: f'a embroidered {c}.',
    lambda c: f'a pixelated photo of a {c}.',
    lambda c: f'itap of the {c}.',
    lambda c: f'a jpeg corrupted photo of the {c}.',
    lambda c: f'a good photo of a {c}.',
    lambda c: f'a plushie {c}.',
    lambda c: f'a photo of the nice {c}.',
    lambda c: f'a photo of the small {c}.',
    lambda c: f'a photo of the weird {c}.',
    lambda c: f'the cartoon {c}.',
    lambda c: f'art of the {c}.',
    lambda c: f'a drawing of the {c}.',
    lambda c: f'a photo of the large {c}.',
    lambda c: f'a black and white photo of a {c}.',
    lambda c: f'the plushie {c}.',
    lambda c: f'a dark photo of a {c}.',
    lambda c: f'itap of a {c}.',
    lambda c: f'graffiti of the {c}.',
    lambda c: f'a toy {c}.',
    lambda c: f'itap of my {c}.',
    lambda c: f'a photo of a cool {c}.',
    lambda c: f'a photo of a small {c}.',
    lambda c: f'a tattoo of the {c}.',
]


def encode_labels(adaptor, labels, device='cpu'):
    """RADSeg's `encode_labels`: the mean of L2-normalized prompt embeddings (not renormalized)."""
    out = []
    for label in labels:
        prompts = [pt(label) for pt in openai_imagenet_template]
        text = adaptor.tokenizer(prompts).to(device)
        feats = adaptor.encode_text(text)
        feats /= feats.norm(dim=-1, keepdim=True)
        out.append(feats.mean(dim=0, keepdim=True))
    return torch.cat(out, dim=0)
