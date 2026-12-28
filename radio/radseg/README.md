# RADSeg on RADIO

`radio.radseg` implements [RADSeg](https://radseg-ovss.github.io/) ([paper](https://arxiv.org/abs/2511.19704), [code](https://github.com/RADSeg-OVSS/RADSeg)) for RADIO models: zero-shot, open-vocabulary semantic segmentation with no training.

A RADIO model's language adaptor, such as `siglip2`, maps the backbone's summary token into the embedding space of its text encoder. RADSeg applies that adaptor's summary head to every patch token instead, which gives each patch a feature in the text space. Each pixel is then labeled with the class name whose text embedding is closest. To make the per-patch features suited to this, RADSeg changes how the backbone's last block attends, with SCRA or with NARADIO from [RayFronts](https://rayfronts.github.io/) ([paper](https://arxiv.org/abs/2504.06994), [code](https://github.com/RayFronts/RayFronts)). It can also aggregate the features across the image (SCGA).

RADSeg also evaluates 3D semantic mapping, fusing per-frame features into voxel maps (the 3D results below). This package produces the per-frame features; the mapping is not part of it.

## Quick start

```Python
import torch

model = torch.hub.load('NVlabs/RADIO', 'radseg_model', version='c-radio_v5-h', preset='2d')
model.cuda()

images = torch.rand(1, 3, 512, 512, device='cuda')  # a (B, 3, H, W) tensor, RGB in [0, 1]
out = model.segment(images, ['cat', 'dog'])
out.probs  # (B, 2, H, W): class probabilities
out.preds  # (B, H, W): class indices
```

- **Labels:** `segment` takes class names, or an (L, D) tensor of text embeddings from `model.encode_labels(names)` (each name averaged over the prompt templates) or `model.encode_prompts(prompts)` (raw prompts). Pass a tensor to encode the labels once for many images.
- **Probabilities:** `probs` is the softmax over the labels of 100 x the cosine similarity between each patch's feature and each label's embedding, upsampled to the input size. Per image, the classes whose top probability is below `prompt_denoising_thresh` (default 0.5) get probability 0, and `preds` is the argmax after that. With `ignore_thresh` (default None), the pixels whose top probability is below it get the prediction -1.
- **Features:** `model(images)` returns the RADIO model's own outputs (`'backbone'`, plus one entry per adaptor the RADIO model carries) and `'radseg'`, a `RadioOutput` whose `summary` is None and whose `features` are the language-aligned patch features. `feature_fmt` works as in the RADIO model's forward: `'NLC'` (the default) or `'NCHW'`.
- **Large inputs:** the modified last block forms an N x N token affinity for an image of N tokens. For large images, use sliding-window inference, which bounds that affinity by the window size; with the `'2d'` preset, SCGA still runs on the whole stitched map, an `(h*w) x (h*w)` affinity over its patches. `crop` and `stride` are in pixels, both multiples of the patch size, with 0 < stride <= crop:

```Python
from radio.radseg import sliding_window  # importable once torch.hub.load has loaded the repository

features = sliding_window(model, images, crop=512, stride=256)
out = model.segment_features(features, ['cat', 'dog'], output_size=images.shape[-2:])
```

`sliding_window(..., align=False)` returns the features before the language head: the sliding-window counterpart of `model.encode_image(images)`, for aligning later with `model.align_language`.

## Presets

| `preset` | last-block modifier | feature aggregator |
|---|---|---|
| `'2d'` (default) | SCRA-c, `tau=10` | SCGA, `tau=10` |
| `'3d'` | SCRA-p, `tau=10` | none |
| `'naradio'` | NARADIO: key-key attention with a Gaussian spatial prior, `gauss_std=7` | none |

- **SCRA** (Self-Correlating Recursive Attention), in two variants. Neither refines the other; their modifier names before 2026-11-18, `scra_v1` and `scra_v2`, still work with a FutureWarning.
  - **SCRA-c** (`scra_c`), as RADSeg's released code implements it, replaces the last block's attention. The native attention runs first. Its projected output, split per head, gives `softmax(tau * cos)` weights over the tokens, with negative cosines masked, and these replace the query-key attention over that head's values.
  - **SCRA-p** (`scra_p`), as the RADSeg paper's equations give it, replaces the last block. The native block runs first. One `softmax(tau * cos)` over its output tokens, with negative cosines masked and shared by all heads, routes values recomputed from the block's input; the residual, LayerScale and MLP follow as in the native block.
- **SCGA** (Self-Correlating Global Aggregation): each patch feature becomes the `softmax(tau * (cos - mean cos))`-weighted average of the features of the patches that are more similar to it than the image's mean affinity.
- **NARADIO:** RayFronts' attention for RADIO, adapted from NACLIP. The attention logits are key-key products, plus a Gaussian prior over the distance between patches on the grid. `modifier_kwargs={'attn': 'qk'}` uses query-key logits instead, and `modifier_kwargs={'gauss': False}` drops the prior. `modifier_kwargs={'legacy_grid_order': True}` lays the prior out on a (w, h) grid, as RayFronts does; that is the same prior only for square patch grids.

`radseg_model` also takes:
- `modifier`, `modifier_kwargs`, `aggregator`, `aggregator_kwargs`: override the preset's settings;
- `adaptor_name`: the language adaptor (see [Language adaptor](#language-adaptor));
- `prompt_denoising_thresh`, `ignore_thresh`, `templates`;
- `progress`, `use_ema` and `pos_embed_mode`, which go to `radio_model`.

`radio.radseg.register_last_block_modifier`, `register_feature_aggregator` and `register_preset` add new components and presets.

## How RADSeg uses the RADIO model

- **Backbones:** RADIO models whose backbone is a timm ViT with CPE, such as the RADIOv2.5 and C-RADIO models, or a NaViT with RoPE-2D. E-RADIO, RADIO1D and ViTDet windowed attention are not supported.
  - On a NaViT, the hook also keeps the RoPE positions that the last block runs with, and the modified block uses them. SCRA-c's first pass is the block's own attention, with RoPE on the queries and keys; SCRA-p runs the block as it is, RoPE included. The values that both routings mix come from the block's `qkv`, which RoPE does not rotate. NARADIO is not supported on a NaViT.
- **The RADIO model stays as built.** RADSeg registers one forward pre-hook on the backbone's last block, which keeps the tokens entering that block. After the RADIO model's forward, RADSeg's `head` runs the modified block on them, built from the block's own weights, and then the rest of RADIO's output path.
  - The backbone's own last block still runs, so `'backbone'` holds RADIO's unmodified outputs.
  - `model.remove_hook()` removes the hook, for a caller who passed their own RADIO model to `RADSeg(...)`. The hook keeps the RADSeg object alive until it is removed or the RADIO model is freed.
  - `head` reuses the RADIO model's modules, so `state_dict()` lists those weights twice, under `radio.` and under `head.`.
- <a id="language-adaptor"></a>**Language adaptor:** RADSeg needs an adaptor with a text encoder (type `siglip2` or `open_clip`) whose summary head was trained. Without `adaptor_name`, `radseg_model` takes the first teacher of type `siglip2`, else the first `open_clip` teacher with a SigLIP model, else the first other `open_clip` teacher. For the four models in the table below that have a `version`, that default is the adaptor listed there.

## Results

All results are zero-shot.
- **Text:** class-name embeddings averaged over the 80 OpenAI ImageNet prompt templates, with per-image prompt denoising at 0.5.
- **Inference:** full frame (no sliding window), each model at its default `pos_embed_mode`: `'crop'` for C-RADIOv5-H, `'resize'` for the others.
- **Measurement:** RADSeg's evaluation code, with the presets in the table and the `adaptor_name` listed for each model.

| Model (`version`) | `adaptor_name` | ADE20k mIoU, `'2d'` | Replica, `'3d'` | ScanNet, `'3d'` | ScanNet++, `'3d'` |
|---|---|---|---|---|---|
| C-RADIOv5-H (`c-radio_v5-h`) | `siglip2` | 32.16 | 36.09 / 57.85 | 36.90 / 44.42 | 44.69 / 52.34 |
| C-RADIOv4-H (`c-radio_v4-h`) | `siglip2-g` | 28.08 | 31.97 / 41.89 | 32.83 / 34.68 | 38.58 / 47.72 |
| C-RADIOv3-H (`c-radio_v3-h`) | `siglip2-g` | 26.91 | 32.79 / 49.11 | 35.10 / 40.61 | 40.24 / 53.73 |
| C-RADIOv3-B (`c-radio_v3-b`) | `siglip2` | 28.74 | 33.05 / 59.53 | 39.26 / 48.34 | 36.84 / 54.93 |
| C-RADIOv2-H [1] | `siglip` | 25.80 | 30.95 / 48.81 | 34.21 / 38.83 | 34.36 / 45.38 |

The 3D columns are mIoU / frequency-weighted mIoU (f-mIoU), averaged over scenes.

[1] The published C-RADIOv2-H files do not include the adaptor heads, so this row cannot be reproduced from them.

Image sizes are height x width.

- **ADE20k:** the 2,000 validation images, 150 classes, named as in RADSeg's evaluation code. Each image is rescaled, keeping its aspect ratio, to the largest size whose longer side is at most 2048 px and whose shorter side is at most 576 px (typically 576 x 768).
- **3D:**
  - **Mapping:** each frame's features are fused into a 5 cm voxel map (a mean weighted by hit count), and each ground-truth voxel is labeled from its k = 5 nearest map voxels.
  - **Replica:** 8 scenes (office0-4, room0-2), every 10th frame at 640 x 1136, 101 classes, ground truth from HOV-SG; the dataset's depth.
  - **ScanNet:** 12 scans (scene0011_00/01, scene0050_00-02, scene0231_00-02, scene0378_00-02, scene0518_00), every 10th frame at 640 x 864. Classes: NYU40, with otherprop, otherstructure and otherfurniture ignored. Ground truth lifted from the 2D annotations; sensor depth.
  - **ScanNet++:** 9 scenes (00777c41d4, bcd2436daf, a5114ca13d, 2b1dc6d6a5, d551dac194, f9f95681fd, ea42cd27e6, 20ff72df6e, bf6e439e38), every 10th DSLR frame at 640 x 960, the top 100 benchmark classes, ground truth from RayFronts.
    - Depth is rendered from the aligned mesh for the fisheye camera, then undistorted with the images. Without the undistortion, mIoU is about 4 points lower.
- **C-RADIOv5-H weights:** the fp32 release file; `version='c-radio_v5-h'` loads its copy with the backbone stored in fp16.
- **The presets are not always the best configuration.** On ScanNet, SCRA-c without an aggregator (`modifier='scra_c', aggregator=None`) gives 40.12 / 48.75 for C-RADIOv3-B and 37.75 / 44.68 for C-RADIOv5-H. With SCGA, the `'2d'` preset, C-RADIOv5-H gives 38.94 / 45.53.
- **Not evaluated:** `c-radio_v2-g`, `c-radio_v3-l`, `c-radio_v3-g` and `c-radio_v4-so400m`.

Datasets: [ADE20K](https://ade20k.csail.mit.edu/), [Replica](https://github.com/facebookresearch/Replica-Dataset), [ScanNet](http://www.scan-net.org/) (used under its [Terms of Use](https://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf)) and [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) (used under its Terms of Use).

## Relation to the RADSeg and RayFronts code

[`tests/radseg_reference.py`](../../tests/radseg_reference.py) holds RADSeg's and RayFronts' implementations of these components. The CPU tests check this package against them.

These behaviors differ on purpose:
- **Per image:** SCGA's mean affinity and the prompt denoising are computed per image here, and over the whole batch in RADSeg. They agree at batch size 1.
- **Ignored pixels:** `preds` holds label positions, and pixels below `ignore_thresh` get -1. The RADSeg repository shifts its class indices up by one and gives index 0, its ignore label, to the pixels below its `prediction_thresh`.
- **NARADIO's prior** defaults to the (h, w) grid; `modifier_kwargs={'legacy_grid_order': True}` gives RayFronts' layout.
- **Label embeddings:** `encode_labels` L2-normalizes each label's mean over the templates; RADSeg leaves the mean as it is. The probabilities are the same.

## Citation

If you use RADSeg, please cite RADSeg, and RayFronts for NARADIO and the 3D mapping:

```bibtex
@InProceedings{Alama_2026_CVPR,
    author    = {Alama, Omar and Jariwala, Darshil and Bhattacharya, Avigyan and Kim, Seungchan and Wang, Wenshan and Scherer, Sebastian},
    title     = {RADSeg: Unleashing Parameter and Compute Efficient Zero-Shot Open-Vocabulary Segmentation Using Agglomerative Models},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
    month     = {June},
    year      = {2026},
    pages     = {9294-9304}
}

@inproceedings{alama2025rayfronts,
    title        = {RayFronts: Open-Set Semantic Ray Frontiers for Online Scene Understanding and Exploration},
    author       = {Alama, Omar and Bhattacharya, Avigyan and He, Haoyang and Kim, Seungchan and Qiu, Yuheng and Wang, Wenshan and Ho, Cherie and Keetha, Nikhil and Scherer, Sebastian},
    booktitle    = {2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
    pages        = {5930--5937},
    year         = {2025},
    organization = {IEEE}
}
```

For RADIO itself, see the [citation in the main README](../../README.md#citing-radio).

## License and attribution

NVIDIA's code in this package is covered by the repository's [license](../../LICENSE). Portions are derived from RADSeg and RayFronts, both released by Carnegie Mellon University under the MIT License. The 80 ImageNet prompt templates are copied from OpenAI's [CLIP](https://github.com/openai/CLIP) (MIT License). Each file keeps the notices of the code it derives from:

| File | Derived from |
|---|---|
| `backbone.py`, `model.py`, `scga.py`, `scra.py` | RADSeg |
| `naradio.py` | RADSeg and RayFronts |
| `text.py` | RADSeg; the prompt templates from CLIP |
| `__init__.py` | none. It carries RADSeg's notice as attribution for the package. |
| `registry.py` | none |
| [`tests/radseg_reference.py`](../../tests/radseg_reference.py) | copied from RADSeg, RayFronts and CLIP, for the tests |

The notices:

**RADSeg** ([code](https://github.com/RADSeg-OVSS/RADSeg)), MIT License:

```text
Copyright 2025 Carnegie Mellon University (Omar Alama, Darshil Jariwala, Avigyan Bhattacharya, Seungchan Kim,
Wenshan Wang, Sebastian Scherer)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the “Software”), to deal in the Software without restriction, including without
limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

**RayFronts** ([code](https://github.com/RayFronts/RayFronts)), MIT License:

```text
Copyright 2025 Carnegie Mellon University (Omar Alama, Avigyan Bhattacharya, Haoyang He, Seungchan Kim, Yuheng
Qiu, Wenshan Wang, Cherie Ho, Nikhil Keetha, Sebastian Scherer)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the “Software”), to deal in the Software without restriction, including without
limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

**CLIP** ([code](https://github.com/openai/CLIP)), MIT License:

```text
Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
