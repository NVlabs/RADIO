[![Star on GitHub](https://img.shields.io/github/stars/NVlabs/RADIO.svg?style=social)](https://github.com/NVlabs/RADIO/stargazers)
[![License](https://img.shields.io/badge/license-NC-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/CRADIOv4-arXiv.2601.17237-red.svg)](https://arxiv.org/abs/2601.17237)
[![Paper](https://img.shields.io/badge/FeatSharp-ICML.2025-purple.svg)](https://openreview.net/pdf?id=lioemOcq3H)
[![Paper](https://img.shields.io/badge/FeatSharp-arXiv.2502.16025-purple.svg)](https://arxiv.org/abs/2412.07679)
[![Paper](https://img.shields.io/badge/RADIOv2.5-CVPR.2025-green.svg)](https://openaccess.thecvf.com/content/CVPR2025/papers/Heinrich_RADIOv2.5_Improved_Baselines_for_Agglomerative_Vision_Foundation_Models_CVPR_2025_paper.pdf)
[![Paper](https://img.shields.io/badge/RADIOv2.5-arXiv.2412.07679-green.svg)](https://arxiv.org/abs/2412.07679)
[![Paper](https://img.shields.io/badge/PHI_Standardization-arXiv.2410.01680-orange.svg)](https://arxiv.org/abs/2410.01680)
[![Paper](https://img.shields.io/badge/AM_RADIO-arXiv.2312.06709-blue.svg)](https://arxiv.org/abs/2312.06709)
[![Paper](https://img.shields.io/badge/AM_RADIO-CVPR.2024-blue.svg)](https://openaccess.thecvf.com/content/CVPR2024/papers/Ranzinger_AM-RADIO_Agglomerative_Vision_Foundation_Model_Reduce_All_Domains_Into_One_CVPR_2024_paper.pdf)

# \[CVPR 2024, 2025\] AM-RADIO: Agglomerative Vision Foundation Model - Reduce All Domains Into One

<!-- <div align="left"> -->
<img src="assets/cradio_v4.png" width="256" align="right">
<!-- </div> -->

Official PyTorch implementation of \[CVPR 2025\] [**RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models**](https://arxiv.org/abs/2412.07679)

Official PyTorch implementation of \[CVPR 2024\] [**AM-RADIO: Agglomerative Vision Foundation Model - Reduce All Domains Into One**](https://arxiv.org/abs/2312.06709)


Check out our preprints: [**PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation**](https://arxiv.org/abs/2410.01680) and [**FeatSharp: Your Vision Model Features, Sharper**](https://www.arxiv.org/abs/2502.16025).


Mike Ranzinger, Greg Heinrich, [Jan Kautz](https://jankautz.com/), [Pavlo Molchanov](https://www.pmolchanov.com/).

[NVIDIA Research](https://www.nvidia.com/en-us/research/)

For business inquiries, please visit our website and submit the form: [NVIDIA Research Licensing](https://www.nvidia.com/en-us/research/inquiries/)

\[[C-RADIOv4 Tech Report](https://arxiv.org/abs/2601.17237)\]

\[[RADIOv2.5](https://arxiv.org/abs/2412.07679)\]\[[FeatSharp](https://www.arxiv.org/abs/2502.16025)\]\[[PHI-S](https://arxiv.org/abs/2410.01680)\]\[[AM-RADIO](https://arxiv.org/abs/2312.06709)\]\[[BibTex](#citing-radio)\]

<br clear="left"/>

## Latest Models

C-RADIOv5 ([Commercially Permissive](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf))

Loadable via torchhub (`version='c-radio_v5-h'` or `version='c-radio_v5-b'`) or from HuggingFace:
- [C-RADIOv5-H](https://huggingface.co/nvidia/C-RADIOv5-H)
- [C-RADIOv5-B](https://huggingface.co/nvidia/C-RADIOv5-B)

```Python
import torch

# A torch.hub checkout of this repository from before C-RADIOv5 has no 'c-radio_v5-h' and no RADSeg or captioner
# entry points. `force_reload=True` downloads the current code; once is enough.
model = torch.hub.load('NVlabs/RADIO', 'radio_model', version='c-radio_v5-h', progress=True, skip_validation=True, force_reload=True)
model.cuda().eval()

# List input: images of different sizes, each side a multiple of `model.min_resolution_step`.
images = [torch.rand(3, 512, 768, device='cuda'), torch.rand(3, 1024, 512, device='cuda')]
summary, features = model(images)  # summary: (2, C); features: a list of two (N_i, C) tensors

# With the teacher adaptors, the model returns a dict: 'backbone', and one output per adaptor.
# The `siglip2` adaptor downloads SigLIP2 (google/siglip2-so400m-patch16-naflex) from HuggingFace with `transformers`,
# for its tokenizer and text model.
model = torch.hub.load('NVlabs/RADIO', 'radio_model', version='c-radio_v5-h', adaptor_names=['siglip2', 'dino_v3_7b', 'sam'])
```

From HuggingFace:

```Python
from transformers import AutoConfig, AutoModel

config = AutoConfig.from_pretrained("nvidia/C-RADIOv5-H", trust_remote_code=True)
config.adaptor_names = ["siglip2", "dino_v3_7b"]   # optional
model = AutoModel.from_pretrained("nvidia/C-RADIOv5-H", config=config, trust_remote_code=True)
```

For `pos_embed_mode='resize'` (below), pass `pos_embed_mode='resize'` to `AutoModel.from_pretrained` when you pass no `config`, or set `config.pos_embed_mode = 'resize'` on the config you pass.

**List input.** The model also takes a list of (3, H_i, W_i) tensors that may differ in size, each side a multiple of `model.min_resolution_step`. It returns one summary row per image, concatenated to (B, C), and a list with one features tensor per image, in `feature_fmt` without the batch dimension. Adaptor outputs have the same layout, and an adaptor's `summary` may be None, as for `sam`, which has no summary head. On CUDA with flash-attn installed, the images run as one packed sequence, in which they do not attend to each other; otherwise they run one by one. The HuggingFace model takes lists too.

**Position embeddings.** The `pos_embed_mode` argument of `radio_model` sets how the learned position-embedding canvas is mapped onto an input's patch grid:
- `'crop'` (the default for C-RADIOv5-H): take the exact top-left cells of the canvas, as C-RADIOv5 was trained. A grid larger than the canvas crops the canvas to the input's aspect ratio and interpolates that.
- `'resize'` (the default for earlier models): interpolate the whole canvas to (max side, max side), then take the top-left grid. This is the original behavior.

`radio_captioner` (below) defaults to `'crop'`, the mode its caption decoder was trained and evaluated with.

**ViTDet.** C-RADIOv5-H does not support `vitdet_window_size` (`supports_vitdet=False` in [common.py](./radio/common.py)): `radio_model` raises a `ValueError` before it downloads the checkpoint.

**Adaptor heads.** The `siglip2` adaptor's feature head runs two transformer blocks with 2D RoPE before its MLP, because SigLIP2's patch features depend on context from across the image. The `dino_v3_7b` and `sam` feature heads are per-patch MLPs.

**Precision.** The model loads in fp32 and runs in mixed precision under bf16 autocast (`torch.autocast('cuda', dtype=torch.bfloat16)`, as in the examples below). Its forward also runs after a cast to 16-bit parameters, `model.half()` or `model.to(torch.bfloat16)` (the HuggingFace model too), with adaptors such as `siglip2`, whose feature head keeps its RoPE frequencies in fp32. Without autocast, the backbone's outputs are in that dtype; adaptor outputs stay fp32.

C-RADIOv4 Model Family ([Commercially Permissive](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf))

We've updated our teacher set to \[SigLIP2-g-384, DINOv3-7B, SAM3\], along with some other things, and the result is our strongest set of models to date. See our [tech report](https://arxiv.org/abs/2601.17237) for more details.

Loadable via torchhub (e.g. `model_version='c-radio_v4-h'` or `model_version='c-radio_v4-so400m'`) or from HuggingFace:
- [C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M)
- [C-RADIOv4-H](https://huggingface.co/nvidia/C-RADIOv4-H)

```Python
from PIL import Image

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor
model_version="c-radio_v4-h" # for C-RADIOv4-H model (ViT-H/16)
# model_version="c-radio_v4-so400m" # for C-RADIOv4-SO400M model
# NOTE: `force_reload` will re-download the source code too. If you have used our TorchHub in the past, we strongly recommend
# running with this flag once to pull the latest code.
model = torch.hub.load('NVlabs/RADIO', 'radio_model', version=model_version, progress=True, skip_validation=True, force_reload=True)
model.cuda().eval()

x = Image.open('assets/cradio_v4.png').convert('RGB')
x = pil_to_tensor(x).to(dtype=torch.float32, device='cuda')
x.div_(255.0)  # RADIO expects the input values to be between 0 and 1
x = x.unsqueeze(0) # Add a batch dimension

#### Example 1 ####
# Regular Usage
###################
nearest_res = model.get_nearest_supported_resolution(*x.shape[-2:])
x = F.interpolate(x, nearest_res, mode='bilinear', align_corners=False)

# RADIO expects the input to have values between [0, 1]. It will automatically normalize them to have mean 0 std 1.
summary, spatial_features = model(x)

#### Example 2 ####
# Returning features in NCHW format, for easier spatial handling
###################

# By default, RADIO will return the spatial_features in NLC format, with L being a combined height/width dimension.
# You can alternatively ask for the features in the more computer-vision-convenient format NCHW the following way:
summary, spatial_features = model(x, feature_fmt='NCHW')
assert spatial_features.ndim == 4

#### Example 3 ####
# AMP autocasting (mixed precision, critical for fast performance with self attention)
###################

# RADIO also supports running in mixed precision:
with torch.autocast('cuda', dtype=torch.bfloat16):
    summary, spatial_features = model(x)

#### Example 4 ####
# Decoupled input normalization
###################

# If you'd rather pre-normalize the inputs, then you can do this:
conditioner = model.make_preprocessor_external()

# Now, the model won't change the inputs, and it's up to the user to call `cond_x = conditioner(x)` before
# calling `model(cond_x)`. You most likely would do this if you want to move the conditioning into your
# existing data processing pipeline.
with torch.autocast('cuda', dtype=torch.bfloat16):
    cond_x = conditioner(x)
    summary, spatial_features = model(cond_x)

#### Example 5 ####
# Teacher adaptors, e.g. for text alignment
###################

# Adaptors
# One or more may be specified via the `adaptor_names` argument
model = torch.hub.load('NVlabs/RADIO', 'radio_model', version=model_version, progress=True, skip_validation=True, adaptor_names=['siglip2-g'])
model.cuda().eval()

vis_output = model(x)
# These are the usual RADIO features
backbone_summary, backbone_features = vis_output['backbone']
# There will also be summary and feature pairs for each of the loaded adaptors
sig2_vis_summary, sig2_vis_features = vis_output['siglip2-g']

# The 'siglip2-g' and 'clip' adaptors (when available) are special because they also support text tokenization and encoding
sig2_adaptor = model.adaptors['siglip2-g']
text_input = sig2_adaptor.tokenizer(['An image of an alien wearing headphones, with three orbs floating overhead']).to('cuda')
text_tokens = sig2_adaptor.encode_text(text_input, normalize=True)

sim = F.cosine_similarity(sig2_vis_summary, text_tokens)
print(sim)
```

We also demonstrate how to use C-RADIOv4 to replace the vision encoder in SAM3 here: https://github.com/mranzinger/sam3-radio/blob/main/demo_sam3_radio.py

## Open-vocabulary segmentation (RADSeg)

`radseg_model` builds RADSeg ([paper](https://arxiv.org/abs/2511.19704), [code](https://github.com/RADSeg-OVSS/RADSeg)): open-vocabulary semantic segmentation with a RADIO backbone and its language adaptor (`siglip2` for C-RADIOv5-H; loading it downloads SigLIP2 from HuggingFace, as noted above).

```Python
import torch

model = torch.hub.load('NVlabs/RADIO', 'radseg_model', version='c-radio_v5-h', preset='2d')
model.cuda()

images = torch.rand(1, 3, 512, 512, device='cuda')  # a (B, 3, H, W) tensor, RGB in [0, 1]
out = model.segment(images, ['cat', 'dog'])
out.probs  # (B, 2, H, W): class probabilities
out.preds  # (B, H, W): class indices
```

- **Presets:** `'2d'` (SCRA-c + SCGA), `'3d'` (SCRA-p) and `'naradio'` (NACLIP-style key-key attention with a Gaussian spatial prior). SCRA-c is Self-Correlating Recursive Attention as RADSeg's released code implements it, SCRA-p as the RADSeg paper's equations give it. A model's torch.hub entry can change a preset's settings for that model: C-RADIOv5-B runs `'2d'` and `'3d'` without SCRA.
- **Outputs:** `probs` is the softmax over the labels of 100 x the cosine similarity between each patch's language-aligned feature and each label's text embedding, upsampled to the input size. Per image, the classes whose top probability is below `prompt_denoising_thresh` (default 0.5) get probability 0 in `probs`; `preds` is the argmax after that.
- **Ignored pixels:** with `ignore_thresh` (default None), the pixels whose top probability is below it get the prediction -1. The RADSeg repository instead assigns the pixels below its `prediction_thresh` to class 0.
- **Features:** `model(images)` returns the RADIO model's outputs (`'backbone'`) plus `'radseg'`, whose `features` are the language-aligned features, in `feature_fmt` as for `radio_model`. RADSeg leaves the RADIO model as built: a forward hook on the last block passes that block's input to RADSeg's modified version of the block, which uses the same weights.
- **Large inputs:** the modified last block forms an N x N token affinity for an image of N tokens. For large inputs, use sliding-window inference, with `crop` and `stride` in pixels, both multiples of the patch size and 0 < stride <= crop:

```Python
from radio.radseg import sliding_window  # importable once torch.hub.load has loaded the repository

features = sliding_window(model, images, crop=512, stride=256)
out = model.segment_features(features, ['cat', 'dog'], output_size=images.shape[-2:])
```

`sliding_window(..., align=False)` returns the features before the language head, the sliding-window counterpart of `model.encode_image(images)`, for aligning later with `model.align_language`.

## Captioning, grounding and detection

C-RADIOv5-H includes a caption decoder: a text decoder that cross-attends to the backbone's patch tokens. `radio_captioner` loads it together with the backbone. With `segmentation=True`, it also loads the `sam` adaptor and the SAM decoder, which turn boxes into masks.

```Python
import torch

cap = torch.hub.load('NVlabs/RADIO', 'radio_captioner', version='c-radio_v5-h', segmentation=True)
cap.cuda()

# A (B, 3, H, W) tensor or a list of (3, H, W) tensors, RGB in [0, 1]. Images are not resized: both sides must be
# multiples of the patch size, 16.
images = [torch.rand(3, 512, 768, device='cuda'), torch.rand(3, 384, 512, device='cuda')]
captions = cap(images, 'caption')                              # one str per image
boxes = cap(images, 'ground', phrase='the dog', segment=True)  # per image: a Box with a mask, or None
```

**Tokenizer.** The caption decoder uses the `mistralai/Mistral-7B-v0.1` tokenizer, which is licensed under the Apache License 2.0. `radio_captioner` loads it from the HuggingFace hub with `transformers`, which the captioner therefore needs; RADIO does not redistribute the tokenizer.

**Tasks.** `cap(images, task, **arguments)` runs one task on every image and returns one result per image. Coordinates are pixels of the input image.

| Task | Arguments | Result | Default `max_new_tokens` |
|---|---|---|---|
| `caption` | | `str` | 4096 |
| `ground` | `phrase`, `kind=None` | `Box`; None if the answer has no box | 20 |
| `region_caption` | `box` (x0, y0, x1, y1), `kind=None` | `RegionCaption` | 4096 |
| `detect` | | list of `Detection` | 2048 |
| `detect_phrase` | `query`, `kind=None` | list of `Box`; empty when nothing matches | 1024 |
| `keypoints` | `query=None` | `Person`; None if the answer has no person | 1024 |
| `detect_keypoints` | `query=None`, `dedup_oks=0.6` | list of `Person` | 2048 |

- `kind` is one of `'Text'`, `'LaTeX'`, `'Markdown'`, `'Caption'`, `'Object'` and `'Part'`, or None for an untyped prompt.
- `Box.xyxy` is (x0, y0, x1, y1), not clipped to the image. A `Detection` has a `box`, a `kind` and a `phrase`. A `RegionCaption` has a `text` and a `kind`: the requested kind, or for an untyped prompt the kind that the answer states.
- `Person.points` is a (19, 2) float32 CPU tensor of (x, y), NaN where a point is absent, in the order of `radio.caption.tasks.KEYPOINT_NAMES` (`nose` to `right_ankle`, then `left_hand` and `right_hand`). `Person.box` is the bounding box of the present points.
- The decoder can list a person again after the others, so `detect_keypoints` drops a person whose object keypoint similarity (OKS) with an earlier one in its answer is at least `dedup_oks`; `dedup_oks=None` keeps every person.
- The default budgets are `radio.caption.tasks.MAX_NEW_TOKENS`; `max_new_tokens=` sets another. When the budget cuts a list answer, the cut item is dropped, except a `detect` item whose box is complete: it keeps its cut phrase.

**Encode once, run several prompts.** `cap.encode(images)` runs the backbone once for all the images and returns one context per image. `cap.run(context, task, ...)` decodes one prompt on one context, with the arguments above, and returns one result:

```Python
contexts = cap.encode(images)
items = cap.run(contexts[0], 'detect')
persons = cap.run(contexts[0], 'detect_keypoints', segment=True)
```

A context keeps the image's patch tokens in fp32, and the keys and values of every decoder block's cross-attention over them. With C-RADIOv5-H's decoder (12 blocks of width 768, over 1280-wide tokens), the keys and values take 7.2 times the memory of the tokens where they are bf16 (on CUDA, or with bf16 parameters), and 14.4 times where they are fp32 (on CPU with fp32 parameters).

**Masks.** `segment=True` needs a captioner loaded with `segmentation=True`, and a task that returns boxes. It fills the `mask` of each returned `Box` and `Person` with an (H, W) bool tensor on the image's device. The mask comes from the SAM ViT-H decoder bundled in the C-RADIOv5-H checkpoint, prompted with the box, on the `sam` adaptor's features of the same backbone tokens. A person's box is the bounding box of its present points.

**Using it.**
- The captioner loads in fp32. On CUDA the backbone and the decoder run under bf16 autocast, and the SAM side runs in fp32. `cap = cap.to(torch.bfloat16)` runs every task with bf16 parameters, `segment=True` included, on CPU and CUDA; the SAM side then runs in bf16 too. The results keep their types.
- Use one captioner per device. `nn.DataParallel` is not supported, and when several threads decode at once, load the captioner with `use_cuda_graph=False`.
- `keypoints` and `detect_keypoints` can return a `Person` with no present point. Its `box` is None, and `segment=True` gives it no mask.

**Fine-tuning.** `cap.decoder` computes teacher-forced logits, and `radio.caption.losses.caption_loss` is its training loss. One step with a frozen backbone:

```Python
import torch

cap = torch.hub.load('NVlabs/RADIO', 'radio_captioner', version='c-radio_v5-h').cuda()
# torch.hub.load imported this repository's `radio` package, so its modules are importable now.
from radio.caption import tasks
from radio.caption.losses import caption_loss

tok, decoder = cap.tokenizer, cap.decoder.train()
images = torch.rand(2, 3, 512, 512, device='cuda')  # the training images, RGB in [0, 1]
rows = [tasks.caption_row(tok, 'A dog runs along the beach.'),  # one training row per image
        tasks.ground_row(tok, 'the dog', tasks.to_unit((40, 96, 300, 400), (512, 512)))]  # box in pixels
input_ids, labels, coords = (t.cuda() for t in tasks.shift_for_training(rows))

with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    memory = cap.radio(images).features.float()  # (B, N, C) patch tokens
logits = decoder(memory, input_ids)  # (B, T, vocab_size), fp32
loss = caption_loss(logits, labels, coords, digit_ids=tok.digit_ids)
loss.backward()  # then step an optimizer over decoder.parameters()
```

The row builders in `radio.caption.tasks` write each task's training format. `caption_loss` is cross entropy over the supervised tokens (those after the task prefix), with a coordinate loss at the digits of boxes and points. Its defaults are those of the released decoder's last training stage; the rest of that training recipe is not reproduced.

**Known limitations.**
- `ground` answers with a box even when the phrase is not in the image. `detect_phrase` can answer that nothing matches (an empty list): its training rows include such answers.
- `detect` can use its whole token budget without ending its answer. The result then holds the items that fit in the budget, by the rule under **Tasks**.
- Each task's prompt and answer together are capped at the task's entry in `cap.decoder.config.max_len` (keyed by `radio.caption.tasks.TASK_MAX_LEN_KEY`): 16,384 tokens for `caption` and `detect`. Decoding stops at the cap whatever `max_new_tokens` allows, and a prompt that alone reaches the cap raises a `ValueError`.

## RADIO1D (Research)

RADIO1D is a Vision Transformer variant that compresses spatial tokens into a variable-length 1D sequence of "global tokens" during encoding, and reconstructs the full spatial resolution via a decoder. The number of tokens can be chosen at inference time, providing a tunable trade-off between feature compactness and reconstruction fidelity.

A RADIO1D model exposes two named "necks":
- `encoder` — the compressed 1D global tokens, shape `(B, num_tokens, C)`
- `decoder` — the spatially-reconstructed features, shape `(B, H*W, C)`

Two new arguments on `radio_model()` / `RADIOModel.forward()` plumb this through:
- `num_tokens: Optional[int]` — number of tokens to keep in the 1D encoder output (default: model's max).
- `neck_name: Optional[str]` — which neck's output to return (default: returns a dict of all necks for multi-neck models).

You can qualitatively visualize the trade-off by sweeping `num_tokens` over a single image with [`examples/visualize_features.py`](./examples/visualize_features.py):

```bash
python examples/visualize_features.py -v <radio1d_checkpoint> -d <image_dir> \
    --neck decoder --animate-radio1d \
    --radio1d-start 1 --radio1d-end 512 --radio1d-step 32
```

Pretrained checkpoints are not yet released.

## Older Models

C-RADIOv3 Model Family ([Commercially Permissive](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf))

Loadable via torchhub (e.g. `model_version='c-radio_v3-h'`) or from HuggingFace:
- [C-RADIOv3-B](https://huggingface.co/nvidia/C-RADIOv3-B)
- [C-RADIOv3-L](https://huggingface.co/nvidia/C-RADIOv3-L)
- [C-RADIOv3-H](https://huggingface.co/nvidia/C-RADIOv3-H)
- [C-RADIOv3-g](https://huggingface.co/nvidia/C-RADIOv3-g)

Now, also supported as a [Foundation Model in TAO Toolkit](https://docs.nvidia.com/tao/tao-toolkit/text/foundation_models/overview.html)!

---


## News/Release

- [12.28.2026] C-RADIOv5 has been released.
    - Load via TorchHub (`version='c-radio_v5-h'` or `version='c-radio_v5-b'`) or
    - HuggingFace: [C-RADIOv5-H](https://huggingface.co/nvidia/C-RADIOv5-H) [C-RADIOv5-B](https://huggingface.co/nvidia/C-RADIOv5-B)
    - New: a caption decoder for captioning, grounding, detection and keypoints (`radio_captioner`), open-vocabulary segmentation with RADSeg (`radseg_model`), and a Depth Anything 3 adaptor (`da3`).
- [1.29.2026] RADSeg code was open sourced. [Code](https://github.com/RADSeg-OVSS/RADSeg) [Paper](https://arxiv.org/abs/2511.19704)
- [1.27.2026] C-RADIOv4 has been released.
    - Load via TorchHub or
    - HuggingFace: [C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M) [C-RADIOv4-H](https://huggingface.co/nvidia/C-RADIOv4-H)
- [11.26.2025] [RADSeg](https://arxiv.org/abs/2511.19704): Shout out to Alama, Jariwala, Bhattacharya et al. who have pushed RADIO even further in the domain of Open Vocabulary Semantic Segmentation in both the 2D and 3D domains. They've strongly set the SOTA, both in raw metrics, and especially on pareto, running significantly faster than nearby competitors.
- [6.25.2025] [FeatSharp](https://github.com/NVlabs/FeatSharp) code is now available! We used this to train all of the C-RADIOv3 models, and also the C-RADIOv2-VLM model that's powering Llama Nemotron Nano VL 8B, currently \#1 on [OCR Bench v2](https://ling99-ocrbench-v2-leaderboard.hf.space/).
- [6.3.2025] 🔥🔥🔥 C-RADIOv3 has been released. These are [commercially viable models](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf), and also represent our strongest models to date!
  - Can be loaded using TorchHub, or:
  - Huggingface: [C-RADIOv3-B](https://huggingface.co/nvidia/C-RADIOv3-B) [C-RADIOv3-L](https://huggingface.co/nvidia/C-RADIOv3-L) [C-RADIOv3-H](https://huggingface.co/nvidia/C-RADIOv3-H) [C-RADIOv3-g](https://huggingface.co/nvidia/C-RADIOv3-g)
- [5.1.2025] FeatSharp has been accepted to **ICML 2025**.
- [2.26.2025] RADIOv2.5 paper has been accepted to **CVPR 2025**. See you in Nashville.
- [12.18.2024] We release C-RADIO, a ViT-H/16 model which can be used for commercial products, under the [NVIDIA Open Model License Agreement](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf) license!
- [12.11.2024] We release RADIOv2.5 ViT-g/14, our biggest model yet!
- [12.10.2024] We release \[[RADIO-Amplified](https://arxiv.org/abs/2412.07679)\] to ArXiv with details on our method to address the mode-switching issue (previously described in this [tech report](./RADIOv2.5_tech_report.md)) and our efficient VLM integration method.
- [10.2.2024] 🔥🔥 RADIOv2.5 ViT-H/16 model is released. We have also released \[[PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation](https://arxiv.org/abs/2410.01680)\] to ArXiv that details one of the major algorithm updates behind the version 2.5 releases.
- [7.22.2024] 🔥 RADIOv2.5 ViT-B/16 and ViT-L/16 are released. For VLLM tasks, RADIOv2.5-B is as good or better than RADIOv2, and RADIOv2.5-L is much better! See [tech report](./RADIOv2.5_tech_report.md).
- [4.30.2024] 🔥 README is updated with more metrics, Arxiv is updated with new results.
- [3.21.2024] 🔥 RADIOv2.1 is released. Trained in bf16, improves metrics!
- [2.26.2024]  AM-RADIO paper has been accepted to **CVPR 2024**
- [2.15.2024]  RADIOv2 is released. Trained with DFN CLIP; OpenAI CLIP; DINOv2; SAM teachers. Note that SAM teacher was not used in previous models.
- [1.5.2024] Initial github repo is released.

---

## Abstract


AM-RADIO is a framework to distill Large Vision Foundation models into a single one.
RADIO, a new vision foundation model, excels across visual domains, serving as a superior replacement for vision backbones. Integrating CLIP variants, DINOv2, and SAM through distillation, it preserves unique features like text grounding and segmentation correspondence. Outperforming teachers in ImageNet zero-shot (+6.8%), kNN (+2.39%), and linear probing segmentation (+3.8%) and vision-language models (LLaVa 1.5 up to 1.5%), it scales to any resolution, supports non-square images. We offer an efficient variant, E-RADIO, which achieves is 6-10x faster than CLIP and DINOv2.

<div align="left">
  <img src="assets/radio_overview_github.png" width="768"/>
</div>

## Licensing

Models prefixed with `C-RADIO` are governed by the [NVIDIA Open Model License](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf), which enables commercial use cases.

Models prefixed with `E-RADIO` and `RADIO` are governed by the [NSCL LICENSE](./LICENSE) file, which is non-commercial.

## Quick start and model versions:

The latest model version is C-RADIOv5. We will update the description once new model is available.

### Finding Supported Versions

The list of available versions, and some of their attributes, can be found in [common.py](./radio/common.py). Those keys in the `RESOURCE_MAP` dictionary may be used as the `version` argument in `torch.hub.load`. Refer to the licensing section above for the use restrictions of particular models.

### C-RADIO

The C-RADIO (stands for Commercial RADIO) family of models are trained using different data that is commercially viable. Because of this, it enables us to release with the [NVIDIA Open Model License](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf) which allows for commercial use cases.

Along with the TorchHub usage above, we also support HuggingFace

<details>
<summary> HuggingFace </summary>
### HuggingFace (HF)

```Python
import torch
from PIL import Image
from transformers import AutoModel, CLIPImageProcessor

# hf_repo = "nvidia/E-RADIO" # For E-RADIO.
#hf_repo = "nvidia/RADIO-B" # For RADIO-B.
hf_repo = "nvidia/C-RADIOv4-H" # For RADIO-H.
#hf_repo = "nvidia/RADIO-g" # For RADIO-g.
#hf_repo = "nvidia/C-RADIO" # For C-RADIO-H.
#hf_repo = "nvidia/RADIO-L" # For RADIO-L.

image_processor = CLIPImageProcessor.from_pretrained(hf_repo)
model = AutoModel.from_pretrained(hf_repo, trust_remote_code=True)
model.eval().cuda()

image = Image.open('./assets/radio.png').convert('RGB')
pixel_values = image_processor(images=image, return_tensors='pt', do_resize=True).pixel_values
pixel_values = pixel_values.cuda()

summary, features = model(pixel_values)
```

</details>


### HuggingFace

```python
import torch
from PIL import Image
from transformers import AutoModel, CLIPImageProcessor

hf_repo = "nvidia/C-RADIOv5-H" # For RADIO.
# hf_repo = "nvidia/E-RADIO" # For E-RADIO.

image_processor = CLIPImageProcessor.from_pretrained(hf_repo)
model = AutoModel.from_pretrained(hf_repo, trust_remote_code=True)
model.eval().cuda()

# The image processor does not resize: both sides of the image must be multiples of the patch size (16).
image = Image.open('./assets/cradio_v4.png').convert('RGB')
pixel_values = image_processor(images=image, return_tensors='pt').pixel_values
pixel_values = pixel_values.cuda()

summary, features = model(pixel_values)
```

In order to use adaptors with models from HuggingFace, first you need to load the config
and set `adaptor_names`, then load the model using this config.

```python
from transformers import AutoConfig, AutoModel

hf_repo = "nvidia/C-RADIOv5-H"
config = AutoConfig.from_pretrained(hf_repo, trust_remote_code=True)
config.adaptor_names = ["siglip2", "dino_v3_7b"]
model = AutoModel.from_pretrained(hf_repo, trust_remote_code=True, config=config)
model.eval().cuda()

out = model(pixel_values)
siglip2_summary, siglip2_features = out["siglip2"].summary, out["siglip2"].features
dino_summary, dino_features = out["dino_v3_7b"].summary, out["dino_v3_7b"].features
```

### Extra Attributes

We have trained this model to be flexible in input dimension. It supports arbitrary input sizes. There are useful properties set for the returned model that you may query:
```Python
model.patch_size: int
model.max_resolution: int # (Images can be no larger than this value on either dimension)
model.preferred_resolution: Tuple[height, width] # This is the primary resolution that RADIO was trained at, and will likely
                                                 # produce best results for summary tasks. Dense tasks require experimentation
                                                 # to find the best resolution.
model.window_size: Optional[int] # If `vitdet_window_size` was specified, this is that value
model.min_resolution_step: int # Combines `patch_size` and `window_size` to define what each image dimension must be a multiple of.
                               # e.g. If `patch_size == 16`, then both width and height must be x*16
                               # If `patch_size == 14` and `window_size == 8` then width and height must be x*14*8

# For convenience, you can also call this function to get the nearest valid input size for a given image
nearest_height, nearest_width = model.get_nearest_supported_resolution(height=1024, width=1024)
```

RADIO allows non-square inputs. In fact, RADIO achieves higher zero-shot classification scores when allowing the larger image dimension to vary, and only fixing the smaller dimension.

#### Supported Adaptors:

- RADIOv2.5: `clip`, `siglip`, `dino_v2`, `sam`
- RADIOv2\[.1\]: `clip`, `dino_v2`, `sam`
- C-RADIOv3: `clip`, `siglip2-g`, `dino_v2`, `sam`
- C-RADIOv4: `siglip2-g`, `dino_v3`, `sam3`
- C-RADIOv5: `siglip2`, `dino_v3_7b`, `sam`

The `clip` and `siglip` adaptors have the additional functionality of supporting tokenization and language encoding. Refer to `examples/zero_shot_imagenet.py` for this use, as well as the [API](https://github.com/NVlabs/RADIO/blob/main/radio/open_clip_adaptor.py#L33-L36).

### Preprocessing

By default, RADIO expects the input images to have normalized values in the `[0, 1]` range. If you already have an existing data pipeline, and you'd like conditioning to occur there instead of within the RADIO model, you can call this function:

```Python
preprocessor = model.make_preprocessor_external()

images = preprocessor(images)
...
output = model(images)
```

<details>
<summary>HuggingFace hub</summary>

All our HuggingFace models are available under the umbrella of the [Nvidia RADIO collection](https://huggingface.co/collections/nvidia/radio-669f77f1dd6b153f007dd1c6).

</details>

### Intermediate Layer Activations
_(Currently only supported with RADIO)_

Intermediate layer activations can be fetched during inference by using the `forward_intermediates()` method.
Example:

```Python
outputs = model.forward_intermediates(images, indices=[7, 15, 23, 31])
```

## Training

_Coming Soon_

## Star History

<a href="https://star-history.com/#NVlabs/RADIO&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=NVlabs/RADIO&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=NVlabs/RADIO&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=NVlabs/RADIO&type=Date" />
 </picture>
</a>

## Citing RADIO

If you find this repository useful, please consider giving a star and citation:

### RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models

#### ArXiv Reference:

```bibtex
@misc{heinrich2025radiov25improvedbaselinesagglomerative,
      title={RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models},
      author={Greg Heinrich and Mike Ranzinger and Hongxu and Yin and Yao Lu and Jan Kautz and Andrew Tao and Bryan Catanzaro and Pavlo Molchanov},
      year={2024},
      eprint={2412.07679},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2412.07679},
}
```

### FeatSharp: Your Vision Model Features, Sharper

#### ICML 2025 Reference
```bibtex
@inproceedings{
ranzinger2025featsharp,
title={FeatSharp: Your Vision Model Features, Sharper},
author={Mike Ranzinger and Greg Heinrich and Pavlo Molchanov and Bryan Catanzaro and Andrew Tao},
booktitle={Forty-second International Conference on Machine Learning},
year={2025},
url={https://openreview.net/forum?id=lioemOcq3H}
}
```

#### ArXiv Reference:
```bibtex
@misc{ranzinger2025featsharpvisionmodelfeatures,
      title={FeatSharp: Your Vision Model Features, Sharper},
      author={Mike Ranzinger and Greg Heinrich and Pavlo Molchanov and Jan Kautz and Bryan Catanzaro and Andrew Tao},
      year={2025},
      eprint={2502.16025},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2502.16025},
}
```

### PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation

#### ArXiv Reference:
```bibtex
@misc{ranzinger2024phisdistributionbalancinglabelfree,
      title={PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation},
      author={Mike Ranzinger and Jon Barker and Greg Heinrich and Pavlo Molchanov and Bryan Catanzaro and Andrew Tao},
      year={2024},
      eprint={2410.01680},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.01680},
}
```

### AM-RADIO: Agglomerative Vision Foundation Model - Reduce All Domains Into One

#### CVPR 2024 Reference:
```bibtex
@InProceedings{Ranzinger_2024_CVPR,
    author    = {Ranzinger, Mike and Heinrich, Greg and Kautz, Jan and Molchanov, Pavlo},
    title     = {AM-RADIO: Agglomerative Vision Foundation Model Reduce All Domains Into One},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
    pages     = {12490-12500}
}
```

#### ArXiv Reference:
```bibtex
@misc{ranzinger2023amradio,
      title={AM-RADIO: Agglomerative Model -- Reduce All Domains Into One},
      author={Mike Ranzinger and Greg Heinrich and Jan Kautz and Pavlo Molchanov},
      year={2023},
      eprint={2312.06709},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

## Licenses

Copyright © 2024, NVIDIA Corporation. All rights reserved.

This work is made available under the NVIDIA Source Code License-NC. Click [here](LICENSE) to view a copy of this license.
