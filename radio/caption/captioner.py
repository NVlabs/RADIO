# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""`RADIOCaptioner`: the caption decoder's tasks on RADIO backbone tokens.

- `encode(images)` runs the backbone once for all images. Per image it keeps the patch tokens (in fp32) and the
  decoder memory's cross-attention K/V, so any number of prompts share one backbone pass. The memory is the patch
  tokens; for a decoder trained with `memory_registers`, the backbone's register tokens come first, as evfm builds
  it (Student._caption_memory).
- Images are not resized: the decoder sees the input image, so its sides must be multiples of the patch size.
- On CUDA the backbone and the decoder run under bf16 autocast, as in training and evaluation; on other devices,
  without autocast.
- `run(context, task, ...)` decodes one prompt on one encoded image; `forward(images, task, ...)` encodes, then runs
  the task on every image. Coordinates are pixels of the input image; the decoder's unit coordinates are
  pixels / max(H, W), on both axes.
- `segment=True` adds box-prompted masks: the `sam` adaptor's features of the same backbone tokens, decoded by SAM's
  mask decoder in its parameters' dtype (fp32 by default).
- The parameters may be cast, e.g. `cap.to(torch.bfloat16)`: each part casts its inputs to its own parameters' dtype,
  and the results keep their types.
"""
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from . import parsers, tasks
from ..sam import RADIOSamDecoder
from .decoder import DEFAULT_MAX_LEN, CaptionDecoder
from .generation import greedy_decode
from .tokenizer import CaptionTokenizer

_XYXY = Tuple[float, float, float, float]

# The backbone keeps the register tokens it records on itself (`recorded_register_tokens`, on a NaViT or on a CPE ViT
# from `enable_navit`), so one `encode` at a time records them, also when several threads encode.
_RECORDING_REGISTERS = threading.Lock()

# Each task's keyword arguments: (required, optional).
_TASK_ARGS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    'caption': ((), ()),
    'ground': (('phrase',), ('kind',)),
    'region_caption': (('box',), ('kind',)),
    'detect': ((), ()),
    'detect_phrase': (('query',), ('kind',)),
    'keypoints': ((), ('query',)),
    'detect_keypoints': ((), ('query', 'dedup_oks')),
}


def _box_values(box) -> Tuple[float, ...]:
    """region_caption's `box` as 4 floats. Raises TypeError unless it is a sequence of numbers (a list, a tuple, a
    1-D tensor or array) and ValueError unless it holds 4 finite values. It may extend past the image or have
    x0 > x1."""
    try:
        values = None if isinstance(box, (str, bytes)) else list(box)
    except TypeError:  # not iterable: None, a number, a 0-d tensor
        values = None
    if values is None:
        raise TypeError(f'box must be a sequence of 4 numbers (x0, y0, x1, y1), got {type(box).__name__}.')
    if len(values) != 4:
        raise ValueError(f'box must have 4 values (x0, y0, x1, y1), got {len(values)}.')
    try:
        floats = [float(v) for v in values if not isinstance(v, (str, bytes))]
    except (TypeError, ValueError):  # e.g. None, or an element with several values
        floats = []
    if len(floats) != 4:
        raise TypeError(f'box must hold numbers, got {values}.')
    if not all(math.isfinite(v) for v in floats):
        raise ValueError(f'box values must be finite, got {floats}.')
    return tuple(floats)


@dataclass
class Box:
    """An xyxy box in pixels of the input image. Decoded boxes are not clipped to the image."""
    xyxy: _XYXY
    # with segment=True: (H, W) bool, on the image's device
    mask: Optional[Tensor] = field(default=None, compare=False, repr=False)


@dataclass
class Detection:
    """One `detect` item."""
    box: Box
    kind: Optional[str]  # one of tasks.KINDS; None when the item states no known kind
    phrase: str


@dataclass
class RegionCaption:
    text: str
    kind: Optional[str]  # the requested kind; for an untyped request, the kind the answer states (None if none)


@dataclass(eq=False)  # compared by identity: a tensor field has no single truth value
class Person:
    """One person's keypoints: a (19, 2) float32 CPU tensor of (x, y) pixels in `tasks.KEYPOINT_NAMES` order, NaN
    where absent."""
    points: Tensor
    # with segment=True: the (H, W) bool mask of `box`, on the image's device
    mask: Optional[Tensor] = field(default=None, repr=False)

    @property
    def box(self) -> Optional[_XYXY]:
        """The bounding box of the present points; None when no point is present."""
        present = self.points[~self.points.isnan().any(dim=1)]
        if present.shape[0] == 0:
            return None
        x0, y0 = present.min(dim=0).values.tolist()
        x1, y1 = present.max(dim=0).values.tolist()
        return (x0, y0, x1, y1)


def dedup_persons(persons: Sequence[Person], dedup_oks: Optional[float]) -> List[Person]:
    """`persons` in their order, without each person whose keypoint similarity (`tasks.keypoint_oks`) with an earlier
    kept person is at least `dedup_oks`: the decoder can list a person again after the others. None keeps them
    all."""
    if dedup_oks is None:
        return list(persons)
    kept: List[Person] = []
    for person in persons:
        if all(tasks.keypoint_oks(k.points, person.points) < dedup_oks for k in kept):
            kept.append(person)
    return kept


@dataclass(eq=False)  # compared by identity: a tensor field has no single truth value
class ImageContext:
    """One encoded image. Every prompt on the image reuses its memory and the memory K/V."""
    index: int                                                        # position in the `encode` input
    image_hw: Tuple[int, int]                                         # (H, W)
    memory: Tensor = field(repr=False)                                # (N, C) fp32 patch tokens, raster order
    # decoder.memory_kv of the decoder's memory: `memory`, after `registers` when the decoder reads them
    memory_kv: List[Tuple[Tensor, Tensor]] = field(repr=False)
    # The SAM image embedding, (1, sam_decoder.embed_dim, H / patch, W / patch) in the SAM decoder's dtype, computed by
    # the first segment=True run that has a box to segment.
    sam_features: Optional[Tensor] = field(default=None, repr=False)
    # For a decoder trained with `memory_registers`: the backbone's (R, C) fp32 register tokens, which come before
    # `memory` in the decoder's memory. None otherwise.
    registers: Optional[Tensor] = field(default=None, repr=False)


def check_backbone_tokens(radio: nn.Module) -> None:
    """Raise ValueError unless `radio` returns raw backbone tokens: the caption decoder was trained on them, so the
    model must have no feature normalizer."""
    if not isinstance(radio.feature_normalizer, nn.Identity):
        raise ValueError('The caption decoder reads raw backbone tokens, but this RADIO model normalizes its '
                         f'features ({type(radio.feature_normalizer).__name__}).')


def _autocast(device: torch.device):
    """The backbone and decoder autocast: bf16 on CUDA, as in training and evaluation; disabled on other devices."""
    if device.type == 'cuda':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def _mask_targets(task: str, result: Any) -> List[Tuple[Union[Box, Person], _XYXY]]:
    """The objects of a task result that get a mask, each with the pixel box that prompts it."""
    if task == 'ground':
        return [] if result is None else [(result, result.xyxy)]
    if task == 'detect':
        return [(d.box, d.box.xyxy) for d in result]
    if task == 'detect_phrase':
        return [(b, b.xyxy) for b in result]
    persons = ([] if result is None else [result]) if task == 'keypoints' else result
    return [(p, p.box) for p in persons if p.box is not None]


class RADIOCaptioner(nn.Module):
    """Captioning, grounding, detection and keypoints with the caption decoder, on one RADIO backbone pass.

    | task             | arguments                | result                                               |
    |------------------|--------------------------|------------------------------------------------------|
    | caption          |                          | str                                                  |
    | ground           | phrase, kind=None        | Optional[Box]; None when the answer has no box       |
    | region_caption   | box (pixels), kind=None  | RegionCaption                                        |
    | detect           |                          | List[Detection]                                      |
    | detect_phrase    | query, kind=None         | List[Box]; empty when nothing matches                |
    | keypoints        | query=None               | Optional[Person]; None when the answer has no person |
    | detect_keypoints | query=None, dedup_oks    | List[Person]                                         |

    - `kind` is one of `tasks.KINDS`, or None for an untyped prompt.
    - detect_keypoints drops a person whose keypoint similarity (OKS, `tasks.keypoint_oks`) with an earlier kept
      person is at least `dedup_oks` (default `tasks.DEDUP_OKS`; a number in (0, 1], or None to keep every person):
      the decoder can list people again after the others. The earlier person is the one kept.
    - Phrases and queries are stripped. Keypoint queries also lose `(`, `)` and the control characters, and
      detect_phrase queries the item separator and the noise label, as in training. Ground phrases are kept as given.
    - The `box` of region_caption is 4 finite numbers. It may extend past the image or have x0 > x1: its coordinates
      are clamped to the bins, not reordered.
    - The options after `task` are keyword-only. `max_new_tokens` defaults to `tasks.MAX_NEW_TOKENS[task]`.
      Decoding also stops at the task's total length `decoder.config.max_len` (prompt and answer); a prompt that
      alone reaches it raises ValueError.
    - When the budget cuts a list answer, its complete items are kept and the cut one is dropped. A detect item
      whose box is complete keeps its cut phrase.
    - `segment=True` fills the `mask` of every returned Box and Person: an (H, W) bool mask on the image's device,
      from the SAM decoder prompted with the box. A person's box is the bounding box of its present points; a person
      without present points keeps `mask=None`. It needs `sam_adaptor` and `sam_decoder`, and a task that returns
      boxes. The SAM side runs without autocast, in its parameters' dtype (fp32 by default): the `sam` adaptor's
      feature head on the memory tokens, then the SAM decoder.
    - Module casts: after `cap.to(torch.bfloat16)` every task, `segment=True` included, runs with bf16 parameters on
      CPU and CUDA. The memory stays fp32 and the results keep their types; the K/V are bf16.
    - `nn.DataParallel` is not supported: it cannot gather the results, which are Python objects, so `forward` raises
      on a DataParallel replica. Run one captioner per device, and set `use_cuda_graph=False` when several threads
      decode at once (CUDA-graph captures from several threads conflict).

    radio: a RADIO model without a feature normalizer. Images are RGB in [0, 1], unless its preprocessor was made
        external. The constructor removes `sam_adaptor` from `radio.adaptors`, so that the backbone pass does not run
        it. The caption decoder was trained and evaluated with `pos_embed_mode='crop'`, which is how `radio_captioner`
        builds the backbone by default.
    decoder: a `CaptionDecoder` with `memory_dim == radio.embed_dim`. With `decoder.config.memory_registers`, the
        backbone must have register tokens and record them: a NaViT (C-RADIOv5-B), or a CPE ViT through
        `enable_navit` (C-RADIOv5-H). Each image's memory is then its register tokens (the rows of the final backbone
        output after its CLS tokens), then its patch tokens.
    tokenizer: the decoder's `CaptionTokenizer`.
    sam_adaptor: the `sam` teacher's adaptor; its `feat_mlp` maps backbone tokens to SAM ViT-H trunk features.
    sam_decoder: a `RADIOSamDecoder` for those features.
    use_cuda_graph: replay the single-token decoding step as a CUDA graph on CUDA (`generation.greedy_decode`).
    """

    def __init__(self, radio: nn.Module, decoder: CaptionDecoder, tokenizer: CaptionTokenizer,
                 sam_adaptor: Optional[nn.Module] = None, sam_decoder: Optional[RADIOSamDecoder] = None,
                 use_cuda_graph: bool = True):
        super().__init__()
        # Every check runs before `radio` changes.
        check_backbone_tokens(radio)
        if decoder.config.memory_dim != radio.embed_dim:
            raise ValueError(f'The decoder reads {decoder.config.memory_dim}-d memory tokens, but the backbone has '
                             f'{radio.embed_dim} channels.')
        if decoder.config.coord_bins != tasks.COORD_BINS:
            raise ValueError(f'The decoder uses {decoder.config.coord_bins} coordinate bins; the task formats have '
                             f'{tasks.COORD_BINS}.')
        backbone = getattr(radio, 'model', None)
        if decoder.config.memory_registers and not (hasattr(backbone, 'record_register_tokens')
                                                    and getattr(backbone, 'num_register_tokens', 0) > 0):
            raise ValueError('The decoder was trained with memory_registers (its memory: the backbone\'s register '
                             'tokens, then the patch tokens), which needs a backbone that has register tokens and '
                             'records them (a NaViT, or a CPE ViT through enable_navit); this backbone is a '
                             f'{type(backbone).__name__} without recorded register tokens.')
        if (sam_adaptor is None) != (sam_decoder is None):
            raise ValueError('Segmentation needs both sam_adaptor and sam_decoder.')
        # The feature head's dtype. Buffers follow `.to(dtype=...)`.
        param = None if sam_adaptor is None else next(sam_adaptor.feat_mlp.parameters())
        for name, adaptor in list(radio.adaptors.items()):
            if adaptor is sam_adaptor:
                del radio.adaptors[name]
        self.radio = radio
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.sam_adaptor = sam_adaptor
        self.sam_decoder = sam_decoder
        self.use_cuda_graph = use_cuda_graph
        if param is not None:
            self.register_buffer('_sam_dtype_anchor', torch.empty((), dtype=param.dtype, device=param.device),
                                 persistent=False)

    @torch.no_grad()
    def encode(self, images: Union[Tensor, Sequence[Tensor]]) -> List[ImageContext]:
        """One backbone pass over `images`, a (B, 3, H, W) tensor or a list of (3, H, W) tensors of any sizes; one
        context per image, in input order.

        A list runs as one packed sequence where RADIO supports it (CUDA, flash-attn), otherwise image by image.
        """
        sizes = self._image_sizes(images)
        check_backbone_tokens(self.radio)
        batch = images if torch.is_tensor(images) else list(images)
        device = batch.device if torch.is_tensor(batch) else batch[0].device
        out, registers = self._backbone_pass(batch, device)
        features = (out['backbone'] if isinstance(out, dict) else out).features
        contexts = []
        for index, (image_hw, tokens) in enumerate(zip(sizes, features)):
            memory = tokens.float()
            image_registers = None if registers is None else registers[index].float()
            decoder_memory = memory if image_registers is None else torch.cat([image_registers, memory])
            with _autocast(memory.device):
                memory_kv = self.decoder.memory_kv(decoder_memory[None])
            contexts.append(ImageContext(index, image_hw, memory, memory_kv, registers=image_registers))
        return contexts

    def _backbone_pass(self, batch, device: torch.device) -> Tuple[Any, Optional[Tensor]]:
        """`self.radio(batch)` under the backbone autocast, and for a decoder trained with `memory_registers` the
        register tokens the backbone recorded during the pass, (num_images, R, C) in input order (else None)."""
        if not self.decoder.config.memory_registers:
            with _autocast(device):
                return self.radio(batch), None
        backbone = self.radio.model
        with _RECORDING_REGISTERS:
            backbone.record_register_tokens, backbone.recorded_register_tokens = True, None
            try:
                with _autocast(device):
                    out = self.radio(batch)
                registers = backbone.recorded_register_tokens
            finally:
                backbone.record_register_tokens, backbone.recorded_register_tokens = False, None
        num_images = batch.shape[0] if torch.is_tensor(batch) else len(batch)
        if registers is None or registers.shape[0] != num_images:
            raise RuntimeError(f'The backbone recorded register tokens for '
                               f'{0 if registers is None else registers.shape[0]} of {num_images} images.')
        return out, registers

    def _image_sizes(self, images) -> List[Tuple[int, int]]:
        """(H, W) per image. Raises unless every image is RGB with sides that are positive multiples of the patch
        size."""
        if torch.is_tensor(images) and images.ndim == 4:
            shapes = [tuple(images.shape[1:])] * images.shape[0]
        elif isinstance(images, (list, tuple)) and all(torch.is_tensor(img) and img.ndim == 3 for img in images):
            shapes = [tuple(img.shape) for img in images]
        else:
            raise TypeError('images must be a (B, 3, H, W) tensor or a list of (3, H, W) tensors.')
        if not shapes:
            raise ValueError('images holds no image.')
        p = self.radio.patch_size
        for i, (c, H, W) in enumerate(shapes):
            if c != 3:
                raise ValueError(f'Image {i} has {c} channels; RADIO takes RGB images.')
            if H == 0 or W == 0 or H % p or W % p:
                raise ValueError(f'Image {i} is {H}x{W}: both sides must be positive multiples of the patch size, '
                                 f'{p}. The captioner does not resize.')
        return [(H, W) for _, H, W in shapes]

    @torch.no_grad()
    def run(self, context: ImageContext, task: str, *, segment: bool = False, max_new_tokens: Optional[int] = None,
            **task_args) -> Any:
        """Decodes one task on an encoded image. See the class docstring for the tasks, arguments and results."""
        if not isinstance(context, ImageContext):
            raise TypeError(f'run takes an ImageContext from encode(), got {type(context).__name__}.')
        budget = self._check_request(task, segment, max_new_tokens, task_args)
        return self._run(context, task, self._prompt(task, task_args, context.image_hw), budget, task_args, segment)

    @torch.no_grad()
    def forward(self, images: Union[Tensor, Sequence[Tensor]], task: str, *, segment: bool = False,
                max_new_tokens: Optional[int] = None, **task_args) -> List[Any]:
        """`run` on every image of one `encode(images)` pass: one result per image, in input order. The images and
        the task arguments are checked before the backbone runs."""
        if getattr(self, '_is_replica', False):  # set by nn.Module._replicate_for_data_parallel
            raise RuntimeError('RADIOCaptioner does not run under nn.DataParallel, which cannot gather its results '
                               '(Python objects). Run one captioner per device, and set use_cuda_graph=False when '
                               'several threads decode at once.')
        sizes = self._image_sizes(images)
        budget = self._check_request(task, segment, max_new_tokens, task_args)
        prompts = [self._prompt(task, task_args, image_hw) for image_hw in sizes]
        return [self._run(context, task, prompt, budget, task_args, segment)
                for context, prompt in zip(self.encode(images), prompts)]

    def _check_request(self, task: str, segment: bool, max_new_tokens: Optional[int],
                       task_args: Dict[str, Any]) -> int:
        """Checks the task, its arguments and `segment`; returns the token budget."""
        if task not in _TASK_ARGS:
            raise ValueError(f'Unknown task {task!r}; expected one of {tasks.TASKS}.')
        required, optional = _TASK_ARGS[task]
        missing = [name for name in required if name not in task_args]
        if missing:
            raise TypeError(f'{task} needs the arguments {missing}.')
        unexpected = sorted(set(task_args) - set(required) - set(optional))
        if unexpected:
            raise TypeError(f'{task} does not take {unexpected} (it takes {list(required + optional) or "none"}).')
        tasks.check_kind(task_args.get('kind'))
        dedup = task_args.get('dedup_oks')
        if dedup is not None and (isinstance(dedup, bool) or not isinstance(dedup, (int, float))
                                  or not 0 < dedup <= 1):
            raise ValueError(f'dedup_oks must be a number in (0, 1], or None; got {dedup!r}.')
        if segment:
            if task in ('caption', 'region_caption'):
                raise ValueError(f'segment=True needs a task that returns boxes; {task} returns none.')
            if self.sam_decoder is None:
                raise ValueError('segment=True needs the SAM decoder (sam_adaptor and sam_decoder; '
                                 'radio_captioner(..., segmentation=True) loads them).')
        budget = tasks.MAX_NEW_TOKENS[task] if max_new_tokens is None else int(max_new_tokens)
        if budget < 1:
            raise ValueError(f'max_new_tokens must be at least 1, got {max_new_tokens}.')
        return budget

    def _run(self, context: ImageContext, task: str, prompt: List[int], budget: int, args: Dict[str, Any],
             segment: bool) -> Any:
        limit = min(self._max_len(task), len(prompt) + budget)
        with _autocast(context.memory.device):
            ids = greedy_decode(self.decoder, context.memory_kv, prompt, budget, limit=limit,
                                eos_id=self.tokenizer.eos_id, use_cuda_graph=self.use_cuda_graph)
        result = self._parse(task, ids, context.image_hw, args.get('kind'))
        if task == 'detect_keypoints':
            result = dedup_persons(result, args.get('dedup_oks', tasks.DEDUP_OKS))
        if segment:
            self._segment(context, _mask_targets(task, result))
        return result

    def _segment(self, context: ImageContext, targets: List[Tuple[Union[Box, Person], _XYXY]]) -> None:
        """Sets each target's `mask` from its box, with the SAM decoder on the image's embedding."""
        if not targets:
            return
        boxes = torch.tensor([xyxy for _, xyxy in targets], dtype=torch.float32)
        masks, _ = self.sam_decoder.predict(self._sam_embedding(context), boxes, context.image_hw)
        for (target, _), mask in zip(targets, masks):
            target.mask = mask

    def _sam_embedding(self, context: ImageContext) -> Tensor:
        """`context.sam_features`, computed on first use: the `sam` adaptor's feature head on the memory tokens, in
        the head's dtype without autocast, as an NCHW map on the patch grid, through `sam_decoder.embed`."""
        if context.sam_features is None:
            p = self.radio.patch_size
            h, w = context.image_hw[0] // p, context.image_hw[1] // p
            tokens = context.memory[None].to(self._sam_dtype_anchor.dtype)
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                features = self.sam_adaptor.feat_mlp(tokens)
            context.sam_features = self.sam_decoder.embed(features.transpose(1, 2).reshape(1, -1, h, w))
        return context.sam_features

    def _max_len(self, task: str) -> int:
        """The task's total-length limit: prompt and answer."""
        key = tasks.TASK_MAX_LEN_KEY[task]
        return self.decoder.config.max_len.get(key, DEFAULT_MAX_LEN[key])

    def _prompt(self, task: str, args: Dict[str, Any], image_hw: Tuple[int, int]) -> List[int]:
        """The prompt ids. Raises ValueError when the prompt alone reaches the task's total-length limit."""
        tok, kind = self.tokenizer, args.get('kind')
        if task == 'caption':
            prompt = tasks.caption_prompt(tok)
        elif task == 'ground':
            prompt = tasks.ground_prompt(tok, args['phrase'], kind)
        elif task == 'region_caption':
            prompt = tasks.region_caption_prompt(tok, tasks.to_unit(_box_values(args['box']), image_hw), kind)
        elif task == 'detect':
            prompt = tasks.detect_prompt(tok)
        elif task == 'detect_phrase':
            prompt = tasks.detect_phrase_prompt(tok, args['query'], kind)
        elif task == 'keypoints':
            prompt = tasks.keypoints_prompt(tok, args.get('query'))
        else:
            prompt = tasks.detect_keypoints_prompt(tok, args.get('query'))
        max_len = self._max_len(task)
        if len(prompt) >= max_len:
            raise ValueError(f"The {task} prompt is {len(prompt)} tokens, at or over the task's total-length limit of "
                             f'{max_len} (decoder.config.max_len[{tasks.TASK_MAX_LEN_KEY[task]!r}]): no answer can be '
                             'generated.')
        return prompt

    def _parse(self, task: str, ids: List[int], image_hw: Tuple[int, int], kind: Optional[str]) -> Any:
        tok = self.tokenizer

        def box(unit) -> Box:
            return Box(tasks.to_pixels(unit, image_hw))

        if task == 'caption':
            return parsers.parse_text(ids, tok)
        if task == 'ground':
            unit = parsers.parse_box(ids, tok.digit_ids)
            return None if unit is None else box(unit)
        if task == 'region_caption':
            if kind is not None:  # a typed answer is the text alone
                return RegionCaption(parsers.parse_text(ids, tok), kind)
            answer_kind, text = parsers.parse_region_caption(ids, tok)
            return RegionCaption(text, answer_kind)
        if task == 'detect':
            return [Detection(box(unit), k, phrase) for unit, k, phrase in parsers.parse_detections(ids, tok)]
        if task == 'detect_phrase':
            return [box(unit) for unit in parsers.parse_boxes(ids, tok.digit_ids, tok.det_sep_id, tok.eos_id,
                                                              tok.det_noise_id)]
        scale = float(max(image_hw))
        persons = [Person(points * scale) for points in parsers.parse_points(ids, tok.digit_ids, tok.det_sep_id,
                                                                             tok.eos_id, tok.kpt_absent_id)]
        if task == 'keypoints':
            return persons[0] if persons else None
        return persons
