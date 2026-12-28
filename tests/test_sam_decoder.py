"""radio.sam: SAM ViT-H's neck, prompt encoder and mask decoder on RADIO `sam` adaptor features (CPU)."""
import copy
import inspect

import pytest
import torch
import torch.nn.functional as F

from radio.sam import SAM_VIT_H, RADIOSamDecoder, sam_decoder_state_from_meta

# Small dims for the numerical tests. The key-layout test builds the full ViT-H decoder (about 5M parameters).
TINY = dict(in_chans=24, embed_dim=32, mlp_dim=64, num_heads=4, depth=2, mask_in_chans=8, iou_head_depth=3,
            iou_head_hidden_dim=16)
# Every size differs from SAM ViT-H's, so a size read from the weights cannot pass as a default.
ODD = dict(in_chans=20, embed_dim=16, mlp_dim=24, num_heads=2, depth=1, mask_in_chans=12, iou_head_depth=2,
           iou_head_hidden_dim=8)
# xyxy boxes as fractions of (W, H, W, H): interior, whole image, partly outside, degenerate, reversed, small.
BOX_FRACS = [(0.1, 0.2, 0.6, 0.7), (0.0, 0.0, 1.0, 1.0), (-0.2, 0.5, 0.4, 1.3), (0.5, 0.1, 0.5, 0.9),
             (0.8, 0.7, 0.3, 0.2), (0.45, 0.45, 0.52, 0.55)]


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


def tiny_decoder(seed=2):
    """Random weights: default init plus noise, so that no LayerNorm affine stays at 1 / 0. With seed 2 the boxes
    of `pixel_boxes` pick different multimask outputs."""
    torch.manual_seed(seed)
    dec = RADIOSamDecoder(**TINY)
    for p in dec.parameters():
        p.add_(0.1 * torch.randn_like(p))
    return dec


def pixel_boxes(H, W):
    return torch.tensor([[x0 * W, y0 * H, x1 * W, y1 * H] for x0, y0, x1, y1 in BOX_FRACS], dtype=torch.float)


def built_dims(dec):
    """The constructor sizes of a built decoder, read back from its modules."""
    transformer, iou_head = dec.mask_decoder.transformer, dec.mask_decoder.iou_prediction_head
    return dict(in_chans=dec.neck[0].in_channels, embed_dim=dec.neck[0].out_channels, mlp_dim=transformer.mlp_dim,
                num_heads=transformer.num_heads, depth=transformer.depth,
                mask_in_chans=dec.prompt_encoder.mask_downscaling[3].out_channels,
                iou_head_depth=iou_head.num_layers, iou_head_hidden_dim=iou_head.layers[0].out_features)


def tiny_embedding(dec, H, W, seed=1):
    torch.manual_seed(seed)
    return dec.embed(torch.randn(1, TINY['in_chans'], H // 16, W // 16))


def reference_predict(dec, emb, box_px, image_hw, ps=16):
    """evfm's caption playground `_segment_fullres` (the `radio_full` path) from the image embedding on, for one
    box in pixels. The prompt encoder is retargeted to the image by setting its size attributes (on a copy); the
    mask with the best predicted IoU of the three multimask outputs is upsampled to the image and thresholded."""
    h, w = image_hw
    r, c = h // ps, w // ps
    pe = copy.deepcopy(dec.prompt_encoder)
    pe.input_image_size, pe.image_embedding_size = (r * ps, c * ps), (r, c)
    box = torch.tensor([box_px], dtype=torch.float)
    sparse, dense_p = pe(points=None, boxes=box, masks=None)
    image_pe = pe.pe_layer((r, c)).unsqueeze(0)
    low_res, iou = dec.mask_decoder(image_embeddings=emb, image_pe=image_pe, sparse_prompt_embeddings=sparse,
                                    dense_prompt_embeddings=dense_p, multimask_output=True)
    best = int(iou[0].argmax())
    m = F.interpolate(low_res[:, best:best + 1], (r * ps, c * ps), mode='bilinear', align_corners=False)
    m = F.pad(m, (0, w - c * ps, 0, h - r * ps))[0, 0]
    return m > 0.0, float(iou[0, best]), best


def meta_decoder_shapes():
    """Decoder-side keys and shapes of Meta's `sam_vit_h_4b8939.pth` (the key set of a strict `Sam` load), with
    `image_encoder.neck.` renamed `neck.`."""
    s = {}

    def param(name, weight, bias=None):
        s[f'{name}.weight'] = weight
        if bias is not None:
            s[f'{name}.bias'] = bias

    def attention(name, internal):
        for proj in ('q_proj', 'k_proj', 'v_proj'):
            param(f'{name}.{proj}', (internal, 256), (internal,))
        param(f'{name}.out_proj', (256, internal), (256,))

    def mlp(name, out_in):
        for j, (o, i) in enumerate(out_in):
            param(f'{name}.layers.{j}', (o, i), (o,))

    param('neck.0', (256, 1280, 1, 1))
    param('neck.1', (256,), (256,))
    param('neck.2', (256, 256, 3, 3))
    param('neck.3', (256,), (256,))
    s['prompt_encoder.pe_layer.positional_encoding_gaussian_matrix'] = (2, 128)
    for i in range(4):
        param(f'prompt_encoder.point_embeddings.{i}', (1, 256))
    param('prompt_encoder.not_a_point_embed', (1, 256))
    param('prompt_encoder.mask_downscaling.0', (4, 1, 2, 2), (4,))
    param('prompt_encoder.mask_downscaling.1', (4,), (4,))
    param('prompt_encoder.mask_downscaling.3', (16, 4, 2, 2), (16,))
    param('prompt_encoder.mask_downscaling.4', (16,), (16,))
    param('prompt_encoder.mask_downscaling.6', (256, 16, 1, 1), (256,))
    param('prompt_encoder.no_mask_embed', (1, 256))
    param('mask_decoder.iou_token', (1, 256))
    param('mask_decoder.mask_tokens', (4, 256))
    for i in range(2):
        layer = f'mask_decoder.transformer.layers.{i}'
        attention(f'{layer}.self_attn', 256)
        attention(f'{layer}.cross_attn_token_to_image', 128)
        attention(f'{layer}.cross_attn_image_to_token', 128)
        for n in range(1, 5):
            param(f'{layer}.norm{n}', (256,), (256,))
        param(f'{layer}.mlp.lin1', (2048, 256), (2048,))
        param(f'{layer}.mlp.lin2', (256, 2048), (256,))
    attention('mask_decoder.transformer.final_attn_token_to_image', 128)
    param('mask_decoder.transformer.norm_final_attn', (256,), (256,))
    param('mask_decoder.output_upscaling.0', (256, 64, 2, 2), (64,))
    param('mask_decoder.output_upscaling.1', (64,), (64,))
    param('mask_decoder.output_upscaling.3', (64, 32, 2, 2), (32,))
    for i in range(4):
        mlp(f'mask_decoder.output_hypernetworks_mlps.{i}', [(256, 256), (256, 256), (32, 256)])
    mlp('mask_decoder.iou_prediction_head', [(256, 256), (256, 256), (4, 256)])
    return s


def test_full_size_matches_meta_decoder_layout():
    dec = RADIOSamDecoder()
    assert {k: tuple(v.shape) for k, v in dec.state_dict().items()} == meta_decoder_shapes()
    assert sum(p.numel() for p in dec.parameters()) == 4_983_088
    assert [name for name, _ in dec.named_buffers()] == ['prompt_encoder.pe_layer.positional_encoding_gaussian_matrix']
    defaults = {n: p.default for n, p in inspect.signature(RADIOSamDecoder.__init__).parameters.items() if n != 'self'}
    assert defaults == SAM_VIT_H


@pytest.mark.parametrize('image_hw', [(64, 96), (112, 48)])
def test_predict_matches_playground_reference(image_hw):
    dec = tiny_decoder()
    emb = tiny_embedding(dec, *image_hw)
    boxes = pixel_boxes(*image_hw)
    masks, scores = dec.predict(emb, boxes, image_hw)
    picks = []
    for i, box in enumerate(boxes.tolist()):
        mask, score, best = reference_predict(dec, emb, box, image_hw)
        assert torch.equal(masks[i], mask)
        assert abs(scores[i].item() - score) <= 1e-6
        picks.append(best)
    assert len(set(picks)) > 1 and 0.0 < masks.float().mean().item() < 1.0  # the comparison is not vacuous
    assert dec.prompt_encoder.input_image_size == (1024, 1024)  # no attribute was retargeted
    assert dec.prompt_encoder.image_embedding_size == (64, 64)


def test_k_boxes_equal_per_box_calls():
    dec = tiny_decoder()
    emb = tiny_embedding(dec, 64, 96)
    boxes = pixel_boxes(64, 96)
    masks, scores = dec.predict(emb, boxes, (64, 96))
    for i in range(len(boxes)):
        mask_i, score_i = dec.predict(emb, boxes[i:i + 1], (64, 96))
        assert torch.equal(masks[i:i + 1], mask_i)
        torch.testing.assert_close(scores[i:i + 1], score_i, rtol=0, atol=1e-6)


def test_one_box_per_mask_decoder_call():
    dec = tiny_decoder()
    signature, sizes = inspect.signature(dec.mask_decoder.forward), []

    def record(module, args, kwargs):
        sizes.append(signature.bind(*args, **kwargs).arguments['sparse_prompt_embeddings'].shape[0])

    dec.mask_decoder.register_forward_pre_hook(record, with_kwargs=True)
    boxes = pixel_boxes(64, 96)
    dec.predict(tiny_embedding(dec, 64, 96), boxes, (64, 96))
    assert sizes == [1] * len(boxes)


def test_output_types_and_fp32_under_autocast():
    dec = tiny_decoder()
    feats = torch.randn(1, TINY['in_chans'], 4, 6)
    emb = dec.embed(feats)
    assert emb.shape == (1, TINY['embed_dim'], 4, 6) and emb.dtype == torch.float32
    assert torch.equal(emb, dec.neck(feats))
    boxes = pixel_boxes(64, 96)
    masks, scores = dec.predict(emb, boxes, (64, 96))
    assert masks.shape == (len(boxes), 64, 96) and masks.dtype == torch.bool
    assert scores.shape == (len(boxes),) and scores.dtype == torch.float32
    no_masks, no_scores = dec.predict(emb, torch.zeros(0, 4), (64, 96))
    assert no_masks.shape == (0, 64, 96) and no_masks.dtype == torch.bool and no_scores.shape == (0,)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert dec.neck[0](feats).dtype == torch.bfloat16  # autocast would otherwise run the convs in bf16
        emb_ac = dec.embed(feats)
        masks_ac, scores_ac = dec.predict(emb_ac, boxes, (64, 96))
    assert torch.equal(emb_ac, emb) and torch.equal(masks_ac, masks) and torch.equal(scores_ac, scores)


def test_threshold_is_strictly_positive():
    # Zero hypernetwork outputs give mask logits of exactly 0, which `> 0.0` leaves out of the mask.
    dec = tiny_decoder()
    for mlp in dec.mask_decoder.output_hypernetworks_mlps:
        mlp.layers[-1].weight.zero_()
        mlp.layers[-1].bias.zero_()
    masks, _ = dec.predict(tiny_embedding(dec, 64, 96), pixel_boxes(64, 96), (64, 96))
    assert RADIOSamDecoder.mask_threshold == 0.0 and not masks.any()


def test_state_from_meta_renames_the_neck_and_drops_the_trunk():
    own = tiny_decoder().state_dict()
    meta = {('image_encoder.' + k if k.startswith('neck.') else k): v for k, v in own.items()}
    assert 'image_encoder.neck.0.weight' in meta and 'mask_decoder.iou_token.weight' in meta
    trunk = {'image_encoder.patch_embed.proj.weight': torch.zeros(2, 3, 16, 16),
             'image_encoder.pos_embed': torch.zeros(1, 4, 4, 2),
             'image_encoder.blocks.0.attn.qkv.weight': torch.zeros(6, 2)}
    mapped = sam_decoder_state_from_meta({**meta, **trunk})
    assert mapped.keys() == own.keys()
    assert all(mapped[k] is own[k] for k in own)
    assert 'prompt_encoder.pe_layer.positional_encoding_gaussian_matrix' in mapped


def test_from_state_dict_loads_strictly():
    dec = tiny_decoder()
    state = {f'sam_decoder.{k}': v for k, v in dec.state_dict().items()}
    state['caption_decoder.lm_head.weight'] = torch.zeros(3, 2)  # other prefixes are ignored
    loaded = RADIOSamDecoder.from_state_dict(state)
    for k, v in dec.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
    unprefixed = RADIOSamDecoder.from_state_dict(dec.state_dict(), prefix='')
    assert unprefixed.state_dict().keys() == dec.state_dict().keys()
    missing = {k: v for k, v in state.items() if not k.endswith('positional_encoding_gaussian_matrix')}
    with pytest.raises(RuntimeError, match='positional_encoding_gaussian_matrix'):
        RADIOSamDecoder.from_state_dict(missing)
    with pytest.raises(RuntimeError, match='Unexpected'):
        RADIOSamDecoder.from_state_dict({**state, 'sam_decoder.neck.4.weight': torch.zeros(1)})


@pytest.mark.parametrize('dims', [SAM_VIT_H, TINY, ODD], ids=['vit_h', 'tiny', 'odd'])
def test_from_state_dict_infers_sizes(dims):
    state = {f'sam_decoder.{k}': v for k, v in RADIOSamDecoder(**dims).state_dict().items()}
    # No keyword arguments: every size but num_heads comes from the weights, and num_heads is the default 8.
    assert built_dims(RADIOSamDecoder.from_state_dict(state)) == {**dims, 'num_heads': 8}


def test_from_state_dict_keyword_overrides_win():
    dec = tiny_decoder()
    state = {f'sam_decoder.{k}': v for k, v in dec.state_dict().items()}
    loaded = RADIOSamDecoder.from_state_dict(state, num_heads=TINY['num_heads'])
    assert built_dims(loaded) == TINY
    emb, boxes = tiny_embedding(dec, 64, 96), pixel_boxes(64, 96)
    for got, expected in zip(loaded.predict(emb, boxes, (64, 96)), dec.predict(emb, boxes, (64, 96))):
        assert torch.equal(got, expected)
    with pytest.raises(RuntimeError, match='size mismatch'):  # an override that contradicts the weights
        RADIOSamDecoder.from_state_dict(state, mlp_dim=2 * TINY['mlp_dim'])


@pytest.mark.parametrize('image_hw', [(64, 100), (60, 96), (0, 96), (80, 96), (64, 112)])
def test_predict_rejects_sizes_off_the_grid(image_hw):
    dec = tiny_decoder()
    emb = tiny_embedding(dec, 64, 96)  # a 4 x 6 grid
    with pytest.raises(ValueError):
        dec.predict(emb, pixel_boxes(64, 96), image_hw)


def test_rejects_bad_feature_and_box_shapes():
    dec = tiny_decoder()
    with pytest.raises(ValueError):
        dec.embed(torch.randn(1, TINY['in_chans'] + 1, 4, 6))
    with pytest.raises(ValueError):
        dec.embed(torch.randn(TINY['in_chans'], 4, 6))
    emb = tiny_embedding(dec, 64, 96)
    for boxes in (torch.zeros(4), torch.zeros(2, 3)):
        with pytest.raises(ValueError):
            dec.predict(emb, boxes, (64, 96))
    with pytest.raises(ValueError):
        dec.predict(emb.expand(2, -1, -1, -1), pixel_boxes(64, 96), (64, 96))  # one image per call
