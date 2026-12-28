"""NaViT's patch embedding flattens each patch as (c p1 p2): a conv patch embedding with the same weights, viewed as
(D, c, p, p), gives the same tokens, and the flatten equals ViTPatchGenerator's Im2Patches."""
import torch
import torch.nn.functional as F

from radio.vision_transformer_navit import NaViTPatchEmbed
from radio.vit_patch_generator import Im2Patches

P, D = 16, 40


@torch.no_grad()
def test_patch_embedding_matches_a_conv_with_the_same_weights():
    torch.manual_seed(0)
    pe = NaViTPatchEmbed(patch_size=P, in_channels=3, embed_dim=D)
    img = torch.randn(3, 4 * P, 3 * P)
    got, grids = pe([img])
    conv = F.conv2d(img[None], pe.proj.weight.view(D, 3, P, P), pe.proj.bias, stride=P)  # (1, D, 4, 3)
    assert list(grids) == [(4, 3)]
    assert torch.allclose(got, conv.flatten(2).transpose(1, 2)[0], atol=1e-4)
    batched, _ = pe(img[None])
    assert torch.allclose(batched[0], got, atol=1e-6)


@torch.no_grad()
def test_patch_flatten_matches_im2patches():
    torch.manual_seed(0)
    pe = NaViTPatchEmbed(patch_size=P, in_channels=3, embed_dim=D)
    img = torch.randn(2, 3, 2 * P, 5 * P)
    assert torch.equal(pe._rearrange(img), Im2Patches(P)(img))
