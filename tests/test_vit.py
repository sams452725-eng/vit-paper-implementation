import torch

from vit.attention_rollout import attention_rollout
from vit.layers import MultiHeadSelfAttention, PatchEmbedding, TransformerEncoderBlock
from vit.model import ViT, ViTConfig, vit_tiny_cifar


def test_patch_embedding_shape_and_count():
    pe = PatchEmbedding(img_size=32, patch_size=4, in_chans=3, embed_dim=64)
    out = pe(torch.randn(2, 3, 32, 32))
    assert pe.num_patches == 64
    assert out.shape == (2, 64, 64)


def test_attention_weights_sum_to_one():
    mhsa = MultiHeadSelfAttention(dim=48, num_heads=4)
    out, attn = mhsa(torch.randn(2, 17, 48), return_attn=True)
    assert out.shape == (2, 17, 48)
    assert attn.shape == (2, 4, 17, 17)
    torch.testing.assert_close(attn.sum(-1), torch.ones(2, 4, 17))


def test_encoder_block_preserves_shape():
    blk = TransformerEncoderBlock(dim=32, num_heads=2, drop_path=0.1)
    x = torch.randn(3, 10, 32)
    assert blk(x).shape == x.shape


def test_vit_forward_logits_shape():
    model = ViT(ViTConfig(embed_dim=64, depth=2, num_heads=2, num_classes=10))
    assert model(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_attention_maps_and_rollout():
    model = vit_tiny_cifar()
    attns = model.get_attention_maps(torch.randn(2, 3, 32, 32))
    assert len(attns) == model.cfg.depth
    mask = attention_rollout(attns)
    assert mask.shape == (2, 64)
    assert torch.all(mask <= 1.0 + 1e-6)
