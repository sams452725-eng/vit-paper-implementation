"""Vision Transformer model and CIFAR-sized configurations."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from vit.layers import PatchEmbedding, TransformerEncoderBlock


@dataclass
class ViTConfig:
    img_size: int = 32
    patch_size: int = 4
    in_chans: int = 3
    num_classes: int = 10
    embed_dim: int = 192
    depth: int = 9
    num_heads: int = 3
    mlp_ratio: float = 2.0
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1


class ViT(nn.Module):
    """Vision Transformer: [CLS] + patch tokens + position embedding -> encoder -> MLP head."""

    def __init__(self, cfg: ViTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbedding(cfg.img_size, cfg.patch_size, cfg.in_chans, cfg.embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, cfg.embed_dim))
        self.pos_drop = nn.Dropout(cfg.drop_rate)
        dpr = [x.item() for x in torch.linspace(0, cfg.drop_path_rate, cfg.depth)]  # linear decay rule
        self.blocks = nn.ModuleList(
            TransformerEncoderBlock(
                cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, True, cfg.drop_rate, cfg.attn_drop_rate, dpr[i]
            )
            for i in range(cfg.depth)
        )
        self.norm = nn.LayerNorm(cfg.embed_dim, eps=1e-6)
        self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x)[:, 0])

    @torch.no_grad()
    def get_attention_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return a list (one per block) of attention tensors shaped (B, H, N+1, N+1)."""
        self.eval()
        self.forward(x)
        return [blk.attn.last_attn for blk in self.blocks if blk.attn.last_attn is not None]


def vit_tiny_cifar(num_classes: int = 10, **kwargs: float) -> ViT:
    return ViT(ViTConfig(num_classes=num_classes, embed_dim=192, depth=9, num_heads=3, mlp_ratio=2.0, **kwargs))


def vit_small_cifar(num_classes: int = 10, **kwargs: float) -> ViT:
    return ViT(ViTConfig(num_classes=num_classes, embed_dim=384, depth=7, num_heads=6, mlp_ratio=2.0, **kwargs))


MODEL_REGISTRY = {"vit_tiny": vit_tiny_cifar, "vit_small": vit_small_cifar}
