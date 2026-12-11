"""Visualise attention rollout of a trained ViT on CIFAR test images."""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from vit.attention_rollout import attention_rollout
from vit.data import CIFAR_STATS, build_loaders
from vit.model import MODEL_REGISTRY


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", default="attention.png")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    targs = ckpt["args"]
    _, test_dl, num_classes = build_loaders(targs["dataset"], args.data_root, args.n, 0, False)
    model = MODEL_REGISTRY[targs["model"]](num_classes=num_classes)
    model.load_state_dict(ckpt["model"])

    x, _ = next(iter(test_dl))
    attns = model.get_attention_maps(x)
    mask = attention_rollout(attns, discard_ratio=0.9)
    g = model.patch_embed.grid_size
    mask = F.interpolate(mask.view(-1, 1, g, g), size=x.shape[-2:], mode="bilinear", align_corners=False)

    mean, std = (torch.tensor(s).view(1, 3, 1, 1) for s in CIFAR_STATS[targs["dataset"]])
    imgs = (x * std + mean).clamp(0, 1)
    fig, axes = plt.subplots(2, args.n, figsize=(2 * args.n, 4))
    for i in range(args.n):
        axes[0, i].imshow(imgs[i].permute(1, 2, 0))
        axes[1, i].imshow(imgs[i].permute(1, 2, 0))
        axes[1, i].imshow(mask[i, 0], cmap="jet", alpha=0.5)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
