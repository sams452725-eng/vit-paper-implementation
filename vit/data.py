"""CIFAR-10/100 data pipeline with RandAugment and Mixup/CutMix."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CIFAR_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


def build_transforms(dataset: str, randaugment: bool) -> tuple[transforms.Compose, transforms.Compose]:
    mean, std = CIFAR_STATS[dataset]
    train_tf: list = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if randaugment:
        train_tf.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_tf += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    test_tf = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(train_tf), transforms.Compose(test_tf)


def build_loaders(dataset: str, root: str, batch_size: int, workers: int, randaugment: bool) -> tuple[DataLoader, DataLoader, int]:
    train_tf, test_tf = build_transforms(dataset, randaugment)
    cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
    train_ds = cls(root, train=True, download=True, transform=train_tf)
    test_ds = cls(root, train=False, download=True, transform=test_tf)
    num_classes = 10 if dataset == "cifar10" else 100
    train_dl = DataLoader(train_ds, batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
    test_dl = DataLoader(test_ds, batch_size * 2, shuffle=False, num_workers=workers, pin_memory=True)
    return train_dl, test_dl, num_classes


def mixup_cutmix(
    x: torch.Tensor, y: torch.Tensor, alpha: float = 0.8, cutmix_prob: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Return mixed inputs, the two target vectors and the mixing coefficient."""
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(x.size(0), device=x.device)
    if np.random.rand() < cutmix_prob:
        _, _, h, w = x.shape
        cut = np.sqrt(1.0 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = np.random.randint(h), np.random.randint(w)
        y1, y2 = np.clip(cy - ch // 2, 0, h), np.clip(cy + ch // 2, 0, h)
        x1, x2 = np.clip(cx - cw // 2, 0, w), np.clip(cx + cw // 2, 0, w)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
        lam = 1 - ((y2 - y1) * (x2 - x1) / (h * w))
    else:
        x = lam * x + (1 - lam) * x[index]
    return x, y, y[index], lam
