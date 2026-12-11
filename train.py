"""Train ViT on CIFAR-10/100.

Example:
    python train.py --model vit_tiny --dataset cifar10 --epochs 200 --amp --randaugment --mixup
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from vit.data import build_loaders, mixup_cutmix
from vit.model import MODEL_REGISTRY
from vit.scheduler import cosine_with_warmup
from vit.utils import AverageMeter, accuracy, count_parameters, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ViT CIFAR training")
    p.add_argument("--model", default="vit_tiny", choices=list(MODEL_REGISTRY))
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--data-root", default="./data")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--randaugment", action="store_true")
    p.add_argument("--mixup", action="store_true", help="enable Mixup/CutMix")
    p.add_argument("--amp", action="store_true", help="mixed precision training")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="./runs/exp")
    p.add_argument("--resume", default="")
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, args) -> tuple[float, float]:
    model.train()
    loss_m, acc_m = AverageMeter(), AverageMeter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=args.amp):
            if args.mixup:
                x, ya, yb, lam = mixup_cutmix(x, y)
                logits = model(x)
                loss = lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)
            else:
                logits = model(x)
                loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        loss_m.update(loss.item(), x.size(0))
        acc_m.update(accuracy(logits, y)[0], x.size(0))
    return loss_m.avg, acc_m.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, float, float]:
    model.eval()
    loss_m, top1_m, top5_m = AverageMeter(), AverageMeter(), AverageMeter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        top1, top5 = accuracy(logits, y, topk=(1, 5))
        loss_m.update(criterion(logits, y).item(), x.size(0))
        top1_m.update(top1, x.size(0))
        top5_m.update(top5, x.size(0))
    return loss_m.avg, top1_m.avg, top5_m.avg


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_dl, test_dl, num_classes = build_loaders(args.dataset, args.data_root, args.batch_size, args.workers, args.randaugment)
    model = MODEL_REGISTRY[args.model](num_classes=num_classes, drop_path_rate=args.drop_path).to(device)
    print(f"[{args.model}] params: {count_parameters(model) / 1e6:.2f}M")

    # No weight decay on bias / LayerNorm / pos_embed / cls_token
    decay, no_decay = [], []
    for name, prm in model.named_parameters():
        (no_decay if prm.ndim <= 1 or name in {"pos_embed", "cls_token"} else decay).append(prm)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr
    )
    steps_per_epoch = len(train_dl)
    scheduler = cosine_with_warmup(optimizer, args.warmup_epochs * steps_per_epoch, args.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    writer = SummaryWriter(out / "tb")

    start_epoch, best = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best = ckpt["epoch"] + 1, ckpt["best"]

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_dl, criterion, optimizer, scheduler, scaler, device, args)
        va_loss, top1, top5 = evaluate(model, test_dl, criterion, device)
        writer.add_scalars("loss", {"train": tr_loss, "val": va_loss}, epoch)
        writer.add_scalars("acc", {"train": tr_acc, "val_top1": top1, "val_top5": top5}, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best": max(best, top1),
            "args": vars(args),
        }
        torch.save(state, out / "last.pt")
        if top1 > best:
            best = top1
            torch.save(state, out / "best.pt")
        print(f"ep {epoch:03d} | train {tr_loss:.3f}/{tr_acc:.2f}% | val {va_loss:.3f} top1 {top1:.2f}% top5 {top5:.2f}% | best {best:.2f}% | {time.time() - t0:.0f}s")
    writer.close()


if __name__ == "__main__":
    main()
