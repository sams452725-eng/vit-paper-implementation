"""Evaluate a trained checkpoint and print a per-class report."""
from __future__ import annotations

import argparse

import torch
from sklearn.metrics import classification_report, confusion_matrix

from vit.data import build_loaders
from vit.model import MODEL_REGISTRY


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    train_args = ckpt["args"]
    _, test_dl, num_classes = build_loaders(train_args["dataset"], args.data_root, args.batch_size, 2, False)
    model = MODEL_REGISTRY[train_args["model"]](num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_dl:
            preds.append(model(x.to(device)).argmax(1).cpu())
            targets.append(y)
    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    print(classification_report(y_true, y_pred, digits=4))
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
