"""Train the CBAM-CNN on the MRL Eye Dataset.

Example:  python train.py --data data/mrlEyes_2018_01 --epochs 15
"""
import argparse
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CLASS_NAMES, EyeDataset, scan_dataset, split_by_subject
from model import DrowsyNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.sigmoid(model(x.to(device))).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def plot_history(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Folder containing MRL eye images")
    p.add_argument("--out", default="outputs")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-cbam", action="store_true", help="Baseline CNN without attention (ablation)")
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    samples = scan_dataset(args.data)
    train_s, val_s, test_s = split_by_subject(samples, seed=args.seed)
    print(f"Images: total={len(samples)} train={len(train_s)} val={len(val_s)} test={len(test_s)}")

    mk = lambda s, tr: DataLoader(EyeDataset(s, args.img_size, tr), batch_size=args.batch,
                                  shuffle=tr, num_workers=args.workers,
                                  pin_memory=device.type == "cuda")
    train_dl, val_dl, test_dl = mk(train_s, True), mk(val_s, False), mk(test_s, False)

    model = DrowsyNet(use_cbam=not args.no_cbam).to(device)
    tag = "baseline" if args.no_cbam else "cbam"
    print(f"Model: {tag} | parameters: {sum(p.numel() for p in model.parameters()):,}")

    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc"]}
    best_acc, best_path = 0.0, os.path.join(args.out, f"best_{tag}.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        tl, tc, n = 0.0, 0, 0
        t0 = time.time()
        for x, y in tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += ((logits > 0).float() == y).sum().item()
            n += len(y)
        sched.step()

        vp, vy = predict(model, val_dl, device)
        vl = nn.functional.binary_cross_entropy(torch.tensor(vp), torch.tensor(vy)).item()
        va = float(((vp > 0.5) == vy).mean())
        for k, v in zip(hist, [tl / n, vl, tc / n, va]):
            hist[k].append(v)
        print(f"Epoch {epoch:02d} | train loss {tl/n:.4f} acc {tc/n:.4f} | "
              f"val loss {vl:.4f} acc {va:.4f} | {time.time()-t0:.0f}s")

        if va > best_acc:
            best_acc = va
            torch.save({"model": model.state_dict(), "img_size": args.img_size,
                        "use_cbam": not args.no_cbam, "seed": args.seed,
                        "val_acc": va}, best_path)

    # ---- final test evaluation with the best checkpoint ----
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    tp, ty = predict(model, test_dl, device)
    pred = (tp > 0.5).astype(int)
    cm = confusion_matrix(ty.astype(int), pred)
    report = classification_report(ty.astype(int), pred, target_names=CLASS_NAMES, digits=4)
    print("\n=== TEST RESULTS (unseen subjects) ===")
    print(report)
    print("Confusion matrix:\n", cm)

    plot_history(hist, os.path.join(args.out, f"curves_{tag}.png"))
    plot_confusion(cm, os.path.join(args.out, f"confusion_{tag}.png"))
    with open(os.path.join(args.out, f"results_{tag}.json"), "w") as f:
        json.dump({"history": hist, "best_val_acc": best_acc,
                   "test_accuracy": float((pred == ty.astype(int)).mean()),
                   "report": report}, f, indent=2)
    print(f"\nSaved model + plots to '{args.out}/'")


if __name__ == "__main__":
    main()
