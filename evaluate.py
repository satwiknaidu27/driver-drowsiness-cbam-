"""Re-evaluate a saved checkpoint on the held-out test subjects.

Example:  python evaluate.py --data data/mrlEyes_2018_01 --weights outputs/best_cbam.pt
"""
import argparse

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from dataset import CLASS_NAMES, EyeDataset, scan_dataset, split_by_subject
from model import DrowsyNet
from train import predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--weights", default="outputs/best_cbam.pt")
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.weights, map_location=device)
    model = DrowsyNet(use_cbam=ck["use_cbam"]).to(device)
    model.load_state_dict(ck["model"])

    _, _, test_s = split_by_subject(scan_dataset(args.data), seed=ck["seed"])
    dl = DataLoader(EyeDataset(test_s, ck["img_size"]), batch_size=args.batch)
    probs, y = predict(model, dl, device)
    pred = (probs > 0.5).astype(int)
    print(classification_report(y.astype(int), pred, target_names=CLASS_NAMES, digits=4))
    print(confusion_matrix(y.astype(int), pred))


if __name__ == "__main__":
    main()
