"""MRL Eye Dataset loading, subject-wise splitting and preprocessing.

MRL filename format:  s0001_00001_0_0_0_0_0_01.png
  subjectID_imageID_gender_glasses_eyeState_reflections_lighting_sensorID
Field index 4 (eyeState): 0 = closed, 1 = open.
"""
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
CLASS_NAMES = ["closed", "open"]
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def parse_label(filename):
    parts = os.path.splitext(filename)[0].split("_")
    if len(parts) < 5 or parts[4] not in ("0", "1"):
        return None
    return int(parts[4])


def scan_dataset(root):
    samples = []  # (path, label, subject)
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(IMG_EXT):
                continue
            label = parse_label(f)
            if label is None:
                continue
            samples.append((os.path.join(dirpath, f), label, f.split("_")[0]))
    if not samples:
        raise FileNotFoundError(
            f"No MRL-style images found under '{root}'. Expected filenames like "
            "s0001_00001_0_0_0_0_0_01.png"
        )
    return samples


def split_by_subject(samples, val_frac=0.15, test_frac=0.15, seed=42):
    """Split by subject so the same person never appears in train and test."""
    subjects = sorted({s[2] for s in samples})
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    test_s = set(subjects[:n_test])
    val_s = set(subjects[n_test:n_test + n_val])
    train, val, test = [], [], []
    for s in samples:
        (test if s[2] in test_s else val if s[2] in val_s else train).append(s)
    return train, val, test


def preprocess(gray, size=64):
    """Shared by training and the webcam script: CLAHE -> resize -> [-1, 1]."""
    gray = _CLAHE.apply(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return (gray.astype(np.float32) / 255.0 - 0.5) / 0.5


def augment(gray):
    h, w = gray.shape
    if random.random() < 0.5:
        gray = cv2.flip(gray, 1)
    angle = random.uniform(-10, 10)
    scale = random.uniform(0.9, 1.1)
    tx, ty = random.uniform(-0.06, 0.06) * w, random.uniform(-0.06, 0.06) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    gray = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    alpha, beta = random.uniform(0.7, 1.3), random.uniform(-25, 25)
    return np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


class EyeDataset(Dataset):
    def __init__(self, samples, img_size=64, train=False):
        self.samples, self.img_size, self.train = samples, img_size, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label, _ = self.samples[i]
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise IOError(f"Could not read image: {path}")
        if self.train:
            gray = augment(gray)
        x = torch.from_numpy(preprocess(gray, self.img_size)).unsqueeze(0)
        return x, torch.tensor(float(label))
