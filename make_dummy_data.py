"""Generate a tiny FAKE dataset in MRL filename format, only to test that the
pipeline runs end-to-end before you download the real MRL Eye Dataset.
Accuracy on this data is meaningless."""
import os
import random

import cv2
import numpy as np

out = "dummy_data"
os.makedirs(out, exist_ok=True)
for subj in range(1, 9):
    for i in range(1, 121):
        state = random.randint(0, 1)  # 0 closed, 1 open
        img = np.full((80, 80), random.randint(60, 140), np.uint8)
        if state:
            cv2.ellipse(img, (40, 40), (28, 14), 0, 0, 360, 220, -1)
            cv2.circle(img, (40, 40), 9, 20, -1)
        else:
            cv2.line(img, (12, 40), (68, 40), 15, 3)
        img = cv2.add(img, np.random.randint(0, 25, img.shape, dtype=np.uint8))
        cv2.imwrite(f"{out}/s{subj:04d}_{i:05d}_0_0_{state}_0_0_01.png", img)
print(f"Wrote fake images to ./{out}")
