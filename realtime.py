"""Real-time drowsiness detection from a webcam.

Pipeline: MediaPipe FaceMesh -> eye crops -> CBAM-CNN -> alarm if eyes stay closed.
Run:  python realtime.py --weights outputs/best_cbam.pt      (press Q to quit)
"""
import argparse
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch

from dataset import preprocess
from model import DrowsyNet

# FaceMesh landmark indices around each eye
LEFT_EYE = [33, 133, 160, 159, 158, 144, 145, 153]
RIGHT_EYE = [362, 263, 387, 386, 385, 373, 374, 380]


def beep():
    try:
        import winsound
        winsound.Beep(1800, 400)
    except Exception:
        print("\a", end="", flush=True)


def eye_crop(gray, landmarks, idx, w, h):
    pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in idx])
    cx, cy = pts.mean(axis=0)
    half = max(pts[:, 0].max() - pts[:, 0].min(), 8) * 0.75
    x1, x2 = int(max(cx - half, 0)), int(min(cx + half, w))
    y1, y2 = int(max(cy - half, 0)), int(min(cy + half, h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None, (x1, y1, x2, y2)
    return gray[y1:y2, x1:x2], (x1, y1, x2, y2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="outputs/best_cbam.pt")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--closed-secs", type=float, default=1.5,
                   help="Eyes closed this long (seconds) triggers the alarm")
    p.add_argument("--threshold", type=float, default=0.5, help="P(open) below this = closed")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.weights, map_location=device)
    model = DrowsyNet(use_cbam=ck["use_cbam"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    size = ck["img_size"]

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}. Try --camera 1")

    closed_since, last_beep = None, 0.0
    window = deque()  # (time, is_closed) for PERCLOS over the last 30 s

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.time()
        status, color = "NO FACE", (160, 160, 160)

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            crops, boxes = [], []
            for idx in (LEFT_EYE, RIGHT_EYE):
                crop, box = eye_crop(gray, lm, idx, w, h)
                boxes.append(box)
                if crop is not None:
                    crops.append(preprocess(crop, size))
            if crops:
                x = torch.from_numpy(np.stack(crops)).unsqueeze(1).to(device)
                with torch.no_grad():
                    p_open = torch.sigmoid(model(x)).mean().item()
                closed = p_open < args.threshold
                window.append((now, closed))
                if closed:
                    closed_since = closed_since or now
                else:
                    closed_since = None
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0, 0, 255) if closed else (0, 200, 0), 2)
                status = f"EYES {'CLOSED' if closed else 'OPEN'}  (P(open)={p_open:.2f})"
                color = (0, 0, 255) if closed else (0, 200, 0)

                if closed_since and now - closed_since >= args.closed_secs:
                    cv2.putText(frame, "DROWSINESS ALERT!", (20, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4)
                    if now - last_beep > 0.8:
                        threading.Thread(target=beep, daemon=True).start()
                        last_beep = now
        else:
            closed_since = None

        while window and now - window[0][0] > 30:
            window.popleft()
        perclos = (sum(c for _, c in window) / len(window) * 100) if window else 0.0

        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"PERCLOS (30s): {perclos:.0f}%", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Driver Drowsiness Detection (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
