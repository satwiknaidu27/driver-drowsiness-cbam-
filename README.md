# Driver Drowsiness Detection: CBAM-Attention CNN on the MRL Eye Dataset

A lightweight CNN with **CBAM (Convolutional Block Attention Module)** that classifies eye state
(open / closed) from the **MRL Eye Dataset**, plus a real-time webcam demo that raises an alarm
when the driver's eyes stay closed.

**Pipeline:** webcam frame → MediaPipe FaceMesh → left/right eye crops → CBAM-CNN → open/closed →
alarm if eyes closed ≥ 1.5 s (PERCLOS shown on screen).

## Project structure
```
model.py            CBAM + DrowsyNet (use --no-cbam for the baseline)
dataset.py          MRL loading, subject-wise split, augmentation, preprocessing
train.py            training + test evaluation + plots
evaluate.py         re-evaluate a saved checkpoint
realtime.py         webcam demo with alarm
make_dummy_data.py  fake data to test the setup quickly
```

## Setup (VS Code, Windows/Mac/Linux)
1. Install **Python 3.10 – 3.12** and open this folder in VS Code (`File > Open Folder`).
2. Open a terminal (`Ctrl + ~`) and create a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:  .venv\Scripts\activate
   # Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
   For GPU training, install the CUDA build of PyTorch from https://pytorch.org first.
3. In VS Code press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.

## Dataset
Download the **MRL Eye Dataset** (http://mrl.cs.vsb.cz/eyedataset), unzip it, and place it at
`data/mrlEyes_2018_01/`. Filenames look like `s0001_00001_0_0_0_0_0_01.png`; the 5th field is the
eye state (0 = closed, 1 = open). Labels are read from the filenames automatically.

## Run
```bash
# 1) optional quick check that everything is installed (fake data, ~1 min)
python make_dummy_data.py
python train.py --data dummy_data --epochs 2 --workers 0

# 2) real training
python train.py --data data/mrlEyes_2018_01 --epochs 15

# 3) ablation baseline without attention (for comparison in your paper)
python train.py --data data/mrlEyes_2018_01 --epochs 15 --no-cbam

# 4) webcam demo (press Q to quit)
python realtime.py --weights outputs/best_cbam.pt
```
In VS Code you can also use **Run and Debug (Ctrl+Shift+D)**; launch configs are included.

Outputs in `outputs/`: `best_cbam.pt`, `curves_cbam.png`, `confusion_cbam.png`, `results_cbam.json`.

## Evaluation protocol
Splits are **by subject** (70/15/15), so a person never appears in both train and test. This avoids
the inflated accuracy you get from random image-level splits. Report precision, recall and F1 for the
`closed` class too, since missing closed eyes is the costly error.

## Notes and limitations
- MRL images are near-infrared eye crops, while webcams give RGB. CLAHE preprocessing reduces the gap,
  but expect lower accuracy on a webcam than on the MRL test set. Tune `--threshold` and `--closed-secs`.
- Glasses, poor lighting and head pose affect detection.
- Tested with `mediapipe==0.10.14` (newer versions removed the `mp.solutions` API used here).
- Research/demo project, not a certified safety system.

## Citations
- Woo et al., *CBAM: Convolutional Block Attention Module*, ECCV 2018.
- MRL Eye Dataset, Media Research Lab, VSB-TU Ostrava.
