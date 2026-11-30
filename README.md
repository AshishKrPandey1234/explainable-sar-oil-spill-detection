# Marine Oil Spill Detection from Satellite SAR Imagery

Production-grade semantic segmentation pipeline for detecting marine oil spills in **PALSAR** and **Sentinel-1** Synthetic Aperture Radar (SAR) imagery, built with PyTorch, `segmentation-models-pytorch`, Albumentations, and Streamlit.

---

## Key Features
- **Verified SAR Data Pipeline:** Handles both single-channel (`L`) and 3-channel (`RGB`) PNG masks, thresholds anti-aliased boundary masks to clean binary `{0.0, 1.0}` targets, and preserves deterministic stratified `train` / `val` / `test` splits (`seed=42`) without train-to-eval leakage.
- **RTX 3050 (4 GB VRAM) Optimized Training:** Pretrained **ResNet34-UNet** with `torch.amp.autocast('cuda')` mixed precision, `GradScaler`, gradient accumulation (`16 x 2 = 32` effective batch), Cosine Annealing LR schedule, and early stopping.
- **Imbalance-Aware Loss & Exact Metrics:** Combined `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss` in FP32, evaluated via dataset-level confusion accumulation (Pixel Accuracy, IoU / Jaccard, Dice / F1, Precision, Recall).
- **Interactive Streamlit Web App:** Real-time inference using `models/best_model.pth`, adjustable detection threshold and overlay opacity, quick-try held-out test samples, spill coverage % & severity tier, probability heatmap (`inferno`), and downloadable binary mask / red overlay PNGs.

---

## Dataset Summary
- **Total paired samples:** `8,070` `256x256` PNG pairs (`3,877` PALSAR + `4,193` Sentinel-1)
- **Foreground (Oil Spill) pixel ratio:** `25.69%` in train (`2.89:1` bg/fg), `26.39%` in original val (`2.79:1` bg/fg)
- **Deterministic workspace split (`data/split_summary.json`, seed `42`):**
  - `data/train/`: `6,455` pairs (`3,101` PALSAR, `3,354` Sentinel-1)
  - `data/val/`: `807` pairs (stratified by sensor & spill presence)
  - `data/test/`: `808` pairs (held-out evaluation split)

---

## Project Structure
```text
├── app.py                   # Streamlit inference web application
├── requirements.txt         # Python dependencies
├── .gitignore
├── data/
│   ├── split_summary.json
│   ├── train/{images,masks}
│   ├── val/{images,masks}
│   └── test/{images,masks}
├── models/
│   └── best_model.pth       # Best validation IoU checkpoint (93.38 MB)
├── outputs/
│   ├── training_history.json
│   ├── training_curves.png
│   ├── test_metrics.json
│   └── test_predictions_grid.png
└── src/
    ├── __init__.py
    ├── dataset.py           # OilSpillDataset & deterministic DataLoaders
    ├── transforms.py        # Albumentations SAR augmentations & preprocessing
    ├── model.py             # ResNet34-UNet builder & checkpoint loader
    ├── losses.py            # BCEDiceLoss (AMP-safe float32)
    ├── metrics.py           # Exact confusion-matrix SegmentationMetrics
    ├── train.py             # GPU training loop + 1-batch sanity check
    └── evaluate.py          # Held-out test evaluation & comparison grid
```

---

## Setup & Installation

1. Create and activate a virtual environment (Python 3.11):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install CUDA-enabled PyTorch (example for CUDA 12.4) and project dependencies:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## Usage

### 1. Run 1-Batch GPU Sanity Check
```powershell
.venv\Scripts\python.exe -m src.train --sanity-check
```

### 2. Train on GPU
```powershell
.venv\Scripts\python.exe -m src.train --epochs 20 --batch-size 16 --grad-accum 2 --patience 6
```

### 3. Evaluate on Held-Out Test Set
```powershell
.venv\Scripts\python.exe -m src.evaluate
```

### 4. Launch Streamlit Web App
```powershell
.venv\Scripts\streamlit.exe run app.py
```

---

## Results (Held-Out Test Set, `n = 808`, Threshold = `0.50`)

Trained for `20` epochs on `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM, peak sanity-check VRAM `1.32 GB` allocated / `1.54 GB` reserved, best validation `IoU = 0.8115` / `Dice = 0.8960` at Epoch 20):

| Split / Sensor | Pixel Accuracy | IoU (Jaccard) | Dice (F1) | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall (`n=808`)** | **0.9388** | **0.8055** | **0.8923** | **0.8653** | **0.9210** |
| PALSAR | 0.9496 | 0.7717 | 0.8711 | 0.8391 | 0.9057 |
| Sentinel-1 | 0.9288 | 0.8227 | 0.9028 | 0.8784 | 0.9285 |
