# ID-CGAN: Image De-Raining Using a Conditional Generative Adversarial Network

<p align="center">
  <img src="ppt_charts/metric_comparison_bars.png" alt="Results" width="800"/>
</p>

<p align="center">
  <img src="ppt_charts/per_image_psnr_scatter.png" alt="Per Image PSNR" width="800"/>
</p>

> **IVP-SCE Academic Project** | Department of Electronics and Telecommunication Engineering  
> Based on: *"Image De-raining Using a Conditional Generative Adversarial Network"* — Zhang et al., arXiv:1701.05957

---

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Section 1: Rain100L (Completed)](#section-1-rain100l--completed)
- [Section 2: Rain100H (In Progress)](#section-2-rain100h--in-progress)
- [Installation](#installation)
- [Training](#training)
- [Inference & Web App](#inference--web-app)
- [Evaluation](#evaluation)
- [Dataset](#dataset)
- [Team](#team)

---

## Overview

This project implements the **ID-CGAN (Image De-raining Conditional GAN)** architecture for removing rain streaks from outdoor photographs. Rain degradation severely impacts computer vision systems in autonomous driving, surveillance, and photography. Our implementation uses:

- A **U-Net Generator** with skip-connections and **CBAM (Convolutional Block Attention Module)** to selectively focus on rain regions
- A **PatchGAN Discriminator** that evaluates 70×70 local patches for sharper, more realistic outputs
- A **custom compound loss function** combining MSE (pixel fidelity) and Adversarial loss (realism)
- A **Flask web application** for live interactive demonstrations
- **Custom metric evaluation** (PSNR, SSIM, MAE) implemented from mathematical first principles

---

## Architecture

### Generator (U-Net + CBAM)

```
Rainy Image [3 × 256 × 256]
        │
   ┌────▼────┐
   │  enc1   │ Conv 64   (256×256)  ─────────────────────────────┐ skip
   └────┬────┘                                                    │
  Pool  │                                                         │
   ┌────▼────┐                                                    │
   │  enc2   │ Conv 128  (128×128)  ──────────────────────┐ skip │
   └────┬────┘                                            │      │
  Pool  │                                                 │      │
   ┌────▼────┐                                            │      │
   │  enc3   │ Conv 256  (64×64)    ─────────────┐ skip  │      │
   └────┬────┘                                   │       │      │
  Pool  │                                        │       │      │
   ┌────▼────┐                                   │       │      │
   │  enc4   │ Conv 512  (32×32)    ─────┐ skip  │       │      │
   └────┬────┘                           │       │       │      │
  Pool  │                                │       │       │      │
   ┌────▼────┐                           │       │       │      │
   │Bottleneck│ Conv 1024 (16×16)         │       │       │      │
   └────┬────┘                           │       │       │      │
   Up   │                                │       │       │      │
   ┌────▼────┐                           │       │       │      │
   │ dec4+CBAM│ ←──────────────────────Cat(512)──┘       │      │
   └────┬────┘                                           │      │
   Up   │                                                │      │
   ┌────▼────┐                                           │      │
   │ dec3+CBAM│ ←───────────────────────────────────Cat(256)────┘
   └────┬────┘                                                  │
   Up   │                                                       │
   ┌────▼────┐                                                  │
   │ dec2+CBAM│ ←──────────────────────────────────────────Cat(128)
   └────┬────┘
   Up   │
   ┌────▼────┐
   │ dec1+CBAM│ ←──────────────────────────────────────────Cat(64)
   └────┬────┘
  Conv1 + Tanh
        │
De-Rained Image [3 × 256 × 256]
```

### Discriminator (PatchGAN)
```
[Rainy | Output] → 6ch → Conv64 → Conv128 → Conv256 → Conv512 → PatchMap[15×15]
```

### CBAM Attention Module
```
Feature Map [B, C, H, W]
   → Channel Attention (SE Block): GlobalAvgPool → FC(C→C/16) → FC(C/16→C) → Sigmoid → Scale
   → Spatial Attention: AvgPool + MaxPool → Concat → Conv(7×7) → Sigmoid → Scale
   → Attended Feature Map [B, C, H, W]
```

---

## Results

### Rain100L — Quantitative Results

| Metric | Rainy Input | De-Rained Output | Improvement |
|---|---|---|---|
| **PSNR (dB) ↑** | 26.66 | **32.09** | **+5.44 dB** |
| **SSIM ↑** | 0.9643 | **0.9917** | **+0.0274** |
| **MAE (px) ↓** | 5.69 | **4.67** | **−1.02 px** |

*Evaluated on all 100 Rain100L images using metrics implemented from mathematical first principles*

### Quality Transition Matrix

<p align="center">
  <img src="ppt_charts/quality_transition_matrix.png" alt="Quality Transition Matrix" width="600"/>
</p>

- **73 images started at Low quality** → **48 upgraded to High, 24 to Medium**
- **92/100 images (92%) showed measurable improvement**

### Training Progression (Rain100L)

| Epoch | Sample Grid (Rainy / De-rained / Clean) |
|---|---|
| Epoch 1  | ![e1](samples/epoch_001.png)  |
| Epoch 10 | ![e10](samples/epoch_010.png) |
| Epoch 30 | ![e30](samples/epoch_030.png) |
| Epoch 50 | ![e50](samples/epoch_050.png) |

---

## Project Structure

```
idcgan_deraining/
│
├── model.py                  # Generator, Discriminator, CBAM, Loss functions
├── dataset.py                # Rain100L and Rain100H PyTorch DataLoaders
├── train.py                  # Rain100L training script
├── train_rain100h.py         # Rain100H training script (DeeperGenerator)
├── demo.py                   # Single-image CLI inference
├── app.py                    # Flask web application (live demo)
├── sce_demo.py               # SCE presentation demo script
├── metrics.py                # Custom PSNR, SSIM, MAE from first principles
├── evaluate_metrics.py       # Batch evaluation script → Slide 10 numbers
├── generate_ppt_charts.py    # Generates credibility charts for presentation
├── requirements.txt          # Python dependencies
├── .gitignore
│
├── checkpoints/              # Rain100L trained checkpoints (Epoch 1–50)
│   ├── ckpt_epoch10.pth
│   ├── ckpt_epoch20.pth
│   ├── ckpt_epoch30.pth
│   ├── ckpt_epoch40.pth
│   └── ckpt_epoch50.pth      # ← Best checkpoint for Rain100L
│
├── checkpoints_rain100h/     # Rain100H checkpoints (training in progress)
│
├── samples/                  # Rain100L training progression grids
│   ├── epoch_001.png
│   ├── epoch_010.png
│   ├── epoch_020.png
│   ├── epoch_030.png
│   ├── epoch_040.png
│   └── epoch_050.png
│
├── samples_rain100h/         # Rain100H training progression (in progress)
│
├── results/                  # De-raining output comparison images
│   └── *_comparison.png      # Side-by-side: Rainy | De-rained | Clean
│
├── ppt_charts/               # Publication-ready evaluation charts
│   ├── quality_transition_matrix.png
│   ├── metric_comparison_bars.png
│   └── per_image_psnr_scatter.png
│
└── results_summary.txt       # Concise metrics summary
```

---

## Section 1: Rain100L — ✅ Completed

Rain100L is a synthetic dataset with **light-to-moderate rain streaks** on 100 paired image samples. This is the primary completed section of our project.

### Model Used
- **Generator:** `Generator` (U-Net 4-level + CBAM attention at each decoder stage)
- **Discriminator:** `Discriminator` (PatchGAN, 4-layer, 70×70 receptive field)
- **Loss:** `IDCGANLoss` — MSE (λ=1.0) + Adversarial (λ=0.01)

### Training Config
```
Epochs:     50
Batch Size: 4
Image Size: 256×256
Optimizer:  Adam (lr=2e-4, β1=0.5, β2=0.999)
LR Decay:   CosineAnnealingLR
Hardware:   NVIDIA RTX 3050 6GB
```

### Training Command (Rain100L)
```bash
python train.py \
  --data_root ./data/train \
  --epochs 50 \
  --batch_size 4 \
  --save_dir ./checkpoints \
  --sample_dir ./samples \
  --save_every 10 \
  --val_every 10
```

### Inference (Rain100L)
```bash
# Single image
python demo.py --image path/to/rainy.jpg --checkpoint ./checkpoints/ckpt_epoch50.pth

# Web app
python app.py
# Open: http://localhost:5000
```

---

## Section 2: Rain100H — 🔄 In Progress

Rain100H is a **heavy rain** dataset with 1800 paired training images and significantly more complex rain patterns. Our implementation uses a deeper architecture.

### Dataset Download
Download the Rain100H dataset from Google Drive:

**[Download Rain100H Dataset](https://drive.usercontent.google.com/download?id=10cu6MA4fQ2Dz16zfzyrQWDDhOWhRdhpq&export=download&authuser=1)**

Extract to: `./data_h/training/` with structure:
```
data_h/
└── training/
    ├── rainy/    ← 1800 rainy images
    └── clean/    ← 1800 clean ground truth images
```

### Model Used (Rain100H)
- **Generator:** `DeeperGenerator` (6-level U-Net, Residual learning)
- **Discriminator:** `MultiScaleDiscriminator` (two PatchGAN discriminators at different scales)
- **Loss:** `MultiScaleLoss` — MSE (λ=1.0) + Adversarial (λ=0.01)

### Training Command (Rain100H)
```bash
python train_rain100h.py \
  --data_root ./data_h/training \
  --epochs 100 \
  --batch_size 2 \
  --save_every 10 \
  --val_every 10 \
  --save_dir ./checkpoints_rain100h \
  --sample_dir ./samples_rain100h
```

To resume interrupted training:
```bash
python train_rain100h.py \
  --data_root ./data_h/training \
  --epochs 100 \
  --batch_size 2 \
  --save_dir ./checkpoints_rain100h \
  --sample_dir ./samples_rain100h \
  --resume
```

### Known Issues & Status
| Issue | Status | Fix Applied |
|---|---|---|
| NaN gradients from fp16 overflow | ✅ Fixed | Disabled AMP, switched to float32 |
| GAN Mode Collapse (grey blobs) | ✅ Fixed | Set MSE dominant (λ=1.0), GAN regularizer (λ=0.01) |
| Discriminator dominance (D→0) | ✅ Fixed | Removed VGG perceptual loss |
| Full 100-epoch training | ⏳ Pending | Run training command above |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/idcgan-deraining.git
cd idcgan-deraining

# 2. Create virtual environment
python -m venv idcgan_env

# 3. Activate environment
# Windows:
idcgan_env\Scripts\activate
# Linux/Mac:
source idcgan_env/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## Training

### Rain100L Dataset Structure
```
data/
└── train/
    ├── rainy/    ← 100 rainy images
    └── clean/    ← 100 clean ground truth images
```

### Run Training
```bash
# Rain100L (fast, ~45 mins on RTX 3050)
python train.py --data_root ./data/train --epochs 50 --batch_size 4

# Rain100H (slow, ~8 hrs on RTX 3050)
python train_rain100h.py --data_root ./data_h/training --epochs 100 --batch_size 2
```

---

## Inference & Web App

```bash
# Start the Flask web app
python app.py
```
Open `http://localhost:5000` in your browser. Features:
- Upload any rainy image for live de-raining
- Add synthetic rain to a clean image to test the model
- Real-time PSNR, SSIM, MAE metrics displayed side-by-side

---

## Evaluation

```bash
# Get Slide 10 metrics (PSNR, SSIM, MAE before and after de-raining)
python evaluate_metrics.py \
  --data_root ./data/train \
  --checkpoint ./checkpoints/ckpt_epoch50.pth

# Generate all 3 credibility charts for PPT
python generate_ppt_charts.py
# Charts saved to: ./ppt_charts/
```

---

## Dataset

| Dataset | Rain Type | Train Pairs | Test Pairs | Download |
|---|---|---|---|---|
| **Rain100L** | Light | 100 | 100 | Kaggle: `datasets download rtatman/rain-dataset` |
| **Rain100H** | Heavy | 1800 | 100 | [Google Drive Link](https://drive.usercontent.google.com/download?id=10cu6MA4fQ2Dz16zfzyrQWDDhOWhRdhpq&export=download&authuser=1) |

---

## Requirements

```
torch>=1.12.0
torchvision>=0.13.0
Pillow>=9.0.0
flask>=2.0.0
matplotlib>=3.5.0
numpy>=1.21.0
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Team

| Member | Contribution |
|---|---|
| **Member 1** | U-Net Generator architecture, CBAM attention module, PatchGAN Discriminator, Data pipeline |
| **Member 2** | Loss function design & tuning, GAN stability (mode collapse diagnosis & fix), Mathematical optimization |
| **Member 3** | Custom PSNR/SSIM/MAE metric algorithms, Flask web application, Evaluation pipeline |

**Faculty Mentor:** [Mentor Name]  
**Institution:** BRACT's Vishwakarma Institute of Information Technology, Pune-48  
**Department:** Electronics and Telecommunication Engineering  
**Course:** Image and Video Processing (IVP) — SCE

---

## References

1. Zhang, H., et al. *"Image De-raining Using a Conditional Generative Adversarial Network."* IEEE Transactions on Circuits and Systems for Video Technology, 2019. [arXiv:1701.05957](https://arxiv.org/abs/1701.05957)
2. Woo, S., et al. *"CBAM: Convolutional Block Attention Module."* ECCV, 2018. [arXiv:1807.06521](https://arxiv.org/abs/1807.06521)
3. Isola, P., et al. *"Image-to-Image Translation with Conditional Adversarial Networks."* CVPR, 2017. [arXiv:1611.07004](https://arxiv.org/abs/1611.07004)
