"""
evaluate_metrics.py — Slide 10 Results Generator
=================================================
Evaluates the trained ID-CGAN Generator on Rain100L images and prints:
  - Rainy Input vs Clean (before de-raining baseline)
  - De-rained Output vs Clean (after de-raining)
  - Improvement delta for each metric

Metrics computed from mathematical first principles (no external libraries):
  - PSNR  (Peak Signal-to-Noise Ratio)
  - SSIM  (Structural Similarity Index)
  - MAE   (Mean Absolute Error)

Usage:
  python evaluate_metrics.py --data_root ./data/train --checkpoint ./checkpoints/ckpt_epoch50.pth
"""

import os
import sys
import argparse
import math
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

# Import our project model
sys.path.insert(0, os.path.dirname(__file__))
from model import Generator


# ─────────────────────────────────────────────
#  CUSTOM METRICS (from mathematical first principles)
# ─────────────────────────────────────────────

def psnr(img1, img2):
    """
    PSNR = 10 * log10(MAX^2 / MSE)
    img1, img2: torch tensors [B, C, H, W] in [-1, 1]
    """
    # Shift to [0, 1] for MSE calculation
    img1 = (img1 + 1) / 2
    img2 = (img2 + 1) / 2
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * math.log10(1.0 / mse.item())


def ssim(img1, img2, window_size=11):
    """
    SSIM = structural similarity between two images.
    Uses a Gaussian-weighted window. Returns value in [0, 1].
    img1, img2: torch tensors [B, C, H, W] in [-1, 1]
    """
    img1 = (img1 + 1) / 2
    img2 = (img2 + 1) / 2

    # Build Gaussian window
    sigma = 1.5
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    window_1d = g.unsqueeze(1)
    window_2d = window_1d.mm(window_1d.t())
    window = window_2d.unsqueeze(0).unsqueeze(0)  # [1, 1, ws, ws]
    channel = img1.shape[1]
    window = window.expand(channel, 1, window_size, window_size).to(img1.device)

    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channel)

    mu1_sq   = mu1 * mu1
    mu2_sq   = mu2 * mu2
    mu1_mu2  = mu1 * mu2

    sig1 = F.conv2d(img1 * img1, window, padding=pad, groups=channel) - mu1_sq
    sig2 = F.conv2d(img2 * img2, window, padding=pad, groups=channel) - mu2_sq
    sig12 = F.conv2d(img1 * img2, window, padding=pad, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sig12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sig1 + sig2 + C2))
    return ssim_map.mean().item()


def mae(img1, img2):
    """
    MAE = mean(|img1 - img2|) scaled to pixel values [0, 255]
    img1, img2: torch tensors [B, C, H, W] in [-1, 1]
    """
    img1 = (img1 + 1) / 2 * 255.0
    img2 = (img2 + 1) / 2 * 255.0
    return torch.mean(torch.abs(img1 - img2)).item()


# ─────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────

def load_image(path, size=256):
    transform = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0)  # [1, 3, H, W]


def load_paired_images(data_root, size=256, max_images=100):
    rainy_dir = os.path.join(data_root, 'rainy')
    clean_dir = os.path.join(data_root, 'clean')

    if not os.path.exists(rainy_dir) or not os.path.exists(clean_dir):
        raise FileNotFoundError(
            f"Expected 'rainy/' and 'clean/' folders inside: {data_root}\n"
            f"Found: {os.listdir(data_root)}"
        )

    rainy_files = sorted([f for f in os.listdir(rainy_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    clean_files = sorted([f for f in os.listdir(clean_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    pairs = []
    for rf, cf in zip(rainy_files[:max_images], clean_files[:max_images]):
        rp = os.path.join(rainy_dir, rf)
        cp = os.path.join(clean_dir, cf)
        pairs.append((rp, cp))

    return pairs, size


# ─────────────────────────────────────────────
#  MAIN EVALUATION
# ─────────────────────────────────────────────

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[INFO] Device: {device}")

    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"[ERROR] Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    epoch = ckpt.get('epoch', '?')
    print(f"[INFO] Loaded checkpoint: {args.checkpoint}  (epoch {epoch})")

    # Load Generator
    G = Generator().to(device)
    G.load_state_dict(ckpt['G'], strict=False)
    G.eval()

    # Load image pairs
    pairs, size = load_paired_images(args.data_root, size=args.image_size, max_images=args.max_images)
    print(f"[INFO] Evaluating on {len(pairs)} image pairs from: {args.data_root}\n")

    # Metric accumulators
    rainy_psnr_list, rainy_ssim_list, rainy_mae_list = [], [], []
    out_psnr_list,   out_ssim_list,   out_mae_list   = [], [], []

    with torch.no_grad():
        for i, (rainy_path, clean_path) in enumerate(pairs):
            rainy = load_image(rainy_path, size).to(device)
            clean = load_image(clean_path, size).to(device)
            fake  = G(rainy)

            # Rainy → Clean (baseline, before de-raining)
            rainy_psnr_list.append(psnr(rainy, clean))
            rainy_ssim_list.append(ssim(rainy, clean))
            rainy_mae_list.append(mae(rainy, clean))

            # De-rained → Clean (after de-raining)
            out_psnr_list.append(psnr(fake, clean))
            out_ssim_list.append(ssim(fake, clean))
            out_mae_list.append(mae(fake, clean))

            if (i + 1) % 20 == 0:
                print(f"  Processed {i+1}/{len(pairs)} images...")

    # Compute averages
    avg = lambda lst: sum(lst) / len(lst)

    avg_rainy_psnr = avg(rainy_psnr_list)
    avg_rainy_ssim = avg(rainy_ssim_list)
    avg_rainy_mae  = avg(rainy_mae_list)

    avg_out_psnr   = avg(out_psnr_list)
    avg_out_ssim   = avg(out_ssim_list)
    avg_out_mae    = avg(out_mae_list)

    delta_psnr = avg_out_psnr - avg_rainy_psnr
    delta_ssim = avg_out_ssim - avg_rainy_ssim
    delta_mae  = avg_out_mae  - avg_rainy_mae

    # ── PRINT RESULTS ─────────────────────────────────────
    sep = "=" * 60
    print("\n" + sep)
    print("  ID-CGAN EVALUATION RESULTS  --  Slide 10 Data")
    print(sep)
    print(f"\n  Checkpoint : {args.checkpoint}")
    print(f"  Images     : {len(pairs)} pairs from Rain100L")
    print(f"  Image Size : {args.image_size}x{args.image_size}")

    print(f"\n  {'Metric':<35} {'Rainy Input':>13} {'De-rained':>13} {'Change':>13}")
    print(f"  {'-'*74}")
    print(f"  {'PSNR (dB)  [Higher is better]':<35} {avg_rainy_psnr:>13.2f} {avg_out_psnr:>13.2f} {delta_psnr:>+13.2f}")
    print(f"  {'SSIM       [Higher is better]':<35} {avg_rainy_ssim:>13.4f} {avg_out_ssim:>13.4f} {delta_ssim:>+13.4f}")
    print(f"  {'MAE (px)   [Lower  is better]':<35} {avg_rainy_mae:>13.2f} {avg_out_mae:>13.2f} {delta_mae:>+13.2f}")
    print(f"\n{sep}")
    print("  >> Copy these numbers directly into your PPT Slide 10")
    print(sep + "\n")


# ─────────────────────────────────────────────
#  ARGUMENT PARSER
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ID-CGAN Metric Evaluator — PPT Slide 10')
    parser.add_argument('--data_root',   type=str, default='./data/train',
                        help='Folder containing rainy/ and clean/ subfolders')
    parser.add_argument('--checkpoint',  type=str, default='./checkpoints/ckpt_epoch50.pth',
                        help='Path to the Generator checkpoint .pth file')
    parser.add_argument('--image_size',  type=int, default=256,
                        help='Resize images to this square size before evaluation')
    parser.add_argument('--max_images',  type=int, default=100,
                        help='Max number of image pairs to evaluate (default: all 100)')
    args = parser.parse_args()
    evaluate(args)
