"""
metrics.py — Evaluation Metrics for ID-CGAN De-raining
=======================================================
Implements:
  1. PSNR  — Peak Signal-to-Noise Ratio       (pixel-level fidelity)
  2. SSIM  — Structural Similarity Index      (perceptual quality)
  3. MAE   — Mean Absolute Error              (average pixel error)

Why both PSNR and SSIM?
  - PSNR measures raw pixel difference (MSE-based)
  - SSIM measures structural/perceptual similarity (luminance, contrast, structure)
  - A high PSNR image can still look bad to human eyes
  - SSIM catches what PSNR misses → together they give complete evaluation
  
Paper Reference: arXiv:1701.05957 uses both metrics for evaluation.
"""

import numpy as np
from scipy.signal import convolve2d


# ─────────────────────────────────────────────────────────────
#  PSNR — Peak Signal-to-Noise Ratio
# ─────────────────────────────────────────────────────────────
def compute_psnr(img_true: np.ndarray,
                 img_pred: np.ndarray,
                 max_val: float = 255.0) -> float:
    """
    Compute PSNR between two images.

    Args:
        img_true : Ground truth image  (H, W, C) uint8  or float
        img_pred : Predicted image     (H, W, C) uint8  or float
        max_val  : Maximum pixel value (255 for uint8)

    Returns:
        PSNR in dB (higher = better). Returns inf if images are identical.

    Formula:
        MSE  = mean((img_true - img_pred)^2)
        PSNR = 20 * log10(max_val / sqrt(MSE))

    Typical ranges:
        < 25 dB  : Poor quality
        25-30 dB : Acceptable
        30-35 dB : Good
        > 35 dB  : Excellent
    """
    img_true = img_true.astype(np.float64)
    img_pred = img_pred.astype(np.float64)

    mse = np.mean((img_true - img_pred) ** 2)
    if mse == 0:
        return float('inf')
    return float(20.0 * np.log10(max_val / np.sqrt(mse)))


# ─────────────────────────────────────────────────────────────
#  SSIM — Structural Similarity Index
# ─────────────────────────────────────────────────────────────
def _ssim_single_channel(img1: np.ndarray,
                          img2: np.ndarray,
                          window_size: int = 11,
                          sigma: float = 1.5,
                          K1: float = 0.01,
                          K2: float = 0.03,
                          max_val: float = 255.0) -> float:
    """
    Compute SSIM for a single-channel (grayscale) image pair.
    Uses a Gaussian window for local statistics.

    SSIM formula:
        SSIM(x,y) = [l(x,y)]^α · [c(x,y)]^β · [s(x,y)]^γ

        where (with α=β=γ=1):
        l(x,y) = (2μx·μy + C1) / (μx² + μy² + C1)        ← luminance
        c(x,y) = (2σx·σy + C2) / (σx² + σy² + C2)        ← contrast
        s(x,y) = (σxy + C3)    / (σx·σy + C3)             ← structure

        C1 = (K1·L)²,  C2 = (K2·L)²,  C3 = C2/2
        L = max_val (dynamic range)
    """
    C1 = (K1 * max_val) ** 2
    C2 = (K2 * max_val) ** 2

    # Build Gaussian kernel
    coords = np.arange(window_size) - window_size // 2
    g = np.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = np.outer(g, g)
    kernel /= kernel.sum()

    def _conv(img):
        return convolve2d(img, kernel, mode='valid')

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    mu1    = _conv(img1)
    mu2    = _conv(img2)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12   = mu1 * mu2

    sigma1_sq = _conv(img1 ** 2) - mu1_sq
    sigma2_sq = _conv(img2 ** 2) - mu2_sq
    sigma12   = _conv(img1 * img2) - mu12

    numerator   = (2 * mu12 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator
    return float(ssim_map.mean())


def compute_ssim(img_true: np.ndarray,
                 img_pred: np.ndarray,
                 window_size: int = 11) -> float:
    """
    Compute mean SSIM across all channels.

    Args:
        img_true : Ground truth (H, W, C) or (H, W) — uint8 or float
        img_pred : Predicted   (H, W, C) or (H, W) — uint8 or float

    Returns:
        SSIM score in [0, 1]  (higher = better, 1.0 = identical)

    Typical ranges:
        > 0.95 : Excellent
        0.85-0.95 : Good
        0.70-0.85 : Acceptable
        < 0.70 : Poor
    """
    if img_true.ndim == 2:
        return _ssim_single_channel(img_true, img_pred, window_size)

    scores = []
    for c in range(img_true.shape[2]):
        scores.append(
            _ssim_single_channel(img_true[:, :, c], img_pred[:, :, c], window_size)
        )
    return float(np.mean(scores))


# ─────────────────────────────────────────────────────────────
#  MAE — Mean Absolute Error
# ─────────────────────────────────────────────────────────────
def compute_mae(img_true: np.ndarray, img_pred: np.ndarray) -> float:
    """
    Mean Absolute Error — average pixel-level difference.
    Lower = better. Range: [0, 255].
    """
    return float(np.mean(np.abs(img_true.astype(float) - img_pred.astype(float))))


# ─────────────────────────────────────────────────────────────
#  Full Evaluation Report
# ─────────────────────────────────────────────────────────────
def evaluate(clean: np.ndarray,
             rainy: np.ndarray,
             derained: np.ndarray,
             verbose: bool = True) -> dict:
    """
    Run full evaluation: compute all metrics for both
    (rainy vs clean) and (de-rained vs clean).

    Args:
        clean    : Ground truth clean image  (H, W, 3) uint8
        rainy    : Rainy input image         (H, W, 3) uint8
        derained : Model output              (H, W, 3) uint8
        verbose  : Print formatted report

    Returns:
        dict with all metric values
    """
    results = {
        'psnr_before' : compute_psnr(clean, rainy),
        'psnr_after'  : compute_psnr(clean, derained),
        'ssim_before' : compute_ssim(clean, rainy),
        'ssim_after'  : compute_ssim(clean, derained),
        'mae_before'  : compute_mae(clean, rainy),
        'mae_after'   : compute_mae(clean, derained),
    }

    results['psnr_gain'] = results['psnr_after'] - results['psnr_before']
    results['ssim_gain'] = results['ssim_after'] - results['ssim_before']

    if verbose:
        print("\n" + "═" * 52)
        print("  📊  ID-CGAN Evaluation Report")
        print("═" * 52)
        print(f"  {'Metric':<18} {'Rainy Input':>12} {'De-rained':>12}")
        print("─" * 52)
        print(f"  {'PSNR (dB) ↑':<18} "
              f"{results['psnr_before']:>11.2f}  "
              f"{results['psnr_after']:>11.2f}  "
              f"(+{results['psnr_gain']:.2f})")
        print(f"  {'SSIM ↑':<18} "
              f"{results['ssim_before']:>11.4f}  "
              f"{results['ssim_after']:>11.4f}  "
              f"(+{results['ssim_gain']:.4f})")
        print(f"  {'MAE (px) ↓':<18} "
              f"{results['mae_before']:>11.2f}  "
              f"{results['mae_after']:>11.2f}")
        print("═" * 52)
        print(f"  ✅ PSNR improved by {results['psnr_gain']:+.2f} dB")
        print(f"  ✅ SSIM improved by {results['ssim_gain']:+.4f}")
        print("═" * 52 + "\n")

    return results


# ─────────────────────────────────────────────────────────────
#  Quick test (run directly: python metrics.py)
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Testing metrics on synthetic data...")

    # Create dummy images
    rng   = np.random.default_rng(42)
    clean = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)

    # Rainy = clean + heavy noise
    rainy    = np.clip(clean.astype(int) + rng.integers(0, 80, clean.shape), 0, 255).astype(np.uint8)
    # De-rained = clean + light noise (simulates partial improvement)
    derained = np.clip(clean.astype(int) + rng.integers(0, 20, clean.shape), 0, 255).astype(np.uint8)

    evaluate(clean, rainy, derained, verbose=True)
