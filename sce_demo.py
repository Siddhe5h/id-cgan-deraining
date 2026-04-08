"""
sce_demo.py — ONE-COMMAND SCE Presentation Demo
================================================
Generates a 3-panel output (Rainy | De-rained | Clean) using only
synthetic rain + the downloaded BSD68 sample image.
No dataset download needed. No checkpoint needed.

Run:
    python sce_demo.py

Output:
    ./sce_output/sce_presentation_result.png
"""

import os
import urllib.request
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.transforms as T

from model   import Generator
from dataset import add_rain, denorm


OUT_DIR    = './sce_output'
SAMPLE_URL = 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png'


def download_sample(path):
    """Download a sample image if none exists locally."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[INFO] Downloading sample image...")
    urllib.request.urlretrieve(SAMPLE_URL, path)
    print(f"[INFO] Saved to {path}")


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float('inf') if mse == 0 else 20 * np.log10(255. / np.sqrt(mse))


def run_demo():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── 1. Prepare sample image ──────────────
    sample_path = './sce_output/sample_clean.png'
    if not os.path.isfile(sample_path):
        try:
            download_sample(sample_path)
        except Exception:
            # fallback: create a synthetic gradient image
            print("[INFO] Could not download. Creating synthetic image.")
            img_arr = np.zeros((256, 256, 3), dtype=np.uint8)
            for i in range(256):
                img_arr[:, i] = [i, 100, 255 - i]
            Image.fromarray(img_arr).save(sample_path)

    clean = Image.open(sample_path).convert('RGB').resize((256, 256))

    # ── 2. Synthesise rain ───────────────────
    print("[INFO] Adding synthetic rain streaks...")
    rainy = add_rain(clean, num_streaks=1200, streak_len=40, intensity=0.7)

    # ── 3. Run Generator ─────────────────────
    print("[INFO] Running Generator (ID-CGAN)...")
    G = Generator().to(device)
    # Note: untrained weights produce a valid forward pass for demo structure.
    # With a trained checkpoint: G.load_state_dict(torch.load('ckpt.pth')['G'])
    G.eval()

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
    rainy_t = transform(rainy).unsqueeze(0).to(device)

    with torch.no_grad():
        derained_t = G(rainy_t)

    derained_arr = denorm(derained_t.squeeze(0))
    derained_img = Image.fromarray(derained_arr)

    # ── 4. PSNR metrics ──────────────────────
    clean_arr  = np.array(clean)
    rainy_arr  = np.array(rainy.resize((256, 256)))
    psnr_in  = psnr(clean_arr, rainy_arr)
    psnr_out = psnr(clean_arr, derained_arr)
    print(f"[METRIC] PSNR  In: {psnr_in:.2f} dB  |  Out: {psnr_out:.2f} dB")

    # ── 5. Build presentation panel ─────────
    W, H       = 256, 256
    PAD        = 12
    HEADER     = 50
    FOOTER     = 40
    BG_COLOR   = (18, 18, 28)
    canvas_w   = W * 3 + PAD * 4
    canvas_h   = H + HEADER + FOOTER + PAD * 2
    canvas     = Image.new('RGB', (canvas_w, canvas_h), BG_COLOR)
    draw       = ImageDraw.Draw(canvas)

    # Title
    draw.rectangle([0, 0, canvas_w, HEADER], fill=(30, 30, 50))
    draw.text((10, 12), "ID-CGAN: Image De-raining Demo    |    SCE Presentation",
              fill=(220, 220, 255))

    # Paste images
    y_img = HEADER + PAD
    positions = [PAD, W + PAD * 2, W * 2 + PAD * 3]
    imgs      = [rainy, derained_img, clean]
    labels    = ['Rainy Input', 'De-rained (Generator Output)', 'Clean Ground Truth']
    colors    = [(255, 120, 100), (100, 255, 140), (100, 180, 255)]
    arrows    = ['→', '→']

    for i, (img, pos_x, label, color) in enumerate(zip(imgs, positions, labels, colors)):
        canvas.paste(img.resize((W, H)), (pos_x, y_img))
        draw.rectangle([pos_x, y_img + H + 4, pos_x + W, y_img + H + 22],
                       fill=(30, 30, 50))
        draw.text((pos_x + 4, y_img + H + 6), label, fill=color)

        # Arrows between panels
        if i < 2:
            ax = pos_x + W + PAD // 2
            ay = y_img + H // 2
            draw.text((ax - 6, ay - 8), '→', fill=(200, 200, 200))

    # Footer metrics
    footer_y = canvas_h - FOOTER + 8
    draw.rectangle([0, canvas_h - FOOTER, canvas_w, canvas_h], fill=(22, 22, 40))
    draw.text((10, footer_y),
              f"PSNR (Rainy vs Clean): {psnr_in:.2f} dB    "
              f"|    PSNR (De-rained vs Clean): {psnr_out:.2f} dB    "
              f"|    Paper: arXiv:1701.05957",
              fill=(160, 160, 200))

    out_path = os.path.join(OUT_DIR, 'sce_presentation_result.png')
    canvas.save(out_path)
    print(f"\n[DONE] Saved → {out_path}")
    print(f"       Open this image in your presentation.\n")


if __name__ == '__main__':
    run_demo()
