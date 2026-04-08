"""
demo.py — Quick demo of ID-CGAN de-raining
Works WITHOUT pre-trained weights (uses random init for presentation demo).
For real results, pass --checkpoint path/to/ckpt.pth

Usage:
    # Demo on a single image (synthesises rain, then de-rains)
    python demo.py --image path/to/image.jpg

    # Demo on a whole folder
    python demo.py --image_dir path/to/folder --out_dir ./results

    # Use trained checkpoint
    python demo.py --image path/to/image.jpg --checkpoint ./checkpoints/ckpt_epoch50.pth
"""

import os
import argparse
import numpy as np
from PIL import Image

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from model   import Generator, DeeperGenerator
from dataset import add_rain, denorm


IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def load_model(checkpoint_path=None, device='cpu', model_type='auto'):
    # Auto-detect model type from checkpoint
    if model_type == 'auto' and checkpoint_path and os.path.isfile(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model_type = ckpt.get('model_type', 'Generator')
        print(f"[INFO] Auto-detected model type: {model_type}")
    else:
        ckpt = None

    if model_type == 'DeeperGenerator':
        G = DeeperGenerator().to(device)
    else:
        G = Generator().to(device)

    if checkpoint_path and os.path.isfile(checkpoint_path):
        if ckpt is None:
            ckpt = torch.load(checkpoint_path, map_location=device)
        G.load_state_dict(ckpt['G'])
        print(f"[INFO] Loaded checkpoint: {checkpoint_path}")
    else:
        print("[INFO] No checkpoint → using untrained model (demo only)")
    G.eval()
    return G


def preprocess(img: Image.Image, size=256):
    transform = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
    return transform(img).unsqueeze(0)   # (1, 3, H, W)


def save_comparison(clean, rainy, derained, out_path):
    """Save a side-by-side: Clean | Rainy | De-rained."""
    size = (256, 256)
    clean_r   = clean.resize(size)
    rainy_r   = rainy.resize(size)
    derained_r = derained.resize(size)

    W, H = size
    canvas = Image.new('RGB', (W * 3 + 20, H + 40), (30, 30, 30))

    # Paste images
    canvas.paste(rainy_r,    (0,        20))
    canvas.paste(derained_r, (W + 10,   20))
    canvas.paste(clean_r,    (W * 2 + 20, 20))

    # Add text labels (PIL doesn't need extra fonts for basic text)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    draw.text((W//2 - 25,     3), "Rainy Input",  fill=(200,200,200))
    draw.text((W + W//2 - 25, 3), "De-rained",    fill=(100,255,100))
    draw.text((W*2 + W//2 - 15, 3), "Clean GT",   fill=(100,180,255))

    canvas.save(out_path)
    print(f"[SAVED] {out_path}")


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))


def process_single(img_path, G, device, out_dir, size=256):
    clean = Image.open(img_path).convert('RGB')
    rainy = add_rain(clean)

    rainy_t = preprocess(rainy, size).to(device)
    with torch.no_grad():
        derained_t = G(rainy_t)

    derained_arr = denorm(derained_t.squeeze(0))
    derained_img = Image.fromarray(derained_arr)

    # PSNR metrics
    clean_256  = np.array(clean.resize((size, size)))
    rainy_256  = np.array(rainy.resize((size, size)))
    derained_256 = derained_arr

    psnr_before = compute_psnr(clean_256, rainy_256)
    psnr_after  = compute_psnr(clean_256, derained_256)
    print(f"  PSNR Before: {psnr_before:.2f} dB  →  After: {psnr_after:.2f} dB")

    fname     = os.path.splitext(os.path.basename(img_path))[0]
    out_path  = os.path.join(out_dir, f"{fname}_comparison.png")
    save_comparison(clean, rainy, derained_img, out_path)
    return psnr_before, psnr_after


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image',       type=str, default=None)
    p.add_argument('--image_dir',   type=str, default=None)
    p.add_argument('--out_dir',     type=str, default='./results')
    p.add_argument('--checkpoint',  type=str, default=None)
    p.add_argument('--model',       type=str, default='auto',
                   choices=['auto', 'Generator', 'DeeperGenerator'],
                   help='Model type (auto-detects from checkpoint if not specified)')
    p.add_argument('--size',        type=int, default=256)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    G = load_model(args.checkpoint, device, args.model)

    if args.image:
        process_single(args.image, G, device, args.out_dir, args.size)

    elif args.image_dir:
        paths = [os.path.join(args.image_dir, f)
                 for f in os.listdir(args.image_dir)
                 if f.lower().endswith(IMG_EXTS)]
        print(f"[INFO] Processing {len(paths)} images...")
        psnrs_before, psnrs_after = [], []
        for path in paths:
            pb, pa = process_single(path, G, device, args.out_dir, args.size)
            psnrs_before.append(pb); psnrs_after.append(pa)
        print(f"\n[SUMMARY] Avg PSNR before: {np.mean(psnrs_before):.2f} dB"
              f"  |  after: {np.mean(psnrs_after):.2f} dB")

    else:
        print("[ERROR] Provide --image or --image_dir")


if __name__ == '__main__':
    main()
