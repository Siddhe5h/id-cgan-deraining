"""
train_rain100h.py — Train ID-CGAN for heavy rain removal (Rain100H)
====================================================================
Uses DeeperGenerator + MultiScaleDiscriminator + aggressive augmentation.

Usage:
    python train_rain100h.py --data_root ./data/train --epochs 100 --batch_size 4

    # With separate test set for validation:
    python train_rain100h.py --data_root ./data/train --test_root ./data/test --epochs 100
"""

import os
import argparse
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from model   import DeeperGenerator, MultiScaleDiscriminator, MultiScaleLoss
from dataset import Rain100HDataset


def get_args():
    p = argparse.ArgumentParser(description='Train ID-CGAN on Rain100H')
    p.add_argument('--data_root',   type=str,   default='./data/train')
    p.add_argument('--test_root',   type=str,   default=None,
                   help='Optional test set root for validation (rainy/ + clean/)')
    p.add_argument('--save_dir',    type=str,   default='./checkpoints_rain100h')
    p.add_argument('--sample_dir',  type=str,   default='./samples_rain100h')
    p.add_argument('--epochs',      type=int,   default=100)
    p.add_argument('--batch_size',  type=int,   default=4)
    p.add_argument('--lr',          type=float, default=2e-4)
    p.add_argument('--image_size',  type=int,   default=256)
    p.add_argument('--save_every',  type=int,   default=10)
    p.add_argument('--val_every',   type=int,   default=10,
                   help='Run validation every N epochs')
    p.add_argument('--grad_clip',   type=float, default=1.0,
                   help='Max gradient norm for clipping')
    p.add_argument('--device',      type=str,   default='auto')
    p.add_argument('--resume',      action='store_true',
                   help='Resume training from the latest checkpoint in save_dir')
    return p.parse_args()


def compute_psnr_batch(clean_t, derained_t):
    """Compute average PSNR over a batch of [-1,1] tensors."""
    import numpy as np
    # Convert from [-1,1] to [0,255]
    clean = ((clean_t * 0.5 + 0.5) * 255).clamp(0, 255)
    derained = ((derained_t * 0.5 + 0.5) * 255).clamp(0, 255)
    mse = ((clean - derained) ** 2).mean(dim=[1, 2, 3])   # per-image MSE
    psnr = 10.0 * torch.log10(255.0**2 / (mse + 1e-8))
    return psnr.mean().item()


def validate(G, test_loader, device):
    """Run validation and return average PSNR."""
    G.eval()
    total_psnr = 0.0
    count = 0
    with torch.no_grad():
        for rainy, clean in test_loader:
            rainy, clean = rainy.to(device), clean.to(device)
            derained = G(rainy)
            total_psnr += compute_psnr_batch(clean, derained)
            count += 1
    G.train()
    return total_psnr / max(count, 1)


def train():
    args   = get_args()
    device = (torch.device('cuda') if torch.cuda.is_available()
              else torch.device('cpu')) if args.device == 'auto' \
             else torch.device(args.device)

    os.makedirs(args.save_dir,   exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Training config: epochs={args.epochs}, bs={args.batch_size}, "
          f"lr={args.lr}, grad_clip={args.grad_clip}")

    # ── Data ─────────────────────────────────
    train_dataset = Rain100HDataset(args.data_root, args.image_size, augment=True)
    train_loader  = DataLoader(train_dataset, batch_size=args.batch_size,
                               shuffle=True, num_workers=2, pin_memory=True)
    print(f"[INFO] Training set: {len(train_dataset)} pairs")

    test_loader = None
    if args.test_root and os.path.isdir(args.test_root):
        test_dataset = Rain100HDataset(args.test_root, args.image_size, augment=False)
        test_loader  = DataLoader(test_dataset, batch_size=args.batch_size,
                                  shuffle=False, num_workers=2, pin_memory=True)
        print(f"[INFO] Test set: {len(test_dataset)} pairs")

    # ── Models ───────────────────────────────
    G = DeeperGenerator().to(device)
    D = MultiScaleDiscriminator().to(device)
    criterion = MultiScaleLoss().to(device)

    opt_G = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # Cosine annealing with warm restarts
    sched_G = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_G, T_0=20, T_mult=2)
    sched_D = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_D, T_0=20, T_mult=2)

    # AMP is DISABLED: VGG perceptual loss overflows fp16 → NaN gradients
    # Training in stable float32 (slightly slower but 100% NaN-free)
    use_amp = False
    nan_skip_count = 0

    # Track best model
    best_psnr = 0.0

    g_param_count = sum(p.numel() for p in G.parameters()) / 1e6
    d_param_count = sum(p.numel() for p in D.parameters()) / 1e6
    print(f"[INFO] Generator params: {g_param_count:.1f}M | "
          f"Discriminator params: {d_param_count:.1f}M")

    start_epoch = 1
    # ── Auto-Resume Logic ────────────────────
    if args.resume:
        checkpoints = [f for f in os.listdir(args.save_dir) if f.startswith('ckpt_epoch') and f.endswith('.pth')]
        if checkpoints:
            # Sort by epoch number
            checkpoints.sort(key=lambda x: int(x.replace('ckpt_epoch', '').replace('.pth', '')))
            latest_ckpt = checkpoints[-1]
            ckpt_path = os.path.join(args.save_dir, latest_ckpt)
            
            print(f"[*] Resuming from {ckpt_path}...")
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
            G.load_state_dict(checkpoint['G'])
            D.load_state_dict(checkpoint['D'])
            start_epoch = checkpoint['epoch'] + 1
            
            # Optionally load optimizer state if it exists (for perfect resumption)
            if 'opt_G' in checkpoint and 'opt_D' in checkpoint:
                opt_G.load_state_dict(checkpoint['opt_G'])
                opt_D.load_state_dict(checkpoint['opt_D'])
            if 'best_psnr' in checkpoint:
                best_psnr = checkpoint['best_psnr']
        else:
            print("[!] No checkpoints found to resume from. Starting from scratch.")

    # ── Training loop ────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        G.train(); D.train()
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        t0 = time.time()

        for rainy, clean in train_loader:
            rainy, clean = rainy.to(device), clean.to(device)

            # ── Train Discriminator ───────────
            fake = G(rainy).detach()
            D_real = D(rainy, clean)
            D_fake = D(rainy, fake)
            loss_D = criterion.discriminator_loss(D_real, D_fake)

            # Safety: skip batch if loss is NaN
            if not torch.isfinite(loss_D):
                nan_skip_count += 1
                print(f"  [!] NaN in D loss — skipping batch ({nan_skip_count} total skips)")
                opt_D.zero_grad()
                continue

            opt_D.zero_grad()
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), args.grad_clip)
            opt_D.step()

            # ── Train Generator ───────────────
            fake = G(rainy)
            D_fake_for_G = D(rainy, fake)
            loss_G = criterion.generator_loss(D_fake_for_G, fake, clean)

            # Safety: skip batch if loss is NaN
            if not torch.isfinite(loss_G):
                nan_skip_count += 1
                print(f"  [!] NaN in G loss — skipping batch ({nan_skip_count} total skips)")
                opt_G.zero_grad()
                continue

            opt_G.zero_grad()
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), args.grad_clip)
            opt_G.step()

            epoch_g_loss += loss_G.item()
            epoch_d_loss += loss_D.item()

        sched_G.step()
        sched_D.step()

        n = len(train_loader)
        elapsed = time.time() - t0
        lr_now = opt_G.param_groups[0]['lr']
        print(f"Epoch [{epoch:3d}/{args.epochs}] | "
              f"G: {epoch_g_loss/n:.4f} | D: {epoch_d_loss/n:.4f} | "
              f"LR: {lr_now:.6f} | Time: {elapsed:.1f}s")

        # ── Validation ───────────────────────
        if test_loader and epoch % args.val_every == 0:
            val_psnr = validate(G, test_loader, device)
            print(f"  → Val PSNR: {val_psnr:.2f} dB")

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({'G': G.state_dict(), 'D': D.state_dict(),
                            'epoch': epoch, 'psnr': val_psnr,
                            'model_type': 'DeeperGenerator'},
                           os.path.join(args.save_dir, 'best_model.pth'))
                print(f"  → New best model saved (PSNR: {val_psnr:.2f} dB)")

        # ── Sample grid + periodic checkpoint ─
        if epoch % args.save_every == 0 or epoch == 1:
            G.eval()
            with torch.no_grad():
                sample_rainy, sample_clean = next(iter(train_loader))
                sample_rainy = sample_rainy.to(device)
                sample_fake  = G(sample_rainy)
                grid = torch.cat([sample_rainy[:4], sample_fake[:4],
                                  sample_clean[:4].to(device)], dim=0)
                save_image(grid * 0.5 + 0.5,
                           os.path.join(args.sample_dir, f'epoch_{epoch:03d}.png'),
                           nrow=4)

            torch.save({'G': G.state_dict(), 'D': D.state_dict(),
                        'opt_G': opt_G.state_dict(), 'opt_D': opt_D.state_dict(),
                        'epoch': epoch, 'best_psnr': best_psnr,
                        'model_type': 'DeeperGenerator'},
                       os.path.join(args.save_dir, f'ckpt_epoch{epoch}.pth'))

    print(f"\n[DONE] Training complete. Best val PSNR: {best_psnr:.2f} dB")
    print(f"       Checkpoints in: {args.save_dir}")


if __name__ == '__main__':
    train()
