"""
train.py — Train ID-CGAN for image de-raining
Usage:
    python train.py --data_root ./data --epochs 50 --batch_size 4
"""

import os
import argparse
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from model   import Generator, Discriminator, IDCGANLoss
from dataset import RainDataset


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root',   type=str,   default='./data')
    p.add_argument('--save_dir',    type=str,   default='./checkpoints')
    p.add_argument('--sample_dir',  type=str,   default='./samples')
    p.add_argument('--epochs',      type=int,   default=50)
    p.add_argument('--batch_size',  type=int,   default=4)
    p.add_argument('--lr',          type=float, default=2e-4)
    p.add_argument('--image_size',  type=int,   default=256)
    p.add_argument('--synth_rain',  action='store_true',
                   help='Synthesise rain on-the-fly (no rainy/ folder needed)')
    p.add_argument('--save_every',  type=int,   default=10)
    p.add_argument('--device',      type=str,   default='auto')
    return p.parse_args()


def train():
    args   = get_args()
    device = (torch.device('cuda') if torch.cuda.is_available()
              else torch.device('cpu')) if args.device == 'auto' \
             else torch.device(args.device)

    os.makedirs(args.save_dir,   exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)

    print(f"[INFO] Device: {device}")

    # ── Data ─────────────────────────────────
    dataset    = RainDataset(args.data_root, args.image_size, args.synth_rain)
    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                            shuffle=True, num_workers=2, pin_memory=True)
    print(f"[INFO] Dataset size: {len(dataset)} pairs")

    # ── Models ───────────────────────────────
    G = Generator().to(device)
    D = Discriminator().to(device)

    criterion = IDCGANLoss().to(device)

    opt_G = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # LR scheduler: halve every 20 epochs
    sched_G = optim.lr_scheduler.StepLR(opt_G, step_size=20, gamma=0.5)
    sched_D = optim.lr_scheduler.StepLR(opt_D, step_size=20, gamma=0.5)

    # ── Training loop ────────────────────────
    for epoch in range(1, args.epochs + 1):
        G.train(); D.train()
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        t0 = time.time()

        for rainy, clean in dataloader:
            rainy, clean = rainy.to(device), clean.to(device)

            # ── Train Discriminator ───────────
            fake = G(rainy).detach()
            D_real = D(rainy, clean)
            D_fake = D(rainy, fake)
            loss_D = criterion.discriminator_loss(D_real, D_fake)

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # ── Train Generator ───────────────
            fake = G(rainy)
            D_fake_for_G = D(rainy, fake)
            loss_G = criterion.generator_loss(D_fake_for_G, fake, clean)

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            epoch_g_loss += loss_G.item()
            epoch_d_loss += loss_D.item()

        sched_G.step()
        sched_D.step()

        n = len(dataloader)
        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{args.epochs}] | "
              f"G: {epoch_g_loss/n:.4f} | D: {epoch_d_loss/n:.4f} | "
              f"Time: {elapsed:.1f}s")

        # Save sample grid
        if epoch % args.save_every == 0 or epoch == 1:
            G.eval()
            with torch.no_grad():
                sample_rainy, sample_clean = next(iter(dataloader))
                sample_rainy = sample_rainy.to(device)
                sample_fake  = G(sample_rainy)
                grid = torch.cat([sample_rainy[:4], sample_fake[:4],
                                  sample_clean[:4].to(device)], dim=0)
                save_image(grid * 0.5 + 0.5,
                           os.path.join(args.sample_dir, f'epoch_{epoch:03d}.png'),
                           nrow=4)

            # Save checkpoint
            torch.save({'G': G.state_dict(), 'D': D.state_dict(),
                        'epoch': epoch},
                       os.path.join(args.save_dir, f'ckpt_epoch{epoch}.pth'))

    print("\n[DONE] Training complete. Checkpoints in:", args.save_dir)


if __name__ == '__main__':
    train()
