"""
Dataset utilities for ID-CGAN de-raining.
- Loads paired (rainy, clean) images  OR
- Synthesises rain streaks on-the-fly from any clean image folder
  (useful for quick demos without a dedicated rainy dataset)
"""

import os
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ─────────────────────────────────────────────
#  Synthetic Rain Augmentation
# ─────────────────────────────────────────────
def add_rain(img: Image.Image,
             num_streaks: int = 800,
             streak_len: int = 30,
             streak_width: int = 1,
             angle_range: tuple = (-30, 30),
             intensity: float = 0.6) -> Image.Image:
    """
    Add synthetic rain streaks to a PIL image.
    Returns the rainy PIL image.
    """
    import cv2
    arr = np.array(img).copy().astype(np.float32)
    h, w = arr.shape[:2]

    rain_layer = np.zeros_like(arr)
    angle = random.uniform(*angle_range)
    rad   = np.deg2rad(angle)
    dx    = int(streak_len * np.sin(rad))
    dy    = int(streak_len * np.cos(rad))

    for _ in range(num_streaks):
        x0 = random.randint(0, w - 1)
        y0 = random.randint(0, h - 1)
        x1 = np.clip(x0 + dx, 0, w - 1)
        y1 = np.clip(y0 + dy, 0, h - 1)
        cv2.line(rain_layer, (x0, y0), (int(x1), int(y1)),
                 (255, 255, 255), streak_width)

    # Gaussian blur to soften streaks
    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
    rainy = arr + rain_layer * intensity
    rainy = np.clip(rainy, 0, 255).astype(np.uint8)
    return Image.fromarray(rainy)


# ─────────────────────────────────────────────
#  Dataset: Paired (rainy / clean)
# ─────────────────────────────────────────────
class RainDataset(Dataset):
    """
    Expects folder structure:
        root/
            rainy/  *.jpg / *.png
            clean/  *.jpg / *.png   (same filenames)

    If only clean/ exists, rain is synthesised on-the-fly.
    """
    IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')

    def __init__(self, root: str, image_size: int = 256,
                 synth_rain: bool = False):
        self.synth_rain  = synth_rain
        self.image_size  = image_size

        clean_dir = os.path.join(root, 'clean')
        rainy_dir = os.path.join(root, 'rainy')

        if os.path.isdir(clean_dir):
            self.clean_paths = sorted([
                os.path.join(clean_dir, f) for f in os.listdir(clean_dir)
                if f.lower().endswith(self.IMG_EXTS)
            ])
        else:
            raise FileNotFoundError(f"No 'clean' folder found in {root}")

        if os.path.isdir(rainy_dir) and not synth_rain:
            self.rainy_paths = sorted([
                os.path.join(rainy_dir, f) for f in os.listdir(rainy_dir)
                if f.lower().endswith(self.IMG_EXTS)
            ])
        else:
            self.rainy_paths = None   # will synthesise

        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])   # → [-1, 1]
        ])

    def __len__(self):
        return len(self.clean_paths)

    def __getitem__(self, idx):
        clean = Image.open(self.clean_paths[idx]).convert('RGB')

        if self.rainy_paths is not None:
            rainy = Image.open(self.rainy_paths[idx]).convert('RGB')
        else:
            rainy = add_rain(clean)

        # Paired random horizontal flip
        if random.random() > 0.5:
            clean = TF.hflip(clean)
            rainy = TF.hflip(rainy)

        return self.transform(rainy), self.transform(clean)


# ─────────────────────────────────────────────
#  Denormalize helper  (for display / saving)
# ─────────────────────────────────────────────
def denorm(tensor: torch.Tensor) -> np.ndarray:
    """Convert [-1,1] tensor (C,H,W) → uint8 numpy (H,W,C)."""
    arr = tensor.detach().cpu().numpy()
    arr = (arr * 0.5 + 0.5) * 255
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr.transpose(1, 2, 0)


# ─────────────────────────────────────────────
#  Dataset: Rain100H (heavy rain, stronger augmentation)
# ─────────────────────────────────────────────
class Rain100HDataset(Dataset):
    """
    Dataset for Rain100H with aggressive augmentation.

    Key differences from RainDataset:
      - Random crops (480→256) instead of simple resize
      - Random rotation (±10°)
      - Color jitter (brightness, contrast)
      - Paired augmentation on both rainy and clean

    Expects same folder structure:
        root/
            rainy/  *.jpg / *.png
            clean/  *.jpg / *.png
    """
    IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')

    def __init__(self, root: str, image_size: int = 256,
                 crop_size: int = 480, augment: bool = True):
        self.image_size = image_size
        self.crop_size  = crop_size
        self.augment    = augment

        clean_dir = os.path.join(root, 'clean')
        rainy_dir = os.path.join(root, 'rainy')

        if not os.path.isdir(clean_dir):
            raise FileNotFoundError(f"No 'clean' folder found in {root}")
        if not os.path.isdir(rainy_dir):
            raise FileNotFoundError(f"No 'rainy' folder found in {root}")

        self.clean_paths = sorted([
            os.path.join(clean_dir, f) for f in os.listdir(clean_dir)
            if f.lower().endswith(self.IMG_EXTS)
        ])
        self.rainy_paths = sorted([
            os.path.join(rainy_dir, f) for f in os.listdir(rainy_dir)
            if f.lower().endswith(self.IMG_EXTS)
        ])

        assert len(self.clean_paths) > 0, f"No images found in {clean_dir}"
        assert len(self.rainy_paths) > 0, f"No images found in {rainy_dir}"

        # Normalise to [-1, 1]
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        # Color jitter (applied identically to both images)
        self.color_jitter = T.ColorJitter(
            brightness=0.2, contrast=0.2
        )

    def __len__(self):
        return len(self.clean_paths)

    def _paired_augment(self, clean: Image.Image, rainy: Image.Image):
        """Apply identical random augmentations to both images."""
        # Resize to crop_size first (if smaller)
        w, h = clean.size
        if min(w, h) < self.crop_size:
            scale = self.crop_size / min(w, h) + 0.01
            new_w, new_h = int(w * scale), int(h * scale)
            clean = clean.resize((new_w, new_h), Image.BILINEAR)
            rainy = rainy.resize((new_w, new_h), Image.BILINEAR)
            w, h = new_w, new_h

        # Random crop
        if w > self.image_size and h > self.image_size:
            i = random.randint(0, h - self.image_size)
            j = random.randint(0, w - self.image_size)
            clean = TF.crop(clean, i, j, self.image_size, self.image_size)
            rainy = TF.crop(rainy, i, j, self.image_size, self.image_size)
        else:
            clean = clean.resize((self.image_size, self.image_size))
            rainy = rainy.resize((self.image_size, self.image_size))

        # Random horizontal flip
        if random.random() > 0.5:
            clean = TF.hflip(clean)
            rainy = TF.hflip(rainy)

        # Random vertical flip
        if random.random() > 0.5:
            clean = TF.vflip(clean)
            rainy = TF.vflip(rainy)

        # Random rotation (±10°)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            clean = TF.rotate(clean, angle)
            rainy = TF.rotate(rainy, angle)

        # Color jitter (same params for both — use seed trick)
        if random.random() > 0.5:
            seed = random.randint(0, 2**32)
            torch.manual_seed(seed)
            clean = self.color_jitter(clean)
            torch.manual_seed(seed)
            rainy = self.color_jitter(rainy)

        return clean, rainy

    def __getitem__(self, idx):
        clean = Image.open(self.clean_paths[idx]).convert('RGB')
        rainy = Image.open(self.rainy_paths[idx % len(self.rainy_paths)]).convert('RGB')

        if self.augment:
            clean, rainy = self._paired_augment(clean, rainy)
        else:
            clean = clean.resize((self.image_size, self.image_size))
            rainy = rainy.resize((self.image_size, self.image_size))

        return self.to_tensor(rainy), self.to_tensor(clean)
