"""
ID-CGAN: Image De-raining Using Conditional GAN
Based on: Zhang et al., "Image De-raining Using a Conditional Generative Adversarial Network"
arXiv:1701.05957
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torchvision.models as models


# ─────────────────────────────────────────────
#  GENERATOR  (Encoder-Decoder with skip connections)
# ─────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_bn=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ─────────────────────────────────────────────
#  CBAM — Convolutional Block Attention Module
#  Reference: Woo et al., arXiv:1807.06521
# ─────────────────────────────────────────────

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation (SE) block — Channel Attention.

    How it works:
      1. Global Average Pooling squeezes spatial dims (H,W) → 1×1
         → captures "what" each channel represents on average
      2. Two FC layers (bottleneck) learn inter-channel dependencies:
         channels → channels/r → channels  (r = reduction ratio)
      3. Sigmoid gate produces per-channel weights in [0, 1]
      4. Multiply original features by these weights

    For de-raining:
      Rain streaks activate specific feature channels.
      SE learns to boost "rain-detection" channels and suppress irrelevant ones.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)  # avoid 0 for small channel counts
        self.squeeze = nn.AdaptiveAvgPool2d(1)              # (B, C, H, W) → (B, C, 1, 1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid, bias=False),            # compress
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),            # expand
            nn.Sigmoid()                                     # gate [0, 1]
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: global average pool
        y = self.squeeze(x).view(b, c)                      # (B, C)
        # Excitation: FC bottleneck → channel weights
        y = self.excitation(y).view(b, c, 1, 1)             # (B, C, 1, 1)
        # Scale: re-weight original features
        return x * y


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module.

    How it works:
      1. Compute channel-wise max and avg across feature maps
         → two 1-channel maps highlighting "where" features are strongest
      2. Concatenate these two maps → 2-channel tensor
      3. 7×7 Conv → Sigmoid produces a spatial attention mask
      4. Multiply original features by this mask

    For de-raining:
      Rain streaks are spatially localised (diagonal lines).
      Spatial attention learns to focus on streak regions while
      leaving clean areas untouched.
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel-wise statistics
        avg_out = torch.mean(x, dim=1, keepdim=True)        # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)      # (B, 1, H, W)
        # Attention map
        mask = self.conv(torch.cat([avg_out, max_out], dim=1))  # (B, 1, H, W)
        return x * mask


class CBAM(nn.Module):
    """
    CBAM = Channel Attention (SE) → Spatial Attention, applied sequentially.

    Pipeline:
      Input Feature  →  SE (channel)  →  Spatial  →  Refined Feature
            F              F' = SE(F)       F'' = SA(F')

    Combined effect:
      - SE  selects WHICH channels matter (rain vs texture vs edge)
      - SA  selects WHERE to look (rainy region vs clean background)
      - Together: "look at rain-related features, in rainy regions"
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.se = SEBlock(channels, reduction)
        self.sa = SpatialAttention(kernel_size=7)

    def forward(self, x):
        x = self.se(x)   # channel attention first
        x = self.sa(x)   # then spatial attention
        return x


class Generator(nn.Module):
    """
    U-Net style generator with CBAM attention in decoder.
    Input : rainy image  (3, H, W)
    Output: de-rained image (3, H, W)

    Level 6 upgrade: CBAM blocks after each decoder stage help the
    model focus on rain-affected regions and relevant feature channels.
    """
    def __init__(self, in_channels=3, base_filters=64):
        super().__init__()

        # ── Encoder ──────────────────────────────────
        self.enc1 = ConvBlock(in_channels, base_filters, use_bn=False)   # 64
        self.enc2 = ConvBlock(base_filters, base_filters * 2)             # 128
        self.enc3 = ConvBlock(base_filters * 2, base_filters * 4)         # 256
        self.enc4 = ConvBlock(base_filters * 4, base_filters * 8)         # 512

        self.pool = nn.MaxPool2d(2)

        # ── Bottleneck ───────────────────────────────
        self.bottleneck = ConvBlock(base_filters * 8, base_filters * 16)  # 1024

        # ── Decoder + CBAM Attention ─────────────────
        self.up4   = nn.ConvTranspose2d(base_filters * 16, base_filters * 8, 2, stride=2)
        self.dec4  = ConvBlock(base_filters * 16, base_filters * 8)
        self.attn4 = CBAM(base_filters * 8)      # 512-ch attention

        self.up3   = nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 2, stride=2)
        self.dec3  = ConvBlock(base_filters * 8, base_filters * 4)
        self.attn3 = CBAM(base_filters * 4)      # 256-ch attention

        self.up2   = nn.ConvTranspose2d(base_filters * 4, base_filters * 2, 2, stride=2)
        self.dec2  = ConvBlock(base_filters * 4, base_filters * 2)
        self.attn2 = CBAM(base_filters * 2)      # 128-ch attention

        self.up1   = nn.ConvTranspose2d(base_filters * 2, base_filters, 2, stride=2)
        self.dec1  = ConvBlock(base_filters * 2, base_filters)
        self.attn1 = CBAM(base_filters)           # 64-ch attention

        self.final = nn.Sequential(
            nn.Conv2d(base_filters, in_channels, 1),
            nn.Tanh()
        )

    def forward(self, x):
        # ── Encoder path ──
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b  = self.bottleneck(self.pool(e4))

        # ── Decoder path with attention ──
        d4 = self.attn4(self.dec4(torch.cat([self.up4(b), e4], dim=1)))
        d3 = self.attn3(self.dec3(torch.cat([self.up3(d4), e3], dim=1)))
        d2 = self.attn2(self.dec2(torch.cat([self.up2(d3), e2], dim=1)))
        d1 = self.attn1(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))

        return self.final(d1)


# ─────────────────────────────────────────────
#  DISCRIMINATOR  (PatchGAN)
# ─────────────────────────────────────────────
class Discriminator(nn.Module):
    """
    PatchGAN discriminator.
    Input : concatenated (rainy, target/generated) → (6, H, W)
    """
    def __init__(self, in_channels=6):
        super().__init__()

        def disc_block(in_ch, out_ch, bn=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]
            if bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            disc_block(in_channels, 64,  bn=False),
            disc_block(64,  128),
            disc_block(128, 256),
            disc_block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1)   # patch output
        )

    def forward(self, rainy, target):
        x = torch.cat([rainy, target], dim=1)
        return self.model(x)


# ─────────────────────────────────────────────
#  PERCEPTUAL & SSIM LOSS (Levels 8 & 9)
# ─────────────────────────────────────────────
class VGGPerceptualLoss(nn.Module):
    """
    Computes Perceptual Loss using pre-trained VGG-16.
    Compares feature maps at relu2_2 and relu3_3 layers to preserve textures and edges
    rather than just direct pixel-to-pixel MSE which causes smearing.
    """
    def __init__(self):
        super().__init__()
        # Load pre-trained VGG16 features
        vgg = models.vgg16(pretrained=True).features
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        # relu2_2 is layer 8, relu3_3 is layer 15
        for x in range(9):
            self.slice1.add_module(str(x), vgg[x])
        for x in range(9, 16):
            self.slice2.add_module(str(x), vgg[x])
        # Freeze VGG parameters
        for param in self.parameters():
            param.requires_grad = False
            
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, fake, real):
        # Shift [-1, 1] up to [0, 1]
        fake = (fake + 1) / 2
        real = (real + 1) / 2
        
        # Normalize for VGG
        fake = (fake - self.mean) / self.std
        real = (real - self.mean) / self.std
        
        h_fake = self.slice1(fake)
        h_real = self.slice1(real)
        loss1 = F.l1_loss(h_fake, h_real)

        h_fake = self.slice2(h_fake)
        h_real = self.slice2(h_real)
        loss2 = F.l1_loss(h_fake, h_real)

        return loss1 + loss2


class SSIMLoss(nn.Module):
    """
    Differentiable Structural Similarity (SSIM) Loss.
    Forces the generator to respect structural integrity and contrast, 
    preventing the "smudged" blurring artifacts.
    """
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size
        self.channel = 3
        self.register_buffer('window', self.create_window(window_size, self.channel))

    def create_window(self, window_size, channel):
        def gaussian(window_size, sigma):
            gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
            return gauss/gauss.sum()
        _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        # Shift inputs from [-1, 1] back to [0, 1] range for SSIM math
        img1 = (img1 + 1) / 2
        img2 = (img2 + 1) / 2

        mu1 = F.conv2d(img1, self.window, padding=self.window_size//2, groups=self.channel)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size//2, groups=self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1*img1, self.window, padding=self.window_size//2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
        return 1.0 - ssim_map.mean()


# ─────────────────────────────────────────────
#  REFINED LOSS  (ID-CGAN perceptual + SSIM + GAN)
# ─────────────────────────────────────────────
class IDCGANLoss(nn.Module):
    """
    Combined loss = λ_adv * GAN + λ_mse * MSE [+ λ_perc * Perceptual + λ_ssim * SSIM]

    Defaults use ONLY MSE + GAN (the original ID-CGAN paper formulation).
    This is stable and fast. 
    
    To enable VGG perceptual loss: pass lambda_perc=0.1
    To enable SSIM loss:           pass lambda_ssim=0.3
    """
    def __init__(self, lambda_adv=0.01, lambda_mse=1.0, lambda_perc=0.0, lambda_ssim=0.0):
        super().__init__()
        self.lambda_adv  = lambda_adv
        self.lambda_mse  = lambda_mse
        self.lambda_perc = lambda_perc
        self.lambda_ssim = lambda_ssim

        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
        # Only load heavy VGG model if it will actually be used
        self.perc = VGGPerceptualLoss() if lambda_perc > 0 else None
        self.ssim = SSIMLoss()          if lambda_ssim > 0 else None

    def generator_loss(self, disc_fake_out, fake_img, real_img):
        real_labels = torch.ones_like(disc_fake_out)
        adv_loss  = self.bce(disc_fake_out, real_labels)
        mse_loss  = self.mse(fake_img, real_img)

        total = self.lambda_adv * adv_loss + self.lambda_mse * mse_loss
        if self.lambda_perc > 0 and self.perc is not None:
            total = total + self.lambda_perc * self.perc(fake_img, real_img)
        if self.lambda_ssim > 0 and self.ssim is not None:
            total = total + self.lambda_ssim * self.ssim(fake_img, real_img)
        return total

    def discriminator_loss(self, disc_real_out, disc_fake_out):
        real_labels = torch.ones_like(disc_real_out)
        fake_labels = torch.zeros_like(disc_fake_out)
        return (self.bce(disc_real_out, real_labels) +
                self.bce(disc_fake_out, fake_labels)) * 0.5


# ─────────────────────────────────────────────
#  RESIDUAL CBAM  (CBAM + skip connection)
# ─────────────────────────────────────────────
class ResidualCBAM(nn.Module):
    """
    CBAM wrapped in a residual connection: out = x + CBAM(x).
    The skip connection helps gradient flow in deeper networks
    and prevents attention from destroying useful features.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.cbam = CBAM(channels, reduction)

    def forward(self, x):
        return x + self.cbam(x)


# ─────────────────────────────────────────────
#  DEEPER GENERATOR  (5-level U-Net for Rain100H)
# ─────────────────────────────────────────────
class DeeperGenerator(nn.Module):
    """
    Deeper U-Net generator for heavy rain removal (Rain100H).

    Key differences from base Generator:
      1. 5 encoder/decoder levels instead of 4 (adds 1024-ch level)
      2. ResidualCBAM instead of plain CBAM (better gradient flow)
      3. Residual learning: output = input + G(input)
         → Generator learns *only the rain component* to subtract
         → Much easier optimisation target for heavy rain
      4. Two conv blocks per level for richer features

    Input : rainy image  (3, H, W)   — H, W must be divisible by 32
    Output: de-rained image (3, H, W)
    """
    def __init__(self, in_channels=3, base_filters=64):
        super().__init__()
        bf = base_filters

        # ── Encoder ──────────────────────────────────
        self.enc1 = nn.Sequential(
            ConvBlock(in_channels, bf, use_bn=False),
            ConvBlock(bf, bf, use_bn=False),
        )  # 64
        self.enc2 = nn.Sequential(
            ConvBlock(bf, bf * 2),
            ConvBlock(bf * 2, bf * 2),
        )  # 128
        self.enc3 = nn.Sequential(
            ConvBlock(bf * 2, bf * 4),
            ConvBlock(bf * 4, bf * 4),
        )  # 256
        self.enc4 = nn.Sequential(
            ConvBlock(bf * 4, bf * 8),
            ConvBlock(bf * 8, bf * 8),
        )  # 512
        self.enc5 = nn.Sequential(
            ConvBlock(bf * 8, bf * 16),
            ConvBlock(bf * 16, bf * 16),
        )  # 1024

        self.pool = nn.MaxPool2d(2)

        # ── Bottleneck ───────────────────────────────
        self.bottleneck = nn.Sequential(
            ConvBlock(bf * 16, bf * 16),
            ConvBlock(bf * 16, bf * 16),
        )  # 1024

        # ── Decoder + Residual CBAM ──────────────────
        self.up5   = nn.ConvTranspose2d(bf * 16, bf * 16, 2, stride=2)
        self.dec5  = nn.Sequential(
            ConvBlock(bf * 32, bf * 16),
            ConvBlock(bf * 16, bf * 16),
        )
        self.attn5 = ResidualCBAM(bf * 16)   # 1024-ch

        self.up4   = nn.ConvTranspose2d(bf * 16, bf * 8, 2, stride=2)
        self.dec4  = nn.Sequential(
            ConvBlock(bf * 16, bf * 8),
            ConvBlock(bf * 8, bf * 8),
        )
        self.attn4 = ResidualCBAM(bf * 8)    # 512-ch

        self.up3   = nn.ConvTranspose2d(bf * 8, bf * 4, 2, stride=2)
        self.dec3  = nn.Sequential(
            ConvBlock(bf * 8, bf * 4),
            ConvBlock(bf * 4, bf * 4),
        )
        self.attn3 = ResidualCBAM(bf * 4)    # 256-ch

        self.up2   = nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2)
        self.dec2  = nn.Sequential(
            ConvBlock(bf * 4, bf * 2),
            ConvBlock(bf * 2, bf * 2),
        )
        self.attn2 = ResidualCBAM(bf * 2)    # 128-ch

        self.up1   = nn.ConvTranspose2d(bf * 2, bf, 2, stride=2)
        self.dec1  = nn.Sequential(
            ConvBlock(bf * 2, bf),
            ConvBlock(bf, bf),
        )
        self.attn1 = ResidualCBAM(bf)        # 64-ch

        self.final = nn.Sequential(
            nn.Conv2d(bf, in_channels, 1),
            nn.Tanh()
        )

    def forward(self, x):
        # ── Encoder path ──
        e1 = self.enc1(x)                     # (B, 64, H, W)
        e2 = self.enc2(self.pool(e1))          # (B, 128, H/2, W/2)
        e3 = self.enc3(self.pool(e2))          # (B, 256, H/4, W/4)
        e4 = self.enc4(self.pool(e3))          # (B, 512, H/8, W/8)
        e5 = self.enc5(self.pool(e4))          # (B, 1024, H/16, W/16)

        b  = self.bottleneck(self.pool(e5))    # (B, 1024, H/32, W/32)

        # ── Decoder path with residual attention ──
        d5 = self.attn5(self.dec5(torch.cat([self.up5(b), e5], dim=1)))
        d4 = self.attn4(self.dec4(torch.cat([self.up4(d5), e4], dim=1)))
        d3 = self.attn3(self.dec3(torch.cat([self.up3(d4), e3], dim=1)))
        d2 = self.attn2(self.dec2(torch.cat([self.up2(d3), e2], dim=1)))
        d1 = self.attn1(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))

        # Residual learning: learn only the rain component
        residual = self.final(d1)
        return torch.clamp(x + residual, -1.0, 1.0)


# ─────────────────────────────────────────────
#  MULTI-SCALE DISCRIMINATOR (for Rain100H)
# ─────────────────────────────────────────────
class MultiScaleDiscriminator(nn.Module):
    """
    Two PatchGAN discriminators operating at different scales.

    Scale 1: full resolution  → catches fine rain streaks
    Scale 2: 2× downsampled  → catches large-scale haze / artifacts

    Rain100H has both fine streaks and dense haze-like rain,
    so multi-scale discrimination improves training stability.
    """
    def __init__(self, in_channels=6):
        super().__init__()
        self.disc1 = Discriminator(in_channels)   # full scale
        self.disc2 = Discriminator(in_channels)   # half scale
        self.downsample = nn.AvgPool2d(2)

    def forward(self, rainy, target):
        # Full resolution
        out1 = self.disc1(rainy, target)
        # 2× downsampled
        rainy_ds  = self.downsample(rainy)
        target_ds = self.downsample(target)
        out2 = self.disc2(rainy_ds, target_ds)
        return out1, out2


# ─────────────────────────────────────────────
#  MULTI-SCALE LOSS  (for MultiScaleDiscriminator)
# ─────────────────────────────────────────────
class MultiScaleLoss(nn.Module):
    """
    Extended loss for DeeperGenerator + MultiScaleDiscriminator.
    Defaults to MSE + GAN only (stable). Enable perceptual/SSIM explicitly.
    """
    def __init__(self, lambda_adv=0.01, lambda_mse=1.0, lambda_perc=0.0, lambda_ssim=0.0):
        super().__init__()
        self.lambda_adv  = lambda_adv
        self.lambda_mse  = lambda_mse
        self.lambda_perc = lambda_perc
        self.lambda_ssim = lambda_ssim

        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
        self.perc = VGGPerceptualLoss() if lambda_perc > 0 else None
        self.ssim = SSIMLoss()          if lambda_ssim > 0 else None

    def generator_loss(self, disc_fake_outs, fake_img, real_img):
        """disc_fake_outs: tuple (out1, out2) from MultiScaleDiscriminator."""
        adv_loss = 0.0
        for out in disc_fake_outs:
            real_labels = torch.ones_like(out)
            adv_loss += self.bce(out, real_labels)
        adv_loss /= len(disc_fake_outs)

        mse_loss = self.mse(fake_img, real_img)
        total = self.lambda_adv * adv_loss + self.lambda_mse * mse_loss
        if self.lambda_perc > 0 and self.perc is not None:
            total = total + self.lambda_perc * self.perc(fake_img, real_img)
        if self.lambda_ssim > 0 and self.ssim is not None:
            total = total + self.lambda_ssim * self.ssim(fake_img, real_img)
        return total

    def discriminator_loss(self, disc_real_outs, disc_fake_outs):
        """Both args: tuple (out1, out2) from MultiScaleDiscriminator."""
        loss = 0.0
        for d_real, d_fake in zip(disc_real_outs, disc_fake_outs):
            real_labels = torch.ones_like(d_real)
            fake_labels = torch.zeros_like(d_fake)
            loss += (self.bce(d_real, real_labels) +
                     self.bce(d_fake, fake_labels)) * 0.5
        return loss / len(disc_real_outs)
