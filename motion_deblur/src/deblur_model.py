"""
deblur_model.py
───────────────
Phase 2: Kernel-Conditioned U-Net Deblurring Network.

Architecture:
  ┌─ Encoder ─── ResNet-34 (pretrained ImageNet)
  │              Extracts multi-scale features at 4 resolutions
  │
  ├─ Kernel Embedding ─── Linear(625 → 128)
  │                        FiLM (Feature-wise Linear Modulation) injection
  │
  └─ Decoder ──── U-Net style with skip connections
                  FiLM conditioning at every decoder block
                  Final sigmoid activation → clean image [0,1]

Loss: 0.6 × Perceptual(VGG-16) + 0.3 × L1 + 0.1 × SSIM

Target: val_psnr ≥ 31.7 dB, SSIM ≥ 0.93
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# FiLM Conditioning (Feature-wise Linear Modulation)
# ══════════════════════════════════════════════════════════════════════════════

class FiLMLayer(nn.Module):
    """
    Conditionally scale and shift feature maps using a kernel embedding.
    Allows the network to adapt to the specific blur kernel.

    y = gamma(embedding) * x + beta(embedding)
    """
    def __init__(self, n_channels: int, embed_dim: int = 128):
        super().__init__()
        self.gamma_fc = nn.Linear(embed_dim, n_channels)
        self.beta_fc  = nn.Linear(embed_dim, n_channels)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)   embedding: (B, embed_dim)
        gamma = self.gamma_fc(embedding).view(-1, x.size(1), 1, 1) + 1.0   # residual init
        beta  = self.beta_fc(embedding).view(-1, x.size(1), 1, 1)
        return gamma * x + beta


# ══════════════════════════════════════════════════════════════════════════════
# Decoder Block
# ══════════════════════════════════════════════════════════════════════════════

class DecoderBlock(nn.Module):
    """
    Single U-Net decoder step:
      Upsample → Concat skip → Conv → BN → ReLU → FiLM → Conv → BN → ReLU
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 embed_dim: int = 128):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.film = FiLMLayer(out_ch, embed_dim)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor,
                emb: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dims differ (robustness)
        if x.shape != skip.shape:
            x = F.pad(x, [0, skip.shape[3] - x.shape[3],
                          0, skip.shape[2] - x.shape[2]])
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        x = self.film(x, emb)
        x = self.conv2(x)
        return x


# ══════════════════════════════════════════════════════════════════════════════
# Kernel Embedding Module
# ══════════════════════════════════════════════════════════════════════════════

class KernelEmbedding(nn.Module):
    """
    Embed a flattened 25×25 PSF kernel into a 128-D conditioning vector.
    Uses a small MLP for richer encoding than a single linear layer.
    """
    def __init__(self, kernel_size: int = 25, embed_dim: int = 128):
        super().__init__()
        flat = kernel_size * kernel_size   # 625
        self.net = nn.Sequential(
            nn.Linear(flat, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, kernel: torch.Tensor) -> torch.Tensor:
        # kernel: (B, 625) or (B, 25, 25)
        if kernel.dim() > 2:
            kernel = kernel.view(kernel.size(0), -1)
        return self.net(kernel)


# ══════════════════════════════════════════════════════════════════════════════
# Main DeblurUNet
# ══════════════════════════════════════════════════════════════════════════════

class DeblurUNet(nn.Module):
    """
    Kernel-Conditioned U-Net Deblurring Network.

    Input:
        blurry: (B, 3, H, W) float32 in [0, 1]
        kernel: (B, 625)     float32 flattened PSF

    Output:
        clean:  (B, 3, H, W) float32 in [0, 1]
    """

    def __init__(self, pretrained: bool = True, embed_dim: int = 128):
        super().__init__()

        # ── Encoder: ResNet-34 backbone ──────────────────────────────────────
        backbone = models.resnet34(
            weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # /2  64ch
        self.pool = backbone.maxpool                                              # /4
        self.enc1 = backbone.layer1    # /4   64ch
        self.enc2 = backbone.layer2    # /8  128ch
        self.enc3 = backbone.layer3    # /16 256ch
        self.enc4 = backbone.layer4    # /32 512ch

        # ── Bottleneck ───────────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # ── Kernel Embedding ─────────────────────────────────────────────────
        self.kernel_embed = KernelEmbedding(kernel_size=25, embed_dim=embed_dim)

        # ── Decoder (with skip connections) ──────────────────────────────────
        # (in_ch, skip_ch, out_ch)
        self.dec4 = DecoderBlock(512, 256, 256, embed_dim)   # /32 → /16
        self.dec3 = DecoderBlock(256, 128, 128, embed_dim)   # /16 → /8
        self.dec2 = DecoderBlock(128,  64,  64, embed_dim)   # /8  → /4
        self.dec1 = DecoderBlock( 64,  64,  32, embed_dim)   # /4  → /2
        self.up_final = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # ── Output head ──────────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid(),
        )

    def forward(self, blurry: torch.Tensor,
                kernel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            blurry: (B, 3, H, W)   — blurry input frame
            kernel: (B, 625)       — flattened PSF
        Returns:
            clean:  (B, 3, H, W)   — deblurred output
        """
        emb = self.kernel_embed(kernel)          # (B, 128)

        # Encoder
        s0 = self.enc0(blurry)                   # (B,  64, H/2,  W/2)
        s1 = self.enc1(self.pool(s0))            # (B,  64, H/4,  W/4)
        s2 = self.enc2(s1)                       # (B, 128, H/8,  W/8)
        s3 = self.enc3(s2)                       # (B, 256, H/16, W/16)
        s4 = self.enc4(s3)                       # (B, 512, H/32, W/32)
        b  = self.bottleneck(s4)

        # Decoder
        d4 = self.dec4(b,  s3, emb)
        d3 = self.dec3(d4, s2, emb)
        d2 = self.dec2(d3, s1, emb)
        d1 = self.dec1(d2, s0, emb)
        out = self.up_final(d1)
        out = self.head(out)

        # Residual shortcut: output = input + correction (clamped)
        out = (blurry + out).clamp(0, 1) * 0.5 + out * 0.5
        return out.clamp(0, 1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# Loss Functions
# ══════════════════════════════════════════════════════════════════════════════

class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG-16 feature maps (relu2_2 and relu3_3).
    Encourages perceptually sharp reconstruction beyond pixel-level L1.
    """
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        features = list(vgg.features.children())
        self.slice1 = nn.Sequential(*features[:9])    # relu2_2
        self.slice2 = nn.Sequential(*features[9:16])  # relu3_3
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred   = self._normalise(pred)
        target = self._normalise(target)
        loss   = 0.0
        for net in [self.slice1, self.slice2]:
            pred   = net(pred)
            target = net(target)
            loss  += F.l1_loss(pred, target)
        return loss


class SSIMLoss(nn.Module):
    """Differentiable SSIM loss (1 - SSIM, so minimising = maximising SSIM)."""
    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size
        k = self._gaussian_kernel(window_size, 1.5)
        self.register_buffer("kernel",
                             k.unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1))

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        return g.outer(g)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        pad = self.window_size // 2

        def gauss(x):
            return F.conv2d(x, self.kernel, padding=pad, groups=3)

        mu1, mu2     = gauss(pred), gauss(target)
        mu1sq, mu2sq = mu1 * mu1, mu2 * mu2
        sigma1sq     = gauss(pred   * pred)   - mu1sq
        sigma2sq     = gauss(target * target) - mu2sq
        sigma12      = gauss(pred   * target) - mu1 * mu2

        num = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
        den = (mu1sq + mu2sq + C1) * (sigma1sq + sigma2sq + C2)
        ssim_map = num / (den + 1e-8)
        return 1.0 - ssim_map.mean()


class DeblurLoss(nn.Module):
    """
    Combined loss:  0.6 × Perceptual + 0.3 × L1 + 0.1 × SSIM
    """
    def __init__(self, w_perceptual=0.6, w_l1=0.3, w_ssim=0.1):
        super().__init__()
        self.perceptual  = VGGPerceptualLoss()
        self.ssim        = SSIMLoss()
        self.w_perceptual = w_perceptual
        self.w_l1        = w_l1
        self.w_ssim      = w_ssim

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        l_perc = self.perceptual(pred, target)
        l_l1   = F.l1_loss(pred, target)
        l_ssim = self.ssim(pred, target)
        total  = (self.w_perceptual * l_perc +
                  self.w_l1        * l_l1   +
                  self.w_ssim      * l_ssim)
        return total, dict(perceptual=l_perc.item(),
                           l1=l_l1.item(),
                           ssim=l_ssim.item(),
                           total=total.item())


# ══════════════════════════════════════════════════════════════════════════════
# Model loading helpers
# ══════════════════════════════════════════════════════════════════════════════

def build_model(pretrained_backbone: bool = True,
                device: Optional[torch.device] = None) -> DeblurUNet:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeblurUNet(pretrained=pretrained_backbone).to(device)
    n_params = model.count_parameters()
    print(f"[DeblurUNet] Parameters: {n_params:,}  |  Device: {device}")
    return model


def load_checkpoint(model: DeblurUNet, checkpoint_path: str,
                    device: Optional[torch.device] = None) -> dict:
    """Load model weights from a checkpoint file."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"[DeblurUNet] Loaded checkpoint from {checkpoint_path}  "
          f"(epoch={ckpt.get('epoch', '?')}, val_psnr={ckpt.get('val_psnr', '?'):.2f})")
    return ckpt
