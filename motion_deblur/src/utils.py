"""
utils.py
────────
Shared utilities: metrics (PSNR, SSIM, IoU), visualisation helpers,
PSF/kernel utilities, and logging helpers.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Tuple, Optional, Union
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("deblur")


# ══════════════════════════════════════════════════════════════════════════════
# Image Quality Metrics
# ══════════════════════════════════════════════════════════════════════════════

def psnr(img1: np.ndarray, img2: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio (higher = better, target ≥ 31.7 dB)."""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(max_val / np.sqrt(mse))


def ssim(img1: np.ndarray, img2: np.ndarray,
         window_size: int = 11, sigma: float = 1.5) -> float:
    """
    Structural Similarity Index Measure (higher = better, target ≥ 0.93).
    Works on HxW or HxWxC uint8/float arrays.
    """
    if img1.ndim == 3:
        # Average SSIM over channels
        return np.mean([
            _ssim_single(img1[..., c].astype(np.float64),
                         img2[..., c].astype(np.float64),
                         window_size, sigma)
            for c in range(img1.shape[2])
        ])
    return _ssim_single(img1.astype(np.float64), img2.astype(np.float64),
                        window_size, sigma)


def _ssim_single(a: np.ndarray, b: np.ndarray,
                 window_size: int, sigma: float) -> float:
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    kernel = _gaussian_kernel(window_size, sigma)
    mu_a = cv2.filter2D(a, -1, kernel)
    mu_b = cv2.filter2D(b, -1, kernel)
    mu_a2, mu_b2, mu_ab = mu_a ** 2, mu_b ** 2, mu_a * mu_b
    sig_a2 = cv2.filter2D(a ** 2, -1, kernel) - mu_a2
    sig_b2 = cv2.filter2D(b ** 2, -1, kernel) - mu_b2
    sig_ab = cv2.filter2D(a * b, -1, kernel) - mu_ab
    num = (2 * mu_ab + C1) * (2 * sig_ab + C2)
    den = (mu_a2 + mu_b2 + C1) * (sig_a2 + sig_b2 + C2)
    return float(np.mean(num / (den + 1e-10)))


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    k = cv2.getGaussianKernel(size, sigma)
    return k @ k.T


def kernel_iou(pred: np.ndarray, gt: np.ndarray,
               threshold: float = 0.1) -> float:
    """
    Intersection-over-Union for PSF kernels (target ≥ 0.92).
    Binarise both kernels at `threshold` × max and compute IoU.
    """
    p = (pred / (pred.max() + 1e-10)) > threshold
    g = (gt   / (gt.max()  + 1e-10)) > threshold
    intersection = np.logical_and(p, g).sum()
    union        = np.logical_or(p,  g).sum()
    return float(intersection / (union + 1e-10))


# ══════════════════════════════════════════════════════════════════════════════
# Laplacian Sharpness
# ══════════════════════════════════════════════════════════════════════════════

def laplacian_var(frame: np.ndarray) -> float:
    """
    Measure image sharpness via Laplacian variance.
    Higher = sharper. Used by kernel estimator to pick reference frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ══════════════════════════════════════════════════════════════════════════════
# PSF / Kernel Utilities
# ══════════════════════════════════════════════════════════════════════════════

def generate_linear_psf(angle_deg: float, length: int,
                         size: int = 25) -> np.ndarray:
    """
    Generate a linear motion PSF (Point Spread Function) for a given
    angle and blur length.

    Args:
        angle_deg: Motion direction in degrees (0 = horizontal right)
        length:    Number of pixels of motion
        size:      Output kernel size (size × size)

    Returns:
        Normalised PSF kernel (size × size, float32)
    """
    kernel = np.zeros((size, size), dtype=np.float32)
    cx, cy = size // 2, size // 2
    angle_rad = np.deg2rad(angle_deg)
    for i in range(length):
        x = int(cx + i * np.cos(angle_rad))
        y = int(cy - i * np.sin(angle_rad))  # image y is flipped
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    s = kernel.sum()
    return kernel / s if s > 0 else kernel


def generate_random_kernel(kernel_size: int = 25) -> np.ndarray:
    """
    Sample a random linear motion kernel.
    Angle uniform in [0, 180), length uniform in [5, 20] pixels.
    """
    angle  = np.random.uniform(0, 180)
    length = np.random.randint(5, min(20, kernel_size))
    return generate_linear_psf(angle, length, kernel_size)



def build_psf_subspace(n_kernels: int = 625,
                        size: int = 25,
                        save_path: Optional[Path] = None) -> np.ndarray:
    """
    Build a PCA-style PSF subspace from systematically sampled linear motion
    kernels (angles × lengths).

    Args:
        n_kernels:  Approximate number of kernels to generate
        size:       Kernel size
        save_path:  If given, save to .npy file

    Returns:
        Array of shape (N, size, size)
    """
    angles  = np.linspace(0, 180, 25, endpoint=False)   # 25 angles
    lengths = np.arange(1, 26)                           # 1–25 px  → 25×25 = 625
    kernels = []
    for ang in angles:
        for lng in lengths:
            k = generate_linear_psf(ang, lng, size)
            kernels.append(k)
    kernels = np.stack(kernels)                          # (625, 25, 25)
    if save_path is not None:
        np.save(save_path, kernels)
        log.info(f"PSF subspace saved → {save_path}  shape={kernels.shape}")
    return kernels


def load_psf_subspace(path: Path) -> np.ndarray:
    """Load a pre-built PSF subspace from disk."""
    kernels = np.load(path)
    log.info(f"PSF subspace loaded ← {path}  shape={kernels.shape}")
    return kernels


def recon_error(gray_ref: np.ndarray, kernel: np.ndarray,
                gray_blurry: np.ndarray) -> float:
    """
    Blind reconstruction error: convolve reference with kernel, compare to blurry.
    Inputs are assumed to be 2D float32 arrays in [0, 1].
    Lower = better kernel match.
    """
    simulated  = cv2.filter2D(gray_ref, -1, kernel)
    return float(np.mean((simulated - gray_blurry) ** 2))


# ══════════════════════════════════════════════════════════════════════════════
# Tensor / Image Conversion
# ══════════════════════════════════════════════════════════════════════════════

def frame_to_tensor(frame: np.ndarray,
                    device: Union[str, torch.device] = "cpu") -> torch.Tensor:
    """BGR uint8 HxWxC → float32 CxHxW tensor in [0,1]."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_frame(t: torch.Tensor) -> np.ndarray:
    """float32 1xCxHxW or CxHxW tensor [0,1] → BGR uint8 HxWxC."""
    t = t.squeeze().clamp(0, 1).cpu().numpy()
    if t.ndim == 3:
        t = t.transpose(1, 2, 0)      # CHW → HWC
    rgb = (t * 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def kernel_to_tensor(kernel: np.ndarray,
                     device: Union[str, torch.device] = "cpu") -> torch.Tensor:
    """25×25 numpy kernel → float32 1D tensor (625,)."""
    return torch.from_numpy(kernel.flatten().astype(np.float32)).to(device)


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════════════════════════════════════

def show_comparison(blurry: np.ndarray, deblurred: np.ndarray,
                    clean: Optional[np.ndarray] = None,
                    title: str = "Deblurring Result",
                    save_path: Optional[Path] = None) -> None:
    """
    Side-by-side visualisation: blurry | deblurred | [ground truth].
    Annotates PSNR and SSIM if ground truth is provided.
    """
    n_cols = 3 if clean is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    panels = [("Blurry Input", blurry), ("Deblurred", deblurred)]
    if clean is not None:
        panels.append(("Ground Truth", clean))

    for ax, (label, img) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if clean is not None and label != "Blurry Input":
            ref = clean if label == "Ground Truth" else clean
            p = psnr(img, ref)
            s = ssim(img, ref)
            label += f"\nPSNR={p:.1f}dB  SSIM={s:.3f}"
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        log.info(f"Comparison saved → {save_path}")
    plt.show()


def plot_kernel(kernel: np.ndarray,
                title: str = "Estimated PSF",
                save_path: Optional[Path] = None) -> None:
    """Visualise a PSF kernel as a heatmap."""
    plt.figure(figsize=(4, 4))
    plt.imshow(kernel, cmap="hot", interpolation="nearest")
    plt.colorbar(label="Intensity")
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()


def make_before_after_gif(frames_blurry: List[np.ndarray],
                           frames_clean: List[np.ndarray],
                           out_path: Path,
                           fps: int = 5) -> None:
    """
    Write a side-by-side before/after GIF or MP4 for demo purposes.
    Requires opencv-python.
    """
    assert len(frames_blurry) == len(frames_clean), "Frame count mismatch"
    h, w = frames_blurry[0].shape[:2]
    out_w = w * 2 + 4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, h))

    for b, c in zip(frames_blurry, frames_clean):
        divider = np.full((h, 4, 3), 80, dtype=np.uint8)
        combined = np.concatenate([b, divider, c], axis=1)
        # Labels
        cv2.putText(combined, "BLURRY",    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 80, 255), 2)
        cv2.putText(combined, "DEBLURRED", (w + 14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 80), 2)
        writer.write(combined)

    writer.release()
    log.info(f"Before/After video saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Misc Helpers
# ══════════════════════════════════════════════════════════════════════════════

class AverageMeter:
    """Running average tracker (for loss, PSNR, etc.)."""
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val   = val
        self.sum  += val * n
        self.count += n
        self.avg   = self.sum / self.count

    def __repr__(self):
        return f"{self.name}: avg={self.avg:.4f} (n={int(self.count)})"


def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
