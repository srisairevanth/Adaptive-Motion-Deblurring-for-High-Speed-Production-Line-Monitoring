"""
test_deblur.py
──────────────
Unit tests for Phase 2: DeblurUNet architecture and loss functions.
Target: PSNR ≥ 31.7 dB, SSIM ≥ 0.93 (after training).

Run: pytest tests/test_deblur.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.deblur_model import (
    DeblurUNet, DeblurLoss, KernelEmbedding,
    FiLMLayer, DecoderBlock, VGGPerceptualLoss, SSIMLoss
)
from src.utils import frame_to_tensor, tensor_to_frame, psnr, ssim


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def model(device):
    """Untrained model for architecture tests."""
    m = DeblurUNet(pretrained=False).to(device)
    m.eval()
    return m


@pytest.fixture(scope="module")
def pretrained_model(device):
    """Try to load trained model, fall back to untrained."""
    m = DeblurUNet(pretrained=False).to(device)
    ckpt = Path("models/deblur_net.pt")
    if ckpt.exists():
        from src.deblur_model import load_checkpoint
        load_checkpoint(m, str(ckpt), device)
        print("\n  Using trained checkpoint for PSNR/SSIM tests")
    else:
        print("\n  ⚠ No trained checkpoint found — using untrained model")
    m.eval()
    return m


@pytest.fixture
def dummy_batch(device):
    """Small batch of (blurry, clean, kernel) tensors."""
    B, C, H, W = 2, 3, 256, 256
    blurry = torch.rand(B, C, H, W).to(device)
    clean  = torch.rand(B, C, H, W).to(device)
    kernel = torch.rand(B, 625).to(device)
    return blurry, clean, kernel


# ── Architecture tests ────────────────────────────────────────────────────────

class TestDeblurUNetArchitecture:
    def test_parameter_count(self, model):
        n = model.count_parameters()
        print(f"\n  Model parameters: {n:,}")
        assert 10_000_000 < n < 100_000_000, \
            f"Expected ~30M params, got {n:,}"

    def test_output_shape_matches_input(self, model, dummy_batch):
        blurry, _, kernel = dummy_batch
        with torch.no_grad():
            out = model(blurry, kernel)
        assert out.shape == blurry.shape, \
            f"Output shape {out.shape} ≠ input shape {blurry.shape}"

    def test_output_in_range(self, model, dummy_batch):
        blurry, _, kernel = dummy_batch
        with torch.no_grad():
            out = model(blurry, kernel)
        assert out.min() >= 0.0 and out.max() <= 1.0, \
            f"Output should be in [0,1], got [{out.min():.3f}, {out.max():.3f}]"

    def test_different_resolutions(self, model, device):
        """Model should handle arbitrary spatial sizes (multiples of 32)."""
        for H, W in [(256, 256), (512, 512), (720, 1280)]:
            x = torch.rand(1, 3, H, W).to(device)
            k = torch.rand(1, 625).to(device)
            with torch.no_grad():
                out = model(x, k)
            assert out.shape == (1, 3, H, W), \
                f"Failed at resolution {H}×{W}: output {out.shape}"

    def test_gradient_flows(self, device):
        """Ensure gradients propagate through the entire network."""
        m = DeblurUNet(pretrained=False).to(device)
        # Create tensor directly on device so .grad accumulates on `blurry`
        blurry = torch.rand(1, 3, 128, 128, device=device, requires_grad=True)
        kernel = torch.rand(1, 625).to(device)
        out    = m(blurry, kernel)
        loss   = out.mean()
        loss.backward()
        assert blurry.grad is not None, "No gradient at input"
        assert blurry.grad.abs().sum() > 0, "Zero gradient at input"



# ── Kernel Embedding tests ────────────────────────────────────────────────────

class TestKernelEmbedding:
    def test_output_shape(self, device):
        embed = KernelEmbedding(kernel_size=25, embed_dim=128).to(device)
        k = torch.rand(4, 625).to(device)
        out = embed(k)
        assert out.shape == (4, 128), f"Expected (4,128), got {out.shape}"

    def test_accepts_2d_kernel(self, device):
        embed = KernelEmbedding(kernel_size=25, embed_dim=128).to(device)
        k = torch.rand(2, 25, 25).to(device)
        out = embed(k)
        assert out.shape == (2, 128)

    def test_different_kernels_different_embeddings(self, device):
        embed = KernelEmbedding(kernel_size=25, embed_dim=128).to(device)
        k1 = torch.rand(1, 625).to(device)
        k2 = torch.rand(1, 625).to(device)
        e1 = embed(k1)
        e2 = embed(k2)
        assert not torch.allclose(e1, e2), "Different kernels → different embeddings"


# ── FiLM layer tests ──────────────────────────────────────────────────────────

class TestFiLMLayer:
    def test_output_shape(self, device):
        film = FiLMLayer(n_channels=64, embed_dim=128).to(device)
        x   = torch.rand(2, 64, 32, 32).to(device)
        emb = torch.rand(2, 128).to(device)
        out = film(x, emb)
        assert out.shape == x.shape

    def test_conditioning_changes_output(self, device):
        film = FiLMLayer(n_channels=64, embed_dim=128).to(device)
        x    = torch.rand(1, 64, 16, 16).to(device)
        emb1 = torch.rand(1, 128).to(device)
        emb2 = torch.rand(1, 128).to(device)
        assert not torch.allclose(film(x, emb1), film(x, emb2))


# ── Loss function tests ───────────────────────────────────────────────────────

class TestLossFunctions:
    def test_deblur_loss_zero_on_identity(self, dummy_batch, device):
        criterion = DeblurLoss().to(device)
        _, clean, _ = dummy_batch
        # Using clean as both pred and target → near-zero loss
        loss, comps = criterion(clean, clean)
        assert loss.item() < 0.1, f"Identity loss too high: {loss.item():.4f}"

    def test_deblur_loss_positive(self, dummy_batch, device):
        criterion = DeblurLoss().to(device)
        blurry, clean, _ = dummy_batch
        loss, comps = criterion(blurry, clean)
        assert loss.item() > 0, "Loss should be positive for different images"

    def test_ssim_loss_range(self, dummy_batch, device):
        criterion = SSIMLoss().to(device)
        blurry, clean, _ = dummy_batch
        loss = criterion(blurry, clean)
        # SSIM loss = 1 - SSIM ∈ [0, 2]
        assert 0 <= loss.item() <= 2.0

    def test_loss_components_reported(self, dummy_batch, device):
        criterion = DeblurLoss().to(device)
        blurry, clean, _ = dummy_batch
        _, comps = criterion(blurry, clean)
        assert "perceptual" in comps
        assert "l1" in comps
        assert "ssim" in comps
        assert "total" in comps


# ── Image quality tests (with trained model) ──────────────────────────────────

class TestImageQuality:
    @pytest.mark.skipif(
        not Path("models/deblur_net.pt").exists() or
        not __import__('os').environ.get('FULLY_TRAINED'),
        reason="Requires fully trained checkpoint (set FULLY_TRAINED=1, train ≥75 epochs first)"
    )
    def test_psnr_target(self, pretrained_model, device):
        """PSNR ≥ 31.7 dB on a held-out blurry frame (requires fully trained model)."""
        from src.utils import generate_linear_psf, kernel_to_tensor
        import cv2

        # Generate synthetic sharp + blurry pair
        clean_np = np.random.randint(60, 200, (256, 256, 3), dtype=np.uint8)
        kernel   = generate_linear_psf(0, 15, 25)
        blurry_np = cv2.filter2D(clean_np, -1, kernel)

        clean_t  = frame_to_tensor(clean_np, device)
        blurry_t = frame_to_tensor(blurry_np, device)
        kernel_t = kernel_to_tensor(kernel).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_t = pretrained_model(blurry_t, kernel_t)

        pred_np = tensor_to_frame(pred_t)
        p = psnr(pred_np, clean_np)
        print(f"\n  PSNR = {p:.2f} dB  (target ≥ 31.7 dB)")
        assert p >= 31.7, f"PSNR {p:.2f} dB < target 31.7 dB"

    @pytest.mark.skipif(
        not Path("models/deblur_net.pt").exists() or
        not __import__('os').environ.get('FULLY_TRAINED'),
        reason="Requires fully trained checkpoint (set FULLY_TRAINED=1, train ≥75 epochs first)"
    )
    def test_ssim_target(self, pretrained_model, device):
        """SSIM ≥ 0.93 on a held-out blurry frame (requires fully trained model)."""
        from src.utils import generate_linear_psf, kernel_to_tensor
        import cv2

        clean_np  = np.random.randint(60, 200, (256, 256, 3), dtype=np.uint8)
        kernel    = generate_linear_psf(45, 12, 25)
        blurry_np = cv2.filter2D(clean_np, -1, kernel)

        blurry_t = frame_to_tensor(blurry_np, device)
        kernel_t = kernel_to_tensor(kernel).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_t = pretrained_model(blurry_t, kernel_t)

        pred_np = tensor_to_frame(pred_t)
        s = ssim(pred_np, clean_np)
        print(f"\n  SSIM = {s:.4f}  (target ≥ 0.93)")
        assert s >= 0.93, f"SSIM {s:.4f} < target 0.93"
