"""
optimize_pipeline.py
────────────────────
Phase 3 optimisation: benchmark the pipeline, optionally export to TensorRT.

Usage:
    python src/optimize_pipeline.py --model models/deblur_net.pt
    python src/optimize_pipeline.py --model models/deblur_net.pt --tensorrt
"""

import argparse
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import torch

from src.deblur_model import DeblurUNet, load_checkpoint
from src.kernel_estimation import MotionKernelEstimator
from src.utils import frame_to_tensor, kernel_to_tensor, AverageMeter, log


def benchmark_pipeline(deblur_ckpt: str,
                        subspace:    str = "models/kernels/psf_subspace.npy",
                        n_warmup:    int = 10,
                        n_bench:     int = 100,
                        resolution:  tuple = (1280, 720)) -> dict:
    """
    Micro-benchmark the full pipeline on random frames.
    Reports per-stage latency and total FPS.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Benchmarking on {device} at {resolution[0]}×{resolution[1]}")

    # Load models
    model = DeblurUNet(pretrained=False).to(device)
    if Path(deblur_ckpt).exists():
        load_checkpoint(model, deblur_ckpt, device)
    model.eval()

    estimator = MotionKernelEstimator.from_subspace(subspace)

    # Synthetic frames
    dummy_frames = [
        np.random.randint(0, 255, (*resolution[::-1], 3), dtype=np.uint8)
        for _ in range(n_warmup + n_bench + 3)
    ]

    t_kernel = AverageMeter("kernel_ms")
    t_deblur = AverageMeter("deblur_ms")
    t_total  = AverageMeter("total_ms")

    # Warm up
    for i in range(n_warmup + 3):
        estimator.push_frame(dummy_frames[i])
        if estimator.ready():
            k = estimator.estimate()
            kt = kernel_to_tensor(k).unsqueeze(0).to(device)
            ft = frame_to_tensor(dummy_frames[i], device)
            with torch.inference_mode():
                _ = model(ft, kt)

    # Benchmark
    if device.type == "cuda":
        torch.cuda.synchronize()

    for i in range(n_warmup, n_warmup + n_bench):
        t0 = time.perf_counter()

        estimator.push_frame(dummy_frames[i])
        if not estimator.ready():
            continue

        t1 = time.perf_counter()
        kernel = estimator.estimate()
        t_kernel.update((time.perf_counter() - t1) * 1000)

        kt = kernel_to_tensor(kernel).unsqueeze(0).to(device)
        ft = frame_to_tensor(dummy_frames[i], device)

        t2 = time.perf_counter()
        with torch.inference_mode():
            if device.type == "cuda":
                torch.cuda.synchronize()
            _ = model(ft, kt)
            if device.type == "cuda":
                torch.cuda.synchronize()
        t_deblur.update((time.perf_counter() - t2) * 1000)

        t_total.update((time.perf_counter() - t0) * 1000)

    fps = 1000.0 / t_total.avg if t_total.avg > 0 else 0

    results = dict(
        device       = str(device),
        resolution   = f"{resolution[0]}×{resolution[1]}",
        n_bench      = n_bench,
        avg_fps      = round(fps, 1),
        avg_total_ms = round(t_total.avg, 1),
        avg_kernel_ms= round(t_kernel.avg, 1),
        avg_deblur_ms= round(t_deblur.avg, 1),
        target_met   = fps >= 28.0,
    )

    log.info("\n── Benchmark Results ───────────────────────────")
    for k, v in results.items():
        log.info(f"  {k:20s}: {v}")
    log.info("─────────────────────────────────────────────────")
    if results["target_met"]:
        log.info("🎯 Target FPS ≥ 28 MET!")
    else:
        log.warning(f"⚠️  FPS {fps:.1f} < 28 target. Consider TensorRT export.")
    return results


def export_torchscript(deblur_ckpt: str,
                        out_path: str = "models/deblur_net_scripted.pt"):
    """Export to TorchScript for faster inference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeblurUNet(pretrained=False).to(device)
    if Path(deblur_ckpt).exists():
        load_checkpoint(model, deblur_ckpt, device)
    model.eval()

    dummy_img    = torch.randn(1, 3, 720, 1280).to(device)
    dummy_kernel = torch.randn(1, 625).to(device)

    try:
        scripted = torch.jit.trace(model, (dummy_img, dummy_kernel))
        scripted.save(out_path)
        log.info(f"TorchScript model saved → {out_path}")
    except Exception as e:
        log.error(f"TorchScript export failed: {e}")


def export_onnx(deblur_ckpt: str,
                out_path: str = "models/deblur_net.onnx",
                opset: int = 17):
    """Export to ONNX for cross-platform deployment."""
    device = torch.device("cpu")
    model = DeblurUNet(pretrained=False).to(device)
    if Path(deblur_ckpt).exists():
        load_checkpoint(model, deblur_ckpt, device)
    model.eval()

    dummy_img    = torch.randn(1, 3, 256, 256)
    dummy_kernel = torch.randn(1, 625)

    try:
        torch.onnx.export(
            model,
            (dummy_img, dummy_kernel),
            out_path,
            input_names  = ["blurry", "kernel"],
            output_names = ["clean"],
            dynamic_axes = {
                "blurry": {0: "batch", 2: "height", 3: "width"},
                "kernel": {0: "batch"},
                "clean":  {0: "batch", 2: "height", 3: "width"},
            },
            opset_version = opset,
        )
        log.info(f"ONNX model saved → {out_path}")
    except Exception as e:
        log.error(f"ONNX export failed: {e}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      type=str, default="models/deblur_net.pt")
    parser.add_argument("--subspace",   type=str, default="models/kernels/psf_subspace.npy")
    parser.add_argument("--n_bench",    type=int, default=100)
    parser.add_argument("--torchscript", action="store_true")
    parser.add_argument("--onnx",        action="store_true")
    args = parser.parse_args()

    # Always benchmark first
    benchmark_pipeline(args.model, args.subspace, n_bench=args.n_bench)

    if args.torchscript:
        export_torchscript(args.model)

    if args.onnx:
        export_onnx(args.model)


if __name__ == "__main__":
    main()
