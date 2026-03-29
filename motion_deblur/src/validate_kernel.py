#!/usr/bin/env python3
"""validate_kernel.py — Validate kernel estimator on a video."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.kernel_estimation import validate_on_video

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video",    required=True)
    p.add_argument("--subspace", default="models/kernels/psf_subspace.npy")
    p.add_argument("--max_frames", type=int, default=500)
    args = p.parse_args()
    stats = validate_on_video(args.video, args.subspace, args.max_frames)
    print(f"\nKernel Validation Results:")
    for k, v in stats.items():
        print(f"  {k:25s}: {v}")
    print(f"\nTarget: avg_latency_ms ≤ 8ms on CPU")

if __name__ == "__main__":
    main()
