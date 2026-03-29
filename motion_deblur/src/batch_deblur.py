#!/usr/bin/env python3
"""batch_deblur.py — Batch-process a video file."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.realtime_pipeline import run_batch

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input",   required=True, help="Input video path")
    p.add_argument("--output",  required=True, help="Output directory")
    p.add_argument("--deblur",  default="models/deblur_net.pt")
    p.add_argument("--yolo",    default="models/yolov8n.pt")
    p.add_argument("--subspace",default="models/kernels/psf_subspace.npy")
    args = p.parse_args()
    info = run_batch(args.input, args.output,
                     args.deblur, args.yolo, args.subspace)
    print(f"\n✅ Batch complete: {info}")

if __name__ == "__main__":
    main()
