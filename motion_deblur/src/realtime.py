#!/usr/bin/env python3
"""realtime.py — Run deblur pipeline on webcam or video file."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.realtime_pipeline import run_realtime

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--webcam",  action="store_true", help="Use webcam (index 0)")
    p.add_argument("--video",   type=str, default=None, help="Path to video file")
    p.add_argument("--source",  type=str, default=None, help="Source override")
    p.add_argument("--deblur",  type=str, default="models/deblur_net.pt")
    p.add_argument("--yolo",    type=str, default="models/yolov8n.pt")
    p.add_argument("--subspace",type=str, default="models/kernels/psf_subspace.npy")
    p.add_argument("--no_split",action="store_true")
    p.add_argument("--max_frames", type=int, default=0)
    args = p.parse_args()
    source = "0" if args.webcam else (args.video or args.source or "0")
    run_realtime(source=source, deblur_ckpt=args.deblur,
                 yolo_path=args.yolo, subspace=args.subspace,
                 show_split=not args.no_split, max_frames=args.max_frames)

if __name__ == "__main__":
    main()
