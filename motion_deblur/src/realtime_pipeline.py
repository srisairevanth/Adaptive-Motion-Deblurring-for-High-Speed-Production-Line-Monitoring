"""
realtime_pipeline.py
────────────────────
Phase 3: Real-time deblurring + defect detection pipeline.

Architecture:
  Camera/Video → [3-frame buffer] → KernelEstimator (8ms CPU)
                                  → DeblurUNet      (20ms GPU)
                                  → YOLOv8n         (2ms CPU)
                                  → Annotated output

Target: ≥ 28 FPS on RTX 3060 at 720p.

Usage:
    python src/realtime.py --webcam
    python src/realtime.py --video data/conveyor_videos/conveyor_sim.mp4
    python src/batch_deblur.py --input factory_line.mp4 --output clean/
"""

import time
import queue
import threading
from collections import deque
from pathlib import Path
from typing import Optional, Callable

import cv2
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.kernel_estimation import MotionKernelEstimator
from src.deblur_model import DeblurUNet, load_checkpoint
from src.utils import (
    frame_to_tensor, tensor_to_frame, kernel_to_tensor,
    psnr as calc_psnr, AverageMeter, log, ensure_dir
)


# ══════════════════════════════════════════════════════════════════════════════
# Detection wrapper (YOLOv8n)
# ══════════════════════════════════════════════════════════════════════════════

class DefectDetector:
    """
    Thin wrapper around YOLOv8n for industrial defect detection.
    Falls back to a placeholder if ultralytics is not installed.
    """
    def __init__(self, model_path: str = "models/yolov8n.pt",
                 conf: float = 0.35, iou: float = 0.45):
        self.model_path = model_path
        self.conf       = conf
        self.iou        = iou
        self._model     = None
        self._load()

    def _load(self):
        try:
            from ultralytics import YOLO
            self.model_path = self.model_path if Path(self.model_path).exists() else "yolov8n.pt"
            self._model = YOLO(self.model_path)
            log.info(f"YOLOv8n loaded from {self.model_path}")
        except Exception as e:
            log.warning(f"YOLOv8 not available ({e}). Defect detection disabled.")
            self._model = None

    def detect(self, frame: np.ndarray) -> list:
        """
        Run detection on a BGR frame.

        Returns list of dicts:
            {"bbox": [x1,y1,x2,y2], "conf": float, "cls": int, "name": str}
        """
        if self._model is None:
            return []
        try:
            results = self._model(frame, conf=self.conf, iou=self.iou, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    detections.append({
                        "bbox": box.xyxy[0].tolist(),
                        "conf": float(box.conf[0]),
                        "cls":  int(box.cls[0]),
                        "name": r.names[int(box.cls[0])],
                    })
            return detections
        except Exception as e:
            log.debug(f"Detection error: {e}")
            return []

    def annotate(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """Draw detection boxes on frame."""
        out = frame.copy()
        for d in detections:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"{d['name']} {d['conf']:.2f}"
            cv2.putText(out, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return out


# ══════════════════════════════════════════════════════════════════════════════
# Core Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class DeblurPipeline:
    """
    End-to-end deblurring + detection pipeline.

    Args:
        deblur_ckpt:   Path to deblur_net.pt
        yolo_path:     Path to yolov8n.pt
        subspace_path: Path to psf_subspace.npy
        device:        "cuda" or "cpu"

    Usage:
        pipeline = DeblurPipeline(...)
        clean, detections, metrics = pipeline.process_frame(bgr_frame)
    """

    def __init__(self,
                 deblur_ckpt:   str = "models/deblur_net.pt",
                 yolo_path:     str = "models/yolov8n.pt",
                 subspace_path: str = "models/kernels/psf_subspace.npy",
                 device:        str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        log.info(f"[Pipeline] device={self.device}")

        # Phase 1: Kernel estimator
        self.kernel_est = MotionKernelEstimator.from_subspace(subspace_path)

        # Phase 2: Deblur network
        self.deblur_model = DeblurUNet(pretrained=False).to(self.device)
        if Path(deblur_ckpt).exists():
            load_checkpoint(self.deblur_model, deblur_ckpt, self.device)
        else:
            log.warning(f"Deblur checkpoint not found: {deblur_ckpt}. "
                        "Using untrained weights (run training first).")
        self.deblur_model.eval()

        # Phase 3: Defect detector
        self.detector = DefectDetector(yolo_path)

        # Metrics
        self._fps_meter = AverageMeter("fps")
        self._psnr_sum  = 0.0
        self._n_frames  = 0
        self._t_kernel  = AverageMeter("t_kernel_ms")
        self._t_deblur  = AverageMeter("t_deblur_ms")
        self._t_detect  = AverageMeter("t_detect_ms")

    @torch.inference_mode()
    def process_frame(self, frame: np.ndarray,
                      ground_truth: Optional[np.ndarray] = None) -> tuple:
        """
        Full pipeline for a single BGR frame.

        Returns:
            (clean_frame, detections, metrics_dict)
        """
        t_start = time.perf_counter()

        # Phase 1: Kernel estimation
        self.kernel_est.push_frame(frame)
        t1 = time.perf_counter()
        if self.kernel_est.ready():
            kernel = self.kernel_est.estimate()
        else:
            # Not enough frames yet: return original
            return frame, [], {"fps": 0, "psnr": None}
        t_kernel_ms = (time.perf_counter() - t1) * 1000
        self._t_kernel.update(t_kernel_ms)

        # Phase 2: Deblur
        t2 = time.perf_counter()
        blurry_t = frame_to_tensor(frame, self.device)
        kernel_t = kernel_to_tensor(kernel).unsqueeze(0).to(self.device)
        clean_t  = self.deblur_model(blurry_t, kernel_t)
        clean_frame = tensor_to_frame(clean_t)
        t_deblur_ms = (time.perf_counter() - t2) * 1000
        self._t_deblur.update(t_deblur_ms)

        # Phase 3: Detection
        t3 = time.perf_counter()
        detections = self.detector.detect(clean_frame)
        t_detect_ms = (time.perf_counter() - t3) * 1000
        self._t_detect.update(t_detect_ms)

        total_ms = (time.perf_counter() - t_start) * 1000
        fps = 1000.0 / (total_ms + 1e-6)
        self._fps_meter.update(fps)
        self._n_frames += 1

        # Optional PSNR vs ground truth
        frame_psnr = None
        if ground_truth is not None:
            frame_psnr = calc_psnr(clean_frame, ground_truth)
            self._psnr_sum += frame_psnr

        metrics = dict(
            fps          = round(fps, 1),
            avg_fps      = round(self._fps_meter.avg, 1),
            t_kernel_ms  = round(t_kernel_ms, 1),
            t_deblur_ms  = round(t_deblur_ms, 1),
            t_detect_ms  = round(t_detect_ms, 1),
            total_ms     = round(total_ms, 1),
            n_detections = len(detections),
            psnr         = round(frame_psnr, 2) if frame_psnr else None,
            avg_psnr     = round(self._psnr_sum / self._n_frames, 2) if self._n_frames else None,
        )
        return clean_frame, detections, metrics

    def print_summary(self):
        log.info(
            f"\n── Pipeline Summary ────────────────\n"
            f"  Frames processed : {self._n_frames}\n"
            f"  Avg FPS          : {self._fps_meter.avg:.1f}\n"
            f"  Avg Kernel Est.  : {self._t_kernel.avg:.1f} ms\n"
            f"  Avg Deblur       : {self._t_deblur.avg:.1f} ms\n"
            f"  Avg Detection    : {self._t_detect.avg:.1f} ms\n"
            f"  Avg PSNR         : "
            f"{self._psnr_sum / max(1, self._n_frames):.2f} dB\n"
            f"────────────────────────────────────"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Overlay rendering
# ══════════════════════════════════════════════════════════════════════════════

def draw_hud(frame: np.ndarray, metrics: dict,
             show_label: str = "DEBLURRED") -> np.ndarray:
    """Render HUD overlay with FPS, PSNR, and timing bars."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Background bar
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (260, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)

    def txt(text, y, color=(255, 255, 255)):
        cv2.putText(out, text, (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    fps_color = (0, 220, 80) if metrics["fps"] >= 28 else (0, 100, 255)
    txt(f"FPS:      {metrics['fps']:5.1f}", 22, fps_color)
    txt(f"Kernel:   {metrics['t_kernel_ms']:5.1f} ms", 42)
    txt(f"Deblur:   {metrics['t_deblur_ms']:5.1f} ms", 62)
    txt(f"Detect:   {metrics['t_detect_ms']:5.1f} ms", 82)
    if metrics.get("psnr"):
        psnr_col = (0, 220, 80) if metrics["psnr"] >= 31.7 else (255, 160, 0)
        txt(f"PSNR:     {metrics['psnr']:5.2f} dB", 102, psnr_col)

    # Label
    cv2.putText(out, show_label, (w - 160, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 80), 2, cv2.LINE_AA)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# realtime.py entry point  (webcam or video file)
# ══════════════════════════════════════════════════════════════════════════════

def run_realtime(source: str = "0",
                 deblur_ckpt: str = "models/deblur_net.pt",
                 yolo_path:   str = "models/yolov8n.pt",
                 subspace:    str = "models/kernels/psf_subspace.npy",
                 show_split:  bool = True,
                 max_frames:  int = 0):
    """
    Run the full pipeline on webcam (source="0") or a video file.
    Press Q to quit.
    """
    pipeline = DeblurPipeline(deblur_ckpt, yolo_path, subspace)

    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (1280, 720))
        clean, dets, metrics = pipeline.process_frame(frame)
        annotated = pipeline.detector.annotate(clean, dets)
        annotated = draw_hud(annotated, metrics)

        if show_split:
            divider = np.full((720, 4, 3), 128, dtype=np.uint8)
            display = np.concatenate([frame, divider, annotated], axis=1)
        else:
            display = annotated

        cv2.imshow("Deblur Pipeline  [Q=quit]", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        n += 1
        if max_frames and n >= max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()
    pipeline.print_summary()


# ══════════════════════════════════════════════════════════════════════════════
# batch_deblur.py entry point
# ══════════════════════════════════════════════════════════════════════════════

def run_batch(input_path: str,
              output_dir: str,
              deblur_ckpt: str = "models/deblur_net.pt",
              yolo_path:   str = "models/yolov8n.pt",
              subspace:    str = "models/kernels/psf_subspace.npy") -> dict:
    """
    Batch-process a video file: save deblurred frames + detection CSV.
    """
    pipeline  = DeblurPipeline(deblur_ckpt, yolo_path, subspace)
    out_dir   = ensure_dir(output_dir)
    frames_dir = ensure_dir(out_dir / "frames")

    cap    = cv2.VideoCapture(input_path)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_dir / "deblurred.mp4"), fourcc, fps, (w, h))

    all_dets = []
    n = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        clean, dets, metrics = pipeline.process_frame(frame)
        writer.write(clean)
        # Save every 30th frame as PNG
        if n % 30 == 0:
            cv2.imwrite(str(frames_dir / f"frame_{n:05d}.png"), clean)
        for d in dets:
            all_dets.append({"frame": n, **d})
        n += 1

    cap.release()
    writer.release()

    # Save detections CSV
    import csv
    det_path = out_dir / "detections.csv"
    if all_dets:
        with open(det_path, "w", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=all_dets[0].keys())
            writer_csv.writeheader()
            writer_csv.writerows(all_dets)

    pipeline.print_summary()
    return dict(output_video=str(out_dir / "deblurred.mp4"),
                n_frames=n, n_detections=len(all_dets))
