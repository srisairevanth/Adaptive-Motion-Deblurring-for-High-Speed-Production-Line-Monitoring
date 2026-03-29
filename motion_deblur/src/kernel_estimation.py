"""
kernel_estimation.py
────────────────────
Phase 1: Motion Kernel (PSF) Estimation from a 3-frame temporal window.

Pipeline:
  1. Select the sharpest reference frame (Laplacian variance).
  2. Estimate dense optical flow (Lucas-Kanade) between adjacent frames.
  3. Project flow statistics onto a pre-built PSF subspace (625 basis kernels).
  4. Return the best-matching 25×25 PSF kernel.

Target metric: Kernel IoU ≥ 0.92
Latency target: ≤ 8 ms on CPU
"""

import cv2
import numpy as np
import time
from pathlib import Path
from typing import List, Optional, Tuple
from collections import deque

from src.utils import (
    laplacian_var, build_psf_subspace, load_psf_subspace,
    recon_error, generate_linear_psf, log
)


# ══════════════════════════════════════════════════════════════════════════════
# Lucas-Kanade Optical Flow Wrapper
# ══════════════════════════════════════════════════════════════════════════════

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)

FEATURE_PARAMS = dict(
    maxCorners=200,
    qualityLevel=0.01,
    minDistance=7,
    blockSize=7,
)


def estimate_optical_flow(frame_prev: np.ndarray,
                           frame_next: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sparse LK optical flow between two BGR frames.

    Returns:
        motion_vectors: (N, 2) array of (dx, dy) displacements
        good_points:    (N, 2) array of source point coordinates
    """
    gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
    gray_next = cv2.cvtColor(frame_next, cv2.COLOR_BGR2GRAY)

    p0 = cv2.goodFeaturesToTrack(gray_prev, mask=None, **FEATURE_PARAMS)
    if p0 is None or len(p0) < 10:
        # Fallback: grid-based points
        h, w = gray_prev.shape
        xs, ys = np.meshgrid(np.linspace(w*0.1, w*0.9, 10),
                             np.linspace(h*0.1, h*0.9, 10))
        p0 = np.stack([xs.flatten(), ys.flatten()], axis=-1)[:, None, :].astype(np.float32)

    p1, status, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_next, p0, None, **LK_PARAMS)

    good_old = p0[status.flatten() == 1]
    good_new = p1[status.flatten() == 1]
    motion   = good_new - good_old            # (N, 1, 2) → dx, dy
    motion   = motion.reshape(-1, 2)
    return motion, good_old.reshape(-1, 2)


# ══════════════════════════════════════════════════════════════════════════════
# PSF Estimation from Flow
# ══════════════════════════════════════════════════════════════════════════════

def flow_to_psf_params(motion_vectors: np.ndarray,
                        kernel_size: int = 25) -> Tuple[float, int]:
    """
    Summarise motion vectors into a single (angle_deg, length) PSF description.

    Strategy:
      - Median direction (robust to outlier feature tracks)
      - 90th-percentile magnitude (captures max blur, not just mean)
    """
    if len(motion_vectors) == 0:
        return 0.0, 1

    dx = np.median(motion_vectors[:, 0])
    dy = np.median(motion_vectors[:, 1])
    angle_deg = float(np.degrees(np.arctan2(-dy, dx)) % 180)   # image y-flip

    magnitudes = np.linalg.norm(motion_vectors, axis=1)
    length = int(np.clip(np.percentile(magnitudes, 90), 1, kernel_size - 1))
    return angle_deg, length


def estimate_psf_from_flow(motion_vectors: np.ndarray,
                            psf_subspace: np.ndarray,
                            ref: np.ndarray,
                            blurry: np.ndarray,
                            kernel_size: int = 25) -> np.ndarray:
    """
    Given optical-flow motion vectors, find the best PSF in the subspace.

    Args:
        motion_vectors: (N,2) flow displacements
        psf_subspace:   (M, K, K) array of candidate kernels
        ref:            Sharpest reference frame (BGR)
        blurry:         Target blurry frame (BGR)
        kernel_size:    K (25)

    Returns:
        Best-matching PSF kernel (K×K float32)
    """
    # Estimate angle & length from flow → pick nearest ~20 subspace candidates
    angle_est, length_est = flow_to_psf_params(motion_vectors, kernel_size)

    # Pre-filter: only evaluate kernels within ±30° and ±8px of estimate
    n_ang   = 25
    n_len   = 25
    ang_idx = int(round(angle_est / 180.0 * (n_ang - 1)))
    len_idx = max(0, length_est - 1)

    ang_range = range(max(0, ang_idx - 5),  min(n_ang, ang_idx + 6))
    len_range = range(max(0, len_idx - 4),  min(n_len, len_idx + 5))

    best_kernel = None
    best_err    = float("inf")

    # Optimization: preprocess to grayscale float once
    # Optional: downsize by 2 for faster matching, maintaining kernel scale roughly or keep 720p. Let's keep 720p but resize reference & blurry to fit target
    s_ref = cv2.resize(ref, (0, 0), fx=0.25, fy=0.25)
    s_blurry = cv2.resize(blurry, (0, 0), fx=0.25, fy=0.25)
    gray_ref = cv2.cvtColor(s_ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray_blurry = cv2.cvtColor(s_blurry, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    for ai in ang_range:
        for li in len_range:
            idx = ai * n_len + li
            if idx >= len(psf_subspace):
                continue
            # Kernel needs to be resized if image is resized!
            orig_kernel = psf_subspace[idx]
            kernel = cv2.resize(orig_kernel, (0, 0), fx=0.25, fy=0.25)
            kernel /= kernel.sum() + 1e-10
            
            err = recon_error(gray_ref, kernel, gray_blurry)
            if err < best_err:
                best_err    = err
                best_kernel = orig_kernel

    if best_kernel is None:
        best_kernel = generate_linear_psf(angle_est, length_est, kernel_size)

    return best_kernel


# ══════════════════════════════════════════════════════════════════════════════
# Main Estimator Class
# ══════════════════════════════════════════════════════════════════════════════

class MotionKernelEstimator:
    """
    Stateful PSF estimator that maintains a sliding 3-frame window.

    Usage:
        estimator = MotionKernelEstimator.from_subspace("models/kernels/psf_subspace.npy")
        estimator.push_frame(frame)        # call each new frame
        if estimator.ready():
            kernel = estimator.estimate()  # 25×25 numpy array
    """

    def __init__(self, psf_subspace: np.ndarray, kernel_size: int = 25):
        self.psf_subspace = psf_subspace
        self.kernel_size  = kernel_size
        self._window: deque = deque(maxlen=3)
        self._last_kernel: Optional[np.ndarray] = None
        self._timing: List[float] = []

    @classmethod
    def from_subspace(cls, path: str | Path,
                      kernel_size: int = 25) -> "MotionKernelEstimator":
        path = Path(path)
        if path.exists():
            subspace = load_psf_subspace(path)
        else:
            log.warning(f"PSF subspace not found at {path}. Building now …")
            path.parent.mkdir(parents=True, exist_ok=True)
            subspace = build_psf_subspace(n_kernels=625,
                                          size=kernel_size,
                                          save_path=path)
        return cls(subspace, kernel_size)

    def push_frame(self, frame: np.ndarray) -> None:
        """Add a new BGR frame to the sliding window."""
        self._window.append(frame.copy())

    def ready(self) -> bool:
        """True when at least 2 frames are available for flow estimation."""
        return len(self._window) >= 2

    def estimate(self) -> np.ndarray:
        """
        Estimate the PSF from the current window.

        Returns:
            25×25 PSF kernel (numpy float32)
        """
        t0 = time.perf_counter()
        frames = list(self._window)

        # Step 1: Pick sharpest frame as reference
        sharpness = [laplacian_var(f) for f in frames]
        ref_idx   = int(np.argmax(sharpness))
        ref       = frames[ref_idx]
        blurry    = frames[-1]         # most recent frame is the blurry target

        # Step 2: Optical flow (use all consecutive pairs)
        all_motion = []
        for i in range(len(frames) - 1):
            motion, _ = estimate_optical_flow(frames[i], frames[i + 1])
            all_motion.append(motion)

        if all_motion:
            motion_vectors = np.concatenate(all_motion, axis=0)
        else:
            motion_vectors = np.zeros((1, 2), dtype=np.float32)

        # Step 3: Match to PSF subspace
        kernel = estimate_psf_from_flow(
            motion_vectors, self.psf_subspace, ref, blurry, self.kernel_size
        )
        self._last_kernel = kernel

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._timing.append(elapsed_ms)
        if len(self._timing) % 100 == 0:
            log.info(f"[KernelEst] avg latency = {np.mean(self._timing[-100:]):.1f} ms")

        return kernel

    @property
    def last_kernel(self) -> Optional[np.ndarray]:
        return self._last_kernel

    def avg_latency_ms(self) -> float:
        return float(np.mean(self._timing)) if self._timing else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Standalone validation helper
# ══════════════════════════════════════════════════════════════════════════════

def validate_on_video(video_path: str,
                      subspace_path: str = "models/kernels/psf_subspace.npy",
                      max_frames: int = 500) -> dict:
    """
    Run kernel estimator on a video file and report timing statistics.
    Called by: python src/validate_kernel.py --video <path>

    Returns:
        dict with avg_latency_ms, std_latency_ms, n_frames
    """
    estimator = MotionKernelEstimator.from_subspace(subspace_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    n_frames    = 0
    n_estimated = 0
    timings     = []

    while cap.isOpened() and n_frames < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (1280, 720))
        estimator.push_frame(frame)
        n_frames += 1

        if estimator.ready():
            t0 = time.perf_counter()
            kernel = estimator.estimate()
            timings.append((time.perf_counter() - t0) * 1000)
            n_estimated += 1

    cap.release()
    stats = dict(
        avg_latency_ms = float(np.mean(timings)) if timings else 0.0,
        std_latency_ms = float(np.std(timings))  if timings else 0.0,
        n_frames       = n_frames,
        n_estimated    = n_estimated,
    )
    log.info(
        f"Validation complete | frames={n_frames} | "
        f"avg_latency={stats['avg_latency_ms']:.1f}ms | "
        f"std={stats['std_latency_ms']:.1f}ms"
    )
    return stats
