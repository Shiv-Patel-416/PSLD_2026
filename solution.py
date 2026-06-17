"""
PSCDL 2026 Challenge — Persistent Scene Change Detection Pipeline
Vehant Technologies / Vehant Research Labs

Author  : Team submission
Function: generate_mask(p: int, c: int, video_path: str)

Task:
  Given a surveillance video, generate one binary PNG mask per second of video.
  - White pixels (255) = persistent change region (object present >= p seconds)
  - Black pixels (0)   = background / no persistent change

Algorithm (Static Background Differencing + Temporal Persistence):
  1. Estimate a static background from the first min(30s, p-5s) of video
     (challenge guarantees this segment is free of encroachment).
  2. For every frame, compute absolute difference vs the static background.
  3. Threshold the difference -> binary foreground mask per frame.
  4. Aggregate frames within each second via majority vote.
  5. Morphological opening+closing to remove noise.
  6. Track per-pixel continuous streak (in seconds).
     - continuous_secs >= p  -> pixel is flagged as persistent change.
  7. Track per-pixel total presence (cooldown).
     - total_secs_present >= c -> pixel is assimilated (unflagged, counters reset).
  8. Save one binary PNG mask per second.

Persistence rule:
  A pixel is flagged as "persistent change" only after it has been continuously
  present as foreground for at least `p` seconds.

Cooldown / Assimilation rule:
  Once a pixel has been continuously present for `c` seconds, it is considered
  assimilated into the background and is no longer flagged (mask goes black
  again, counters reset).

Parameters:
  p (int): Persistence threshold in seconds.
  c (int): Cooldown period in seconds.
  video_path (str): Path to the input MP4 video file.
"""

import cv2
import numpy as np
import os
import sys
import time
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Constants / tunables
# ─────────────────────────────────────────────────────────────────────────────
DIFF_THRESHOLD    = 30       # Pixel absolute-difference threshold (out of 255)
FG_VOTE_RATIO     = 0.40     # Fraction of frames/second a pixel must be FG
MORPH_KERNEL_SIZE = 7        # Morphological kernel (pixels)
MORPH_ITERATIONS  = 2        # Morphological operation iterations
BG_SAMPLE_EVERY   = 5        # Sample every Nth frame for BG estimation
BG_WARMUP_SEC     = 20       # Seconds of initial clean video to use for BG model
BLUR_KSIZE        = 5        # Gaussian blur before differencing (noise reduction)


# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

def _get_output_dir(video_path: str) -> Path:
    """Return output directory (sibling of video file's parent directory)."""
    video_stem = Path(video_path).stem           # e.g. "test_1"
    output_dir = Path(video_path).parent.parent / video_stem
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_background_model(video_path: str, fps: float, warmup_sec: int) -> np.ndarray:
    """
    Build a static median background from the first `warmup_sec` seconds of video.
    Samples every BG_SAMPLE_EVERY-th frame for memory efficiency.

    Returns:
        background (np.ndarray): uint8 grayscale background image.
    """
    cap = cv2.VideoCapture(video_path)
    warmup_frames = min(int(warmup_sec * fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    bg_samples = []
    for idx in range(warmup_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if idx % BG_SAMPLE_EVERY == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)
            bg_samples.append(gray.astype(np.float32))

    cap.release()

    if not bg_samples:
        raise RuntimeError("No frames captured for background estimation.")

    # Median is robust to occasional transient objects in the warmup window
    background = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8)
    print(f"  BG model built from {len(bg_samples)} sampled frames "
          f"(first {warmup_sec}s of video).")
    return background


def _get_foreground_mask(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """
    Compute binary foreground mask by differencing frame vs static background.

    Args:
        frame      : BGR frame from video.
        background : uint8 grayscale static background.

    Returns:
        fg_bin (np.ndarray): uint8 binary mask (0 or 1).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)
    diff = cv2.absdiff(gray, background)
    _, fg_bin = cv2.threshold(diff, DIFF_THRESHOLD, 1, cv2.THRESH_BINARY)
    return fg_bin.astype(np.uint8)


def _clean_mask(raw_mask: np.ndarray) -> np.ndarray:
    """
    Morphological cleaning:
      1. Opening  (erosion -> dilation): removes noise / small spurious blobs.
      2. Closing  (dilation -> erosion): fills holes within detected regions.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN,  kernel,
                              iterations=MORPH_ITERATIONS)
    closed = cv2.morphologyEx(opened,   cv2.MORPH_CLOSE, kernel,
                              iterations=MORPH_ITERATIONS)
    return closed


def _save_mask(mask_binary: np.ndarray, output_dir: Path, second_1indexed: int) -> None:
    """Save binary mask (0/255) as mask_XXXX.png."""
    filename = output_dir / f"mask_{second_1indexed:04d}.png"
    cv2.imwrite(str(filename), mask_binary)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def generate_mask(p: int, c: int, video_path: str) -> None:
    """
    Run the persistent scene change detection pipeline on a single video.

    Args:
        p (int): Persistence threshold in seconds. A pixel must be continuously
                 detected as foreground for at least p seconds before being
                 marked as a persistent change (white = 255 in output mask).
        c (int): Cooldown period in seconds. Once a pixel has been continuously
                 present for c seconds it is assimilated into the background and
                 is no longer flagged. Counters reset on assimilation.
        video_path (str): Path to the input video file (.mp4 or compatible).

    Returns:
        None. Masks written to <video_stem>/ directory next to test_videos/.

    Raises:
        FileNotFoundError: If the video file does not exist.
        RuntimeError:      If the video cannot be opened by OpenCV.
    """
    # ── Validate input ────────────────────────────────────────────────────────
    video_path = str(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_secs   = int(total_frames / fps) if fps > 0 else 0

    if fps <= 0:
        raise RuntimeError(f"Invalid FPS ({fps}) for video: {video_path}")

    frames_per_sec = max(1, int(round(fps)))

    print(f"\n{'='*60}")
    print(f"  Video : {os.path.basename(video_path)}")
    print(f"  Size  : {width}x{height}  |  FPS={fps:.2f}  |  Duration={total_secs}s")
    print(f"  Params: p={p}s  c={c}s")
    print(f"{'='*60}")

    output_dir = _get_output_dir(video_path)
    print(f"  Output: {output_dir}")
    cap.release()

    # ── Phase 1: Build static background model ────────────────────────────────
    # Use first BG_WARMUP_SEC seconds (challenge guarantees clean initial segment)
    # Cap warmup at p-5 seconds to stay safely before any possible encroachment
    warmup_sec = min(BG_WARMUP_SEC, max(5, p - 5))
    background = _build_background_model(video_path, fps, warmup_sec)

    # ── Phase 2: Full video processing ───────────────────────────────────────
    cap = cv2.VideoCapture(video_path)

    # Per-pixel state arrays (float32 for accumulation)
    continuous_secs    = np.zeros((height, width), dtype=np.float32)
    total_secs_present = np.zeros((height, width), dtype=np.float32)
    fg_votes           = np.zeros((height, width), dtype=np.int32)

    frame_idx    = 0
    second_idx   = 0      # 0-based index of second currently being filled
    mask_count   = 0
    detection_seconds = 0

    start_time = time.time()
    min_votes  = max(1, int(frames_per_sec * FG_VOTE_RATIO))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Foreground detection ───────────────────────────────────────────
        fg_bin = _get_foreground_mask(frame, background)
        fg_votes += fg_bin

        # ── At each second boundary (or last frame) ────────────────────────
        current_second = frame_idx // frames_per_sec
        is_last_frame  = (frame_idx == total_frames - 1)

        if current_second > second_idx or is_last_frame:

            # Majority vote within this second
            is_fg = (fg_votes >= min_votes).astype(np.uint8) * 255

            # Morphological cleaning
            is_fg_clean = _clean_mask(is_fg)
            is_fg_bin   = (is_fg_clean > 0).astype(np.float32)

            # Update continuous streak counter
            continuous_secs = np.where(
                is_fg_bin > 0,
                continuous_secs + 1.0,
                0.0   # streak resets the moment pixel goes background
            )

            # Update total presence counter (capped at c+1 to avoid overflow)
            total_secs_present = np.where(
                is_fg_bin > 0,
                np.minimum(total_secs_present + 1.0, float(c) + 1.0),
                total_secs_present
            )

            # ── Persistence rule: flag pixel if streak >= p ────────────────
            persistent = (continuous_secs >= float(p))

            # ── Cooldown rule: unfllag and reset when total >= c ───────────
            assimilated = (total_secs_present >= float(c))
            persistent  = persistent & (~assimilated)

            # Reset counters for assimilated pixels so they can be re-detected
            # if the object leaves and a new object enters later
            continuous_secs    = np.where(assimilated, 0.0, continuous_secs)
            total_secs_present = np.where(assimilated, 0.0, total_secs_present)

            # ── Build and save output mask ─────────────────────────────────
            output_mask = persistent.astype(np.uint8) * 255
            _save_mask(output_mask, output_dir, second_idx + 1)
            mask_count += 1

            if np.any(output_mask > 0):
                detection_seconds += 1

            # Reset vote buffer
            fg_votes   = np.zeros((height, width), dtype=np.int32)
            second_idx = current_second

            # Progress logging
            if mask_count <= 5 or mask_count % 60 == 0:
                elapsed = time.time() - start_time
                print(f"  [second {mask_count:4d}/{total_secs}]  "
                      f"detections={detection_seconds}  elapsed={elapsed:.1f}s")

        frame_idx += 1

    cap.release()

    elapsed_total = time.time() - start_time
    print(f"\n  [DONE] {mask_count} masks saved to: {output_dir}")
    print(f"  Seconds with detections (white pixels): {detection_seconds}/{mask_count}")
    print(f"  Total processing time: {elapsed_total:.1f}s\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="PSCDL 2026 -- generate persistent change masks for a single video"
    )
    parser.add_argument("--video_path", required=True, help="Path to the video file")
    parser.add_argument("--p", type=int, default=60,
                        help="Persistence threshold in seconds (default: 60)")
    parser.add_argument("--c", type=int, default=90,
                        help="Cooldown period in seconds (default: 90)")
    args = parser.parse_args()

    generate_mask(p=args.p, c=args.c, video_path=args.video_path)
