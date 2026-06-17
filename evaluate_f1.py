"""
evaluate_f1.py
--------------------------------------------------------------------------------
Evaluate the accuracy of our background differencing pipeline using the
VL-CMU-CD dataset, which provides:
  - "t0" (before/reference) images
  - "t1" (after/query) images
  - Binary ground-truth change masks

We treat each image pair as:
  - t0 image  ->  static background
  - t1 image  ->  current frame

Then apply our thresholding + morphological cleaning and compute F1 score.

Usage:
    1. Download VL-CMU-CD dataset ZIP from:
       https://huggingface.co/datasets/Flourish/VL-CMU-CD/resolve/main/VL-CMU-CD-binary255.zip
       Extract to a folder, e.g.: eval_data/VL-CMU-CD-binary255/

    2. Run:
       python evaluate_f1.py --dataset_dir eval_data/VL-CMU-CD-binary255

    The dataset folder should contain subfolders like:
       <dataset_dir>/
         <scene_001>/
           t0/  (reference images)
           t1/  (query images)
           mask/ or GT/ (ground truth binary masks, 255=change, 0=no-change)

    OR with your own custom dataset:
       python evaluate_f1.py --t0_dir path/to/before --t1_dir path/to/after --mask_dir path/to/gt_masks

Notes:
  - Ground truth masks: white (255) = change, black (0) = no change
  - Our predictions:    white (255) = detected change, black (0) = no change
  - Metric: F1 Score = 2 * Precision * Recall / (Precision + Recall)
  - Also reports Precision, Recall, IoU (Jaccard Index)
"""

import cv2
import numpy as np
import os
import sys
import argparse
import glob
from pathlib import Path


# ── Tunable parameters (must match solution.py) ──────────────────────────────
DIFF_THRESHOLD    = 30
FG_VOTE_RATIO     = 0.40
MORPH_KERNEL_SIZE = 7
MORPH_ITERATIONS  = 2
BLUR_KSIZE        = 5


# ─────────────────────────────────────────────────────────────────────────────
# Core detection (same logic as solution.py, adapted for image pairs)
# ─────────────────────────────────────────────────────────────────────────────

def detect_change(bg_img: np.ndarray, query_img: np.ndarray) -> np.ndarray:
    """
    Apply our change detection pipeline to a single image pair.

    Args:
        bg_img    : Background/reference image (BGR or grayscale).
        query_img : Query/current image (BGR or grayscale).

    Returns:
        Binary mask (uint8): 255 = detected change, 0 = no change.
    """
    # Convert to grayscale if needed
    if len(bg_img.shape) == 3:
        bg_gray = cv2.cvtColor(bg_img, cv2.COLOR_BGR2GRAY)
    else:
        bg_gray = bg_img.copy()

    if len(query_img.shape) == 3:
        q_gray = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)
    else:
        q_gray = query_img.copy()

    # Gaussian blur before differencing
    bg_blur = cv2.GaussianBlur(bg_gray, (BLUR_KSIZE, BLUR_KSIZE), 0)
    q_blur  = cv2.GaussianBlur(q_gray,  (BLUR_KSIZE, BLUR_KSIZE), 0)

    # Absolute difference
    diff = cv2.absdiff(q_blur, bg_blur)

    # Threshold
    _, fg = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

    # Morphological cleaning
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  kernel, iterations=MORPH_ITERATIONS)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=MORPH_ITERATIONS)

    return fg


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(pred: np.ndarray, gt: np.ndarray):
    """
    Compute binary segmentation metrics between prediction and ground truth.

    Args:
        pred : uint8 binary mask (255 or 0), predicted.
        gt   : uint8 binary mask (255 or 0), ground truth.

    Returns:
        dict with keys: tp, fp, fn, tn, precision, recall, f1, iou
    """
    pred_bin = (pred > 127).astype(np.uint8)
    gt_bin   = (gt   > 127).astype(np.uint8)

    tp = int(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (gt_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (gt_bin == 1)))
    tn = int(np.sum((pred_bin == 0) & (gt_bin == 0)))

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    iou       = tp / (tp + fp + fn + 1e-8)

    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall, f1=f1, iou=iou)


def compute_global_f1(total_tp, total_fp, total_fn):
    """Compute macro (global) F1 from accumulated TP/FP/FN."""
    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall    = total_tp / (total_tp + total_fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    iou       = total_tp / (total_tp + total_fp + total_fn + 1e-8)
    return precision, recall, f1, iou


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_vl_cmu_pairs(dataset_dir: str):
    """
    Load VL-CMU-CD image pairs from the standard directory structure.

    Expected structure:
      dataset_dir/
        <scene>/
          t0/  *.jpg  (reference)
          t1/  *.jpg  (query)
          mask/ or GT/ or change_label/ *.png (GT masks)

    Returns:
        List of (t0_path, t1_path, mask_path) tuples.
    """
    pairs = []
    dataset_dir = Path(dataset_dir)

    # Find all scene directories
    for scene_dir in sorted(dataset_dir.iterdir()):
        if not scene_dir.is_dir():
            continue

        # Find t0 and t1 directories
        t0_dir = None
        t1_dir = None
        mask_dir = None

        for sub in scene_dir.iterdir():
            name = sub.name.lower()
            if name in ("t0", "before", "ref", "left"):
                t0_dir = sub
            elif name in ("t1", "after", "query", "right"):
                t1_dir = sub
            elif name in ("mask", "gt", "label", "change_label", "ground_truth"):
                mask_dir = sub

        if not all([t0_dir, t1_dir, mask_dir]):
            # Try flat structure: images named t0_*, t1_*, mask_*
            t0_files   = sorted(scene_dir.glob("t0*.jpg")) + sorted(scene_dir.glob("t0*.png"))
            t1_files   = sorted(scene_dir.glob("t1*.jpg")) + sorted(scene_dir.glob("t1*.png"))
            mask_files = sorted(scene_dir.glob("mask*.png")) + sorted(scene_dir.glob("GT*.png"))
            for t0, t1, mask in zip(t0_files, t1_files, mask_files):
                pairs.append((str(t0), str(t1), str(mask)))
            continue

        # Match files by name/index
        t0_files   = sorted(t0_dir.glob("*.jpg"))   + sorted(t0_dir.glob("*.png"))
        t1_files   = sorted(t1_dir.glob("*.jpg"))   + sorted(t1_dir.glob("*.png"))
        mask_files = sorted(mask_dir.glob("*.png"))

        for t0, t1, mask in zip(t0_files, t1_files, mask_files):
            pairs.append((str(t0), str(t1), str(mask)))

    return pairs


def load_custom_pairs(t0_dir: str, t1_dir: str, mask_dir: str):
    """Load image pairs from separate t0/, t1/, mask/ directories."""
    pairs = []
    t0_files   = sorted(Path(t0_dir).glob("*.jpg"))   + sorted(Path(t0_dir).glob("*.png"))
    t1_files   = sorted(Path(t1_dir).glob("*.jpg"))   + sorted(Path(t1_dir).glob("*.png"))
    mask_files = sorted(Path(mask_dir).glob("*.png"))

    for t0, t1, mask in zip(t0_files, t1_files, mask_files):
        pairs.append((str(t0), str(t1), str(mask)))

    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(pairs, save_predictions: bool = False, pred_dir: str = "eval_predictions"):
    """
    Run evaluation over all image pairs and report metrics.

    Args:
        pairs            : List of (t0_path, t1_path, mask_path).
        save_predictions : If True, save predicted masks side-by-side with GT.
        pred_dir         : Directory to save prediction images.

    Returns:
        dict with aggregate metrics.
    """
    if not pairs:
        print("[ERROR] No image pairs found!")
        sys.exit(1)

    if save_predictions:
        Path(pred_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  PSCDL 2026 -- F1 Evaluation")
    print(f"{'='*60}")
    print(f"  Evaluating {len(pairs)} image pairs...")
    print(f"  Params: DIFF_THRESHOLD={DIFF_THRESHOLD}  "
          f"MORPH_KERNEL={MORPH_KERNEL_SIZE}  BLUR={BLUR_KSIZE}")
    print(f"{'='*60}\n")

    total_tp = total_fp = total_fn = 0
    per_image_f1 = []
    errors = []

    for idx, (t0_path, t1_path, mask_path) in enumerate(pairs):
        # Load images
        t0   = cv2.imread(t0_path)
        t1   = cv2.imread(t1_path)
        gt   = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if t0 is None or t1 is None or gt is None:
            errors.append(f"Could not load: {t0_path}")
            continue

        # Resize t1 and gt to match t0 if needed
        if t1.shape[:2] != t0.shape[:2]:
            t1 = cv2.resize(t1, (t0.shape[1], t0.shape[0]))
        if gt.shape[:2] != t0.shape[:2]:
            gt = cv2.resize(gt, (t0.shape[1], t0.shape[0]))

        # Ensure gt is binary (0 or 255)
        _, gt = cv2.threshold(gt, 127, 255, cv2.THRESH_BINARY)

        # Detect change
        pred = detect_change(t0, t1)

        # Compute metrics
        m = compute_metrics(pred, gt)
        per_image_f1.append(m['f1'])
        total_tp += m['tp']
        total_fp += m['fp']
        total_fn += m['fn']

        # Progress
        if (idx + 1) % 100 == 0 or idx < 5:
            g_prec, g_rec, g_f1, g_iou = compute_global_f1(total_tp, total_fp, total_fn)
            print(f"  [{idx+1:4d}/{len(pairs)}]  "
                  f"img_f1={m['f1']:.3f}  "
                  f"running_global_f1={g_f1:.3f}")

        # Optionally save side-by-side comparison
        if save_predictions and idx < 50:
            name = Path(t0_path).stem
            # Create side-by-side: t0 | t1 | GT | prediction
            gt_bgr   = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
            pred_bgr = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)
            # Mark TP=green, FP=red, FN=blue
            gt_bin   = (gt > 127)
            pred_bin = (pred > 127)
            overlay  = t1.copy()
            overlay[gt_bin & pred_bin]   = [0, 200, 0]    # TP: green
            overlay[pred_bin & ~gt_bin]  = [0, 0, 200]    # FP: red
            overlay[gt_bin & ~pred_bin]  = [200, 0, 0]    # FN: blue
            combo = np.hstack([
                cv2.resize(t0,   (320, 240)),
                cv2.resize(t1,   (320, 240)),
                cv2.resize(gt_bgr,   (320, 240)),
                cv2.resize(pred_bgr, (320, 240)),
                cv2.resize(overlay,  (320, 240)),
            ])
            # Add text labels
            for i, label in enumerate(["Reference", "Query", "GT", "Pred", "Overlay(G=TP,R=FP,B=FN)"]):
                cv2.putText(combo, label, (320*i + 5, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imwrite(str(Path(pred_dir) / f"{name}_eval.jpg"), combo)

    # ── Final results ─────────────────────────────────────────────────────────
    g_prec, g_rec, g_f1, g_iou = compute_global_f1(total_tp, total_fp, total_fn)
    mean_f1 = float(np.mean(per_image_f1)) if per_image_f1 else 0.0

    print(f"\n{'='*60}")
    print(f"  EVALUATION RESULTS  ({len(per_image_f1)}/{len(pairs)} pairs evaluated)")
    print(f"{'='*60}")
    print(f"  Global Precision : {g_prec:.4f}  ({g_prec*100:.1f}%)")
    print(f"  Global Recall    : {g_rec:.4f}  ({g_rec*100:.1f}%)")
    print(f"  Global F1 Score  : {g_f1:.4f}  ({g_f1*100:.1f}%)   <- main metric")
    print(f"  Global IoU       : {g_iou:.4f}  ({g_iou*100:.1f}%)")
    print(f"  Mean per-img F1  : {mean_f1:.4f}  ({mean_f1*100:.1f}%)")
    print(f"  Total TP={total_tp:,}  FP={total_fp:,}  FN={total_fn:,}")
    if errors:
        print(f"\n  [WARN] {len(errors)} files could not be loaded.")
    print(f"{'='*60}\n")

    if save_predictions:
        print(f"  Prediction comparisons saved to: {pred_dir}/")
        print(f"  Color key: Green=TP, Red=FP, Blue=FN\n")

    return dict(precision=g_prec, recall=g_rec, f1=g_f1, iou=g_iou,
                mean_per_img_f1=mean_f1, n_pairs=len(per_image_f1))


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PSCDL 2026 -- Evaluate pipeline F1 on VL-CMU-CD or custom dataset"
    )
    parser.add_argument(
        "--dataset_dir", default=None,
        help="Root directory of VL-CMU-CD dataset (has scene subdirs with t0/t1/mask)"
    )
    parser.add_argument(
        "--t0_dir", default=None,
        help="Directory with reference/before images (custom mode)"
    )
    parser.add_argument(
        "--t1_dir", default=None,
        help="Directory with query/after images (custom mode)"
    )
    parser.add_argument(
        "--mask_dir", default=None,
        help="Directory with ground-truth binary masks (custom mode)"
    )
    parser.add_argument(
        "--save_predictions", action="store_true",
        help="Save side-by-side comparison images (first 50 pairs)"
    )
    parser.add_argument(
        "--pred_dir", default="eval_predictions",
        help="Directory to save prediction comparison images (default: eval_predictions)"
    )
    parser.add_argument(
        "--diff_threshold", type=int, default=30,
        help="Pixel difference threshold (default: 30)"
    )
    parser.add_argument(
        "--morph_kernel", type=int, default=7,
        help="Morphological kernel size (default: 7)"
    )
    args = parser.parse_args()

    # Override globals from CLI args
    global DIFF_THRESHOLD, MORPH_KERNEL_SIZE
    DIFF_THRESHOLD    = args.diff_threshold  # noqa: PLW0603
    MORPH_KERNEL_SIZE = args.morph_kernel    # noqa: PLW0603

    # Load pairs
    if args.dataset_dir:
        print(f"Loading VL-CMU-CD dataset from: {args.dataset_dir}")
        pairs = load_vl_cmu_pairs(args.dataset_dir)
    elif args.t0_dir and args.t1_dir and args.mask_dir:
        print(f"Loading custom dataset: t0={args.t0_dir}  t1={args.t1_dir}  mask={args.mask_dir}")
        pairs = load_custom_pairs(args.t0_dir, args.t1_dir, args.mask_dir)
    else:
        parser.print_help()
        print("\n[ERROR] Provide either --dataset_dir OR (--t0_dir + --t1_dir + --mask_dir)")
        sys.exit(1)

    print(f"Found {len(pairs)} image pairs.")
    if len(pairs) == 0:
        print("[ERROR] No pairs found. Check your directory structure.")
        sys.exit(1)

    evaluate(pairs, save_predictions=args.save_predictions, pred_dir=args.pred_dir)


if __name__ == "__main__":
    main()
