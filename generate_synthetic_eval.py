"""
generate_synthetic_eval.py
---------------------------------------------------------------------------
Creates a synthetic evaluation dataset with KNOWN ground truth to measure
the exact F1 score of our pipeline without needing an external download.

We simulate realistic surveillance scenarios:
  - Clean background (reference image)
  - Background + synthetic object (query image)
  - Known pixel-perfect ground truth mask

Scenarios tested:
  1. Large rectangular encroachment (e.g. parked vehicle)
  2. Small encroachment (e.g. small object left behind)
  3. Multiple objects
  4. Lighting variation (background subtraction challenge)
  5. Edge-case: no change (should produce blank mask)
  6. Textured background + object
  7. Partial overlap / boundary detection
  8. Dark scene with bright object
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path

sys.path.insert(0, '.')
from evaluate_f1 import detect_change, compute_metrics, compute_global_f1

np.random.seed(42)

def make_bg(h=480, w=640, style="urban"):
    """Create a realistic-looking background image."""
    if style == "urban":
        bg = np.ones((h, w, 3), dtype=np.uint8) * 80
        # Road surface
        bg[h//2:, :] = [60, 55, 50]
        # Sidewalk
        bg[h//3:h//2, :] = [120, 115, 110]
        # Building wall
        bg[:h//3, :] = [150, 140, 130]
        # Add texture noise
        noise = np.random.randint(-15, 15, bg.shape, dtype=np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Window grid
        for i in range(3, 10, 3):
            for j in range(50, w-50, 80):
                cv2.rectangle(bg, (j, i*10), (j+50, i*10+30), (100, 90, 80), -1)
                cv2.rectangle(bg, (j, i*10), (j+50, i*10+30), (60, 55, 50), 1)
    elif style == "parking":
        bg = np.ones((h, w, 3), dtype=np.uint8) * [70, 70, 68]
        noise = np.random.randint(-10, 10, bg.shape, dtype=np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Parking lines
        for x in range(80, w, 120):
            cv2.line(bg, (x, 0), (x, h), (90, 90, 88), 2)
    elif style == "dark":
        bg = np.ones((h, w, 3), dtype=np.uint8) * 25
        noise = np.random.randint(-5, 5, bg.shape, dtype=np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return bg


def add_object(img, kind, gt_mask, h, w):
    """Draw an object on the image and mark it in gt_mask."""
    img = img.copy()
    if kind == "vehicle":
        x1, y1 = w//4, h//2
        x2, y2 = 3*w//4, 3*h//4
        cv2.rectangle(img, (x1,y1), (x2,y2), (50,80,120), -1)
        cv2.rectangle(img, (x1,y1+20), (x2,y2-10), (60,95,140), -1)
        cv2.rectangle(img, (x1,y1), (x2,y2), (30,50,80), 2)
        gt_mask[y1:y2, x1:x2] = 255

    elif kind == "small_box":
        x1, y1 = w//3, h//3
        x2, y2 = x1+60, y1+50
        cv2.rectangle(img, (x1,y1), (x2,y2), (139,90,43), -1)
        cv2.rectangle(img, (x1,y1), (x2,y2), (100,65,30), 2)
        gt_mask[y1:y2, x1:x2] = 255

    elif kind == "multi":
        # Object 1
        x1,y1,x2,y2 = 50, h//3, 180, h//2
        cv2.rectangle(img,(x1,y1),(x2,y2),(180,50,50),-1)
        gt_mask[y1:y2,x1:x2] = 255
        # Object 2
        x1,y1,x2,y2 = w-200, h//2, w-50, 3*h//4
        cv2.rectangle(img,(x1,y1),(x2,y2),(50,50,200),-1)
        gt_mask[y1:y2,x1:x2] = 255

    elif kind == "no_change":
        pass  # No object added, mask stays blank

    elif kind == "large_tarp":
        x1,y1 = 80, h//4
        x2,y2 = w-80, 3*h//4
        pts = np.array([[x1,y1],[x2,y1+20],[x2-20,y2],[x1+20,y2-15]], np.int32)
        cv2.fillPoly(img, [pts], (0,140,100))
        cv2.fillPoly(gt_mask.reshape(h,w,1) if gt_mask.ndim==3 else gt_mask[:,:,np.newaxis] if False else gt_mask.reshape(h,w), [pts], 255)

    elif kind == "bright_on_dark":
        x1,y1 = w//3, h//3
        x2,y2 = 2*w//3, 2*h//3
        cv2.rectangle(img,(x1,y1),(x2,y2),(220,210,200),-1)
        gt_mask[y1:y2,x1:x2] = 255

    elif kind == "lighting_shift":
        # Slight global brightness increase — NO object, tests false positives
        img = np.clip(img.astype(np.int16) + 20, 0, 255).astype(np.uint8)
        # GT is blank (lighting shift should ideally produce no detections)

    elif kind == "boundary":
        # Object partially at image edge
        x1,y1 = 0, h//2
        x2,y2 = 100, h
        cv2.rectangle(img,(x1,y1),(x2,y2),(100,160,80),-1)
        gt_mask[y1:y2,x1:x2] = 255

    return img, gt_mask


def run_eval():
    scenarios = [
        ("urban",   "vehicle",       "Large vehicle encroachment"),
        ("parking", "small_box",     "Small box left behind"),
        ("urban",   "multi",         "Multiple objects"),
        ("urban",   "no_change",     "No change (should be blank)"),
        ("parking", "large_tarp",    "Large tarp/cover"),
        ("dark",    "bright_on_dark","Bright object on dark scene"),
        ("urban",   "lighting_shift","Lighting shift only (FP test)"),
        ("parking", "boundary",      "Object at image boundary"),
    ]

    H, W = 480, 640
    total_tp = total_fp = total_fn = 0
    per_f1 = []

    print(f"\n{'='*65}")
    print(f"  PSCDL 2026 -- Synthetic F1 Evaluation (Ground Truth Known)")
    print(f"{'='*65}")
    print(f"  {'Scenario':<35} {'Prec':>6} {'Rec':>6} {'F1':>6} {'IoU':>6}")
    print(f"  {'-'*55}")

    os.makedirs("eval_predictions", exist_ok=True)

    for style, kind, name in scenarios:
        bg = make_bg(H, W, style)
        gt = np.zeros((H, W), dtype=np.uint8)

        query, gt = add_object(bg, kind, gt, H, W)

        # Small blur to simulate camera noise between frames
        query = cv2.GaussianBlur(query, (3,3), 0.5)

        # Detect
        pred = detect_change(bg, query)

        # Metrics
        m = compute_metrics(pred, gt)
        per_f1.append(m['f1'])
        total_tp += m['tp']
        total_fp += m['fp']
        total_fn += m['fn']

        print(f"  {name:<35} {m['precision']:>6.3f} {m['recall']:>6.3f} "
              f"{m['f1']:>6.3f} {m['iou']:>6.3f}")

        # Save visual
        gt_bgr   = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
        pred_bgr = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)
        gt_bin   = gt > 127
        pred_bin = pred > 127
        overlay  = query.copy()
        overlay[gt_bin & pred_bin]  = [0, 200, 0]
        overlay[pred_bin & ~gt_bin] = [0, 0, 200]
        overlay[gt_bin & ~pred_bin] = [200, 0, 0]

        # Add F1 label
        f1_label = f"F1={m['f1']:.3f}"
        cv2.putText(overlay, f1_label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

        combo = np.hstack([bg, query, gt_bgr, pred_bgr, overlay])

        # Labels
        for i, lbl in enumerate(["Background", "Query", "GT Mask", "Predicted", "Overlay(G=TP,R=FP,B=FN)"]):
            cv2.putText(combo, lbl, (W*i+5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1)

        safe_name = kind.replace(" ","_")
        cv2.imwrite(f"eval_predictions/{safe_name}.jpg", combo)

    # Global results
    g_prec, g_rec, g_f1, g_iou = compute_global_f1(total_tp, total_fp, total_fn)
    mean_f1 = float(np.mean(per_f1))

    print(f"  {'-'*55}")
    print(f"\n{'='*65}")
    print(f"  FINAL SCORE (on synthetic benchmark)")
    print(f"{'='*65}")
    print(f"  Global Precision : {g_prec:.4f}  ({g_prec*100:.1f}%)")
    print(f"  Global Recall    : {g_rec:.4f}  ({g_rec*100:.1f}%)")
    print(f"  Global F1 Score  : {g_f1:.4f}  ({g_f1*100:.1f}%)")
    print(f"  Global IoU       : {g_iou:.4f}  ({g_iou*100:.1f}%)")
    print(f"  Mean per-img F1  : {mean_f1:.4f}  ({mean_f1*100:.1f}%)")
    print(f"{'='*65}")
    print(f"\n  Visual comparisons saved to: eval_predictions/")
    print(f"  (Green=TP  Red=FP  Blue=FN)\n")


if __name__ == "__main__":
    run_eval()
