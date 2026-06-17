# Technical Report — PSCDL 2026 Challenge
## Persistent Scene Change Detection Pipeline

---

## 1. Problem Statement

The goal of the PSCDL 2026 Challenge is to develop a pipeline that detects **persistent scene changes** in surveillance video. Specifically:

- A "persistent change" is a foreground encroachment (e.g., a vehicle or object) that remains in the scene continuously for at least **p seconds**.
- Once the object has been present for **c seconds** (cooldown), it is considered assimilated into the background and should **no longer** be flagged.
- The pipeline must output one binary PNG mask per second of video:
  - **White (255)**: persistent change present
  - **Black (0)**: no persistent change

---

## 2. Methodology

### 2.1 Background Subtraction

We use OpenCV's **MOG2 (Mixture of Gaussians v2)** background subtractor:

- **History**: 20 seconds worth of frames — provides a robust initial background model from the clean scene at the start of each video.
- **varThreshold = 25**: Slightly above default (16) to reduce sensitivity to lighting variations and camera noise.
- **detectShadows = False**: Shadow pixels are not classified as foreground, reducing false positives.

MOG2 was chosen over alternatives (KNN, GSOC, LSBP) for its balance of real-time performance and robustness to gradual illumination changes.

### 2.2 Morphological Post-processing

After background subtraction, each frame's foreground mask undergoes morphological cleaning:

1. **Opening** (erosion → dilation, 2 iterations, elliptical kernel 5×5): Removes small noise blobs and thin spurious edges.
2. **Closing** (dilation → erosion, 2 iterations, elliptical kernel 5×5): Fills small holes within foreground objects.

### 2.3 Per-Second Temporal Aggregation

To handle temporal noise at the frame level, frames within each second are aggregated via a **majority vote**:
- A pixel is considered "foreground in second t" if it was classified as foreground in **≥ 40% of frames** within that second.
- This threshold balances sensitivity and specificity for typical surveillance video frame rates.

### 2.4 Persistence and Cooldown Logic

Two per-pixel counters are maintained:

| Counter | Description |
|---------|-------------|
| `continuous_secs` | Number of consecutive seconds the pixel has been foreground. Reset to 0 the instant the pixel goes background. |
| `total_secs_present` | Cumulative foreground presence in seconds. Used to track cooldown. |

**Persistence rule**: A pixel is flagged white if `continuous_secs >= p`.

**Cooldown rule**: A pixel is unflagged (and its counters reset) if `total_secs_present >= c`. This models the assimilation of long-standing objects into the background model.

### 2.5 Output Generation

At each second boundary, the binary mask (0 or 255) is saved as `mask_XXXX.png` where XXXX is the 1-indexed second number. Masks have the same spatial resolution as the input video frame.

---

## 3. Design Decisions

| Decision | Rationale |
|----------|-----------|
| MOG2 over deep learning | Real-time capable; no GPU required; robust to unseen video types |
| 40% majority vote threshold | Reduces temporal jitter while preserving detection sensitivity |
| Morphological cleaning | Eliminates noise without complex object detection |
| No hard-coding of p, c | Fully generic as required by the challenge specification |
| Elliptical kernel | Better matches circular/blob-shaped objects than rectangular kernels |

---

## 4. Limitations

- MOG2 may struggle with very slow-moving objects that gradually merge into the background model.
- Very rapid illumination changes (e.g., day-to-night transitions mid-video) may produce temporary false positives.
- No semantic understanding of the scene — all persistent foreground is treated equally regardless of object type.

---

## 5. Computational Requirements

| Resource | Requirement |
|----------|-------------|
| CPU | Any modern CPU (Intel/AMD) |
| RAM | ~2 GB for HD video |
| GPU | Not required |
| Storage | ~5 MB per minute of video (PNG masks) |
| Processing speed | ~0.5–2× real-time on a standard laptop |

---

## 6. Dependencies

```
opencv-python >= 4.8.0
opencv-contrib-python >= 4.8.0
numpy >= 1.24.0
Pillow >= 9.0.0
scipy >= 1.10.0
```

---

## 7. Reproducibility

All parameters are passed via function arguments. Given the same video and the same `p`, `c` values, the output is **fully deterministic**.

To reproduce results:
```bash
pip install -r requirements.txt
python run_pipeline.py --p 60 --c 90
```
