# PSCDL 2026 — Persistent Scene Change Detection
## README — Execution Instructions

---

## Requirements

- Python 3.8+
- OpenCV, NumPy, Pillow, SciPy

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## How to Run

### Option 1 — Run on all test videos (recommended for submission)

```bash
python run_pipeline.py
```

This will:
1. Find all `.mp4` files in `test_videos/`
2. Run `generate_mask(p=60, c=90, video_path=...)` on each
3. Save output masks to `Video1/`, `Video2/`, ..., `Video5/`

### Option 2 — Run on a single video

```bash
python solution.py --video_path test_videos/test_1.mp4 --p 60 --c 90
```

### Option 3 — Import and call directly in Python

```python
from solution import generate_mask

generate_mask(p=60, c=90, video_path="test_videos/test_1.mp4")
```

---

## Output Format

For each video, one binary PNG mask is saved **per second** of the video:

```
Video1/
    mask_0001.png   ← mask for second 1
    mask_0002.png   ← mask for second 2
    ...
```

Each mask is the same spatial resolution as the input video frame.
- **White pixels (255)** = persistent change region
- **Black pixels (0)**   = background / no persistent change

---

## Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `p` | Persistence threshold (seconds). Pixel must be continuously foreground for ≥ p seconds to be flagged | 60 |
| `c` | Cooldown / assimilation period (seconds). After c seconds of continuous presence, pixel is assimilated into background and unflagged | 90 |

> **Note:** The implementation does NOT hard-code p or c. Any values passed to `generate_mask()` will be correctly used.

---

## Algorithm Overview

1. **Background Subtraction** — OpenCV `BackgroundSubtractorMOG2` detects foreground pixels per frame
2. **Per-Second Voting** — Frames within each second are majority-voted to produce a stable per-second foreground map
3. **Morphological Cleaning** — Opening + Closing operations remove noise and fill holes
4. **Persistence Tracking** — A continuous-streak counter per pixel tracks how many consecutive seconds it has been foreground
5. **Cooldown Logic** — A total-presence counter per pixel triggers assimilation at `c` seconds, resetting the pixel's counters
6. **Mask Output** — Only pixels with `continuous_streak >= p` AND `total_presence < c` are marked white (255)
