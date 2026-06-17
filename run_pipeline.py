"""
run_pipeline.py
--------------------------------------------------------------------------------
Batch runner for the PSCDL 2026 Challenge.

Runs generate_mask(p=60, c=90, video_path=...) on every .mp4 file found in
the test_videos/ directory and saves output masks to Video1/, Video2/, etc.

Usage:
    python run_pipeline.py

    # Custom p/c values:
    python run_pipeline.py --p 60 --c 90

    # Custom test video folder:
    python run_pipeline.py --video_dir path/to/videos --p 60 --c 90
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

# Import the main pipeline
from solution import generate_mask


def main():
    parser = argparse.ArgumentParser(
        description="PSCDL 2026 -- batch run generate_mask on all test videos"
    )
    parser.add_argument(
        "--video_dir", default="test_videos",
        help="Directory containing .mp4 test videos (default: test_videos)"
    )
    parser.add_argument(
        "--p", type=int, default=60,
        help="Persistence threshold in seconds (default: 60)"
    )
    parser.add_argument(
        "--c", type=int, default=90,
        help="Cooldown period in seconds (default: 90)"
    )
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    if not video_dir.exists():
        print(f"[ERROR] Video directory not found: {video_dir}")
        sys.exit(1)

    # Collect all mp4 files, sorted
    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        videos = sorted(video_dir.glob("*.MP4"))

    if not videos:
        print(f"[ERROR] No .mp4 files found in {video_dir}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  PSCDL 2026 - Persistent Scene Change Detection")
    print(f"{'='*60}")
    print(f"  Found {len(videos)} video(s) in '{video_dir}'")
    print(f"  Parameters: p={args.p}s  c={args.c}s")
    print(f"{'='*60}\n")

    total_start = time.time()

    for idx, video_path in enumerate(videos, start=1):
        video_label = f"Video{idx}"
        print(f"\n[{idx}/{len(videos)}] Processing: {video_path.name} -> {video_label}/")

        # The output directory created by generate_mask uses the video stem name.
        # We then rename it to Video1, Video2, ... for submission format.
        generate_mask(p=args.p, c=args.c, video_path=str(video_path))

        # Rename output folder: video stem (e.g. "test_1") -> "Video1"
        stem_dir  = video_path.parent.parent / video_path.stem
        label_dir = video_path.parent.parent / video_label

        if stem_dir.exists() and stem_dir != label_dir:
            if label_dir.exists():
                shutil.rmtree(label_dir)
            stem_dir.rename(label_dir)
            print(f"  [Renamed] '{stem_dir.name}/' -> '{label_dir.name}/'")

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  [DONE] All {len(videos)} videos processed!")
    print(f"  Total time: {total_elapsed/60:.1f} minutes")
    print(f"{'='*60}\n")

    # Print submission checklist
    print("  Output directories:")
    for idx in range(1, len(videos) + 1):
        d = Path(f"Video{idx}")
        if d.exists():
            n = len(list(d.glob("*.png")))
            print(f"    Video{idx}/  ->  {n} masks")

    print("\n  Next step: ZIP everything and upload to the submission form.")
    print("  Form: https://docs.google.com/forms/d/e/1FAIpQLSfnzcLoq9RqhUqpAWAWxEPVGKlgd2H_lHnNYO2s1vj2obo4EA/viewform\n")


if __name__ == "__main__":
    main()
