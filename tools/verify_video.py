"""Drive the full pipeline against a video, save sampled frames, dump stats.

Usage:
    PYTHONPATH=. .venv/bin/python tools/verify_video.py [video_path]

Writes:
  tools/video_frames/frame_000.png  (first frame)
  tools/video_frames/frame_025.png  (~25% through)
  tools/video_frames/frame_050.png
  tools/video_frames/frame_075.png
  tools/video_frames/frame_last.png

Prints per-status counts and std-dev of offset/yaw across all "ok" frames.
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from lane_detect.capture import FrameSource
from lane_detect.config import Config
from lane_detect.main import build_pipeline, run
from lane_detect.types import FrameContext, SmoothResult


def main(video: str = "ref/test/test.mp4") -> int:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"cannot open {video}", file=sys.stderr)
        return 1
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    sample_idx = {
        0: "000",
        total // 4: "025",
        total // 2: "050",
        (3 * total) // 4: "075",
        total - 2: "last",
    }
    out_dir = Path("tools/video_frames")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    source = FrameSource(video, cfg)
    pipeline = build_pipeline(cfg)

    status_counts: Counter[str] = Counter()
    offsets: list[float] = []
    yaws: list[float] = []
    saved: list[str] = []

    def grab(frame: FrameContext, annotated: np.ndarray, smoothed: SmoothResult) -> None:
        status_counts[smoothed.status] += 1
        if smoothed.status == "ok" and smoothed.offset_px is not None and smoothed.yaw_deg is not None:
            offsets.append(smoothed.offset_px)
            yaws.append(smoothed.yaw_deg)
        if frame.frame_idx in sample_idx:
            tag = sample_idx[frame.frame_idx]
            path = out_dir / f"frame_{tag}.png"
            cv2.imwrite(str(path), annotated)
            saved.append(str(path))

    run(source, pipeline, cfg, log=False, show_window=False, on_frame=grab)

    print(f"\nframes processed: {sum(status_counts.values())}/{total}")
    print(f"status counts: {dict(status_counts)}")
    if len(offsets) >= 2:
        print(f"offset_px:  mean={statistics.mean(offsets):+.2f}  std={statistics.stdev(offsets):.2f}")
    if len(yaws) >= 2:
        print(f"yaw_deg:    mean={statistics.mean(yaws):+.3f}  std={statistics.stdev(yaws):.3f}")
    print("saved frames:")
    for p in saved:
        print(f"  {p}")

    # Sliding-window stability sample (30-frame std) — proxy for spec §8.4.
    if len(offsets) >= 60:
        windowed = [
            statistics.stdev(offsets[i : i + 30]) for i in range(0, len(offsets) - 30, 15)
        ]
        print(
            f"30-frame offset std:  median={statistics.median(windowed):.2f}  "
            f"max={max(windowed):.2f}  min={min(windowed):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "ref/test/test.mp4"))
