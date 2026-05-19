"""End-to-end smoke test: drive main.run with a FakeFrameSource of synthetic frames.

We don't assert anything about the lane-detection result quality here (that's
the visual-verify task). We just confirm the pipeline executes without raising
and that on_frame is called the expected number of times.
"""

from __future__ import annotations

import numpy as np

from lane_detect.capture import FakeFrameSource
from lane_detect.config import Config
from lane_detect.main import build_pipeline, run
from lane_detect.types import FrameContext, SmoothResult


def _synthetic_lane_frame() -> np.ndarray:
    h, w = 240, 320
    img = np.full((h, w, 3), 230, dtype=np.uint8)  # light floor
    # Two dark vertical bars within the ROI (bottom 55%)
    img[110:230, 70:80, :] = 30  # left lane
    img[110:230, 240:250, :] = 30  # right lane
    return img


def test_run_smoke_three_frames() -> None:
    frames = [_synthetic_lane_frame() for _ in range(3)]
    source = FakeFrameSource(frames)
    cfg = Config()
    pipeline = build_pipeline(cfg)

    captured: list[SmoothResult] = []

    def grab(_: FrameContext, __: np.ndarray, smoothed: SmoothResult) -> None:
        captured.append(smoothed)

    run(source, pipeline, cfg, log=False, show_window=False, on_frame=grab)
    assert len(captured) == 3
    # First frame is always "none" (smoother Uninitialized) per design.md §4.4.
    assert captured[0].status == "none"


def test_run_stops_on_empty_source() -> None:
    source = FakeFrameSource([])
    cfg = Config()
    pipeline = build_pipeline(cfg)
    run(source, pipeline, cfg, log=False, show_window=False)  # should return cleanly


def test_image_mode_feeds_at_least_three_frames(tmp_path: object) -> None:
    """Cover the --image path's repeated-feed behavior using build_pipeline+run directly."""
    img = _synthetic_lane_frame()
    source = FakeFrameSource([img.copy() for _ in range(5)])
    cfg = Config()
    pipeline = build_pipeline(cfg)
    seen: list[SmoothResult] = []
    run(
        source,
        pipeline,
        cfg,
        log=False,
        show_window=False,
        on_frame=lambda _f, _a, s: seen.append(s),
    )
    assert len(seen) == 5
