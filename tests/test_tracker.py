"""Unit tests for LaneTracker.

Builds synthetic RawDetection sequences (no actual contours, just shape-(N,1,2)
int32 arrays) and asserts state-machine transitions per design.md §4.3.
"""

from __future__ import annotations

import numpy as np

from lane_detect.config import Config
from lane_detect.tracker import LaneTracker
from lane_detect.types import (
    SOURCE_DETECTED,
    SOURCE_MEMORY,
    SOURCE_MISSING,
    RawDetection,
)


def _vertical_bar(x_center: int, y0: int, y1: int, width: int = 8) -> np.ndarray:
    """Synthesize a contour shaped like an OpenCV contour: (N, 1, 2) int32."""
    x_lo = x_center - width // 2
    x_hi = x_center + width // 2
    pts = []
    for y in range(y0, y1 + 1, 2):
        pts.append([x_lo, y])
        pts.append([x_hi, y])
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    return arr


def _detection(*contours: np.ndarray) -> RawDetection:
    return RawDetection(contours=list(contours), areas=[1000.0] * len(contours))


FRAME_W = 320
CFG = Config(MAX_MEMORY_FRAMES=3, OVERLAP_IOU_THRESHOLD=0.1)


def test_first_frame_bisection_assigns_left_and_right() -> None:
    tracker = LaneTracker(CFG)
    left = _vertical_bar(80, 50, 200)
    right = _vertical_bar(240, 50, 200)
    obs = tracker.update(_detection(left, right), FRAME_W)

    assert obs.left_source == SOURCE_DETECTED
    assert obs.right_source == SOURCE_DETECTED
    assert obs.left_points is not None and obs.right_points is not None
    assert obs.frames_left_missing == 0
    assert obs.frames_right_missing == 0
    # Left points cluster on the left half
    assert obs.left_points[:, 0].mean() < FRAME_W / 2
    assert obs.right_points[:, 0].mean() >= FRAME_W / 2


def test_continuity_via_memory_iou_when_both_remain() -> None:
    tracker = LaneTracker(CFG)
    left = _vertical_bar(80, 50, 200)
    right = _vertical_bar(240, 50, 200)
    tracker.update(_detection(left, right), FRAME_W)

    # Frame 2: bars shift slightly; IoU should still match same sides.
    left2 = _vertical_bar(85, 50, 200)
    right2 = _vertical_bar(235, 50, 200)
    obs = tracker.update(_detection(left2, right2), FRAME_W)
    assert obs.left_source == SOURCE_DETECTED
    assert obs.right_source == SOURCE_DETECTED


def test_missing_one_side_goes_to_memory() -> None:
    tracker = LaneTracker(CFG)
    left = _vertical_bar(80, 50, 200)
    right = _vertical_bar(240, 50, 200)
    tracker.update(_detection(left, right), FRAME_W)

    # Right vanishes.
    obs = tracker.update(_detection(_vertical_bar(80, 50, 200)), FRAME_W)
    assert obs.left_source == SOURCE_DETECTED
    assert obs.right_source == SOURCE_MEMORY
    assert obs.right_points is not None  # echo of previous frame
    assert obs.frames_right_missing == 1


def test_memory_expires_into_missing_after_threshold() -> None:
    tracker = LaneTracker(CFG)
    left = _vertical_bar(80, 50, 200)
    right = _vertical_bar(240, 50, 200)
    tracker.update(_detection(left, right), FRAME_W)

    # Right gone for MAX_MEMORY_FRAMES+1 frames. After 1..3 should be memory; on 4th, missing.
    for i in range(1, CFG.MAX_MEMORY_FRAMES + 1):
        obs = tracker.update(_detection(_vertical_bar(80, 50, 200)), FRAME_W)
        assert obs.right_source == SOURCE_MEMORY, f"frame +{i}"
        assert obs.frames_right_missing == i

    # One more frame past threshold.
    obs = tracker.update(_detection(_vertical_bar(80, 50, 200)), FRAME_W)
    assert obs.right_source == SOURCE_MISSING
    assert obs.right_points is None
    assert obs.frames_right_missing == CFG.MAX_MEMORY_FRAMES + 1


def test_recovery_from_memory_back_to_detected() -> None:
    tracker = LaneTracker(CFG)
    tracker.update(
        _detection(_vertical_bar(80, 50, 200), _vertical_bar(240, 50, 200)),
        FRAME_W,
    )
    # Skip one frame.
    obs = tracker.update(_detection(_vertical_bar(80, 50, 200)), FRAME_W)
    assert obs.right_source == SOURCE_MEMORY

    # Right comes back at roughly same location.
    obs = tracker.update(
        _detection(_vertical_bar(80, 50, 200), _vertical_bar(238, 50, 200)),
        FRAME_W,
    )
    assert obs.right_source == SOURCE_DETECTED
    assert obs.frames_right_missing == 0


def test_reset_clears_all_state() -> None:
    tracker = LaneTracker(CFG)
    tracker.update(
        _detection(_vertical_bar(80, 50, 200), _vertical_bar(240, 50, 200)),
        FRAME_W,
    )
    tracker.reset()
    # No memory: zero contours → both missing without going through memory first
    obs = tracker.update(_detection(), FRAME_W)
    assert obs.left_source == SOURCE_MISSING
    assert obs.right_source == SOURCE_MISSING
    assert obs.left_points is None and obs.right_points is None


def test_no_contours_with_prior_history_first_goes_to_memory() -> None:
    tracker = LaneTracker(CFG)
    tracker.update(
        _detection(_vertical_bar(80, 50, 200), _vertical_bar(240, 50, 200)),
        FRAME_W,
    )
    obs = tracker.update(_detection(), FRAME_W)
    assert obs.left_source == SOURCE_MEMORY
    assert obs.right_source == SOURCE_MEMORY


def test_left_right_order_violation_drops_weaker_side() -> None:
    """If the only two contours both fall right of midline, bisection assigns just one side."""
    tracker = LaneTracker(CFG)
    # Both contours on right half — bisection should put one as right, the other unmatched
    obs = tracker.update(
        _detection(_vertical_bar(200, 50, 200), _vertical_bar(280, 50, 200)),
        FRAME_W,
    )
    # The right side should have one of them; left side may go missing.
    assert obs.right_source == SOURCE_DETECTED
    assert obs.left_source == SOURCE_MISSING
