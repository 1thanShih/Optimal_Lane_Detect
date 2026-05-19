"""Unit tests for measure.measure_at_anchor.

Constructs FitResult instances directly with synthetic polynomials to exercise
all four status branches.
"""

from __future__ import annotations

import math

import numpy as np

from lane_detect.config import Config
from lane_detect.measure import measure_at_anchor
from lane_detect.types import (
    STATUS_LEFT_ONLY_ESTIMATED,
    STATUS_NONE,
    STATUS_OK,
    STATUS_RIGHT_ONLY_ESTIMATED,
    FitResult,
)

FRAME_W, FRAME_H = 320, 240


def _poly(a: float, b: float, c: float) -> np.ndarray:
    return np.array([a, b, c], dtype=np.float64)


def _fit(
    left: np.ndarray | None,
    right: np.ndarray | None,
    *,
    span: tuple[int, int] = (50, 200),
) -> FitResult:
    return FitResult(
        left_poly=left,
        right_poly=right,
        left_valid=left is not None,
        right_valid=right is not None,
        left_y_span=span if left is not None else None,
        right_y_span=span if right is not None else None,
        left_reject_reason=None,
        right_reject_reason=None,
        left_poly_lo=None,
        left_poly_hi=None,
        right_poly_lo=None,
        right_poly_hi=None,
    )


def test_both_valid_status_ok_offset_zero_when_centered() -> None:
    # Straight vertical lanes at x=80 and x=240; car_x = W/2 = 160 is exact center.
    left = _poly(0.0, 0.0, 80.0)
    right = _poly(0.0, 0.0, 240.0)
    cfg = Config()
    out = measure_at_anchor(_fit(left, right), cfg, [], FRAME_W, FRAME_H)
    assert out.status == STATUS_OK
    assert out.offset_px == 0.0
    assert out.yaw_deg == 0.0
    assert out.car_x == FRAME_W // 2
    assert out.anchor_y == int(FRAME_H * cfg.ANCHOR_RATIO)
    assert out.lane_width_used is None


def test_both_valid_positive_offset_means_car_right_of_center() -> None:
    # Lanes at x=60 and x=200 → center at 130. car_x=160 → offset = +30 (right of center).
    left = _poly(0.0, 0.0, 60.0)
    right = _poly(0.0, 0.0, 200.0)
    out = measure_at_anchor(_fit(left, right), Config(), [], FRAME_W, FRAME_H)
    assert math.isclose(out.offset_px or 0.0, 30.0, abs_tol=0.01)


def test_yaw_sign_positive_when_lanes_slope_right() -> None:
    # dx/dy > 0 (lane bends right going down)
    left = _poly(0.0, 0.5, 60.0)
    right = _poly(0.0, 0.5, 200.0)
    out = measure_at_anchor(_fit(left, right), Config(), [], FRAME_W, FRAME_H)
    assert (out.yaw_deg or 0.0) > 0.0
    assert math.isclose(out.yaw_deg or 0.0, math.degrees(math.atan(0.5)), abs_tol=0.01)


def test_left_only_estimated_uses_history_mean() -> None:
    left = _poly(0.0, 0.0, 80.0)
    history = [140.0, 140.0, 140.0]  # mean width = 140
    out = measure_at_anchor(_fit(left, None), Config(), history, FRAME_W, FRAME_H)
    assert out.status == STATUS_LEFT_ONLY_ESTIMATED
    # est right = 80 + 140 = 220; center = 150; offset = 160 - 150 = 10
    assert math.isclose(out.offset_px or 0.0, 10.0, abs_tol=0.01)
    assert out.lane_width_used == 140.0


def test_right_only_estimated_uses_history_mean() -> None:
    right = _poly(0.0, 0.0, 240.0)
    history = [140.0, 140.0]
    out = measure_at_anchor(_fit(None, right), Config(), history, FRAME_W, FRAME_H)
    assert out.status == STATUS_RIGHT_ONLY_ESTIMATED
    # est left = 240 - 140 = 100; center = 170; offset = 160 - 170 = -10
    assert math.isclose(out.offset_px or 0.0, -10.0, abs_tol=0.01)


def test_single_side_with_no_history_falls_to_none() -> None:
    left = _poly(0.0, 0.0, 80.0)
    out = measure_at_anchor(_fit(left, None), Config(), [], FRAME_W, FRAME_H)
    assert out.status == STATUS_NONE
    assert out.offset_px is None and out.yaw_deg is None


def test_both_invalid_yields_none() -> None:
    out = measure_at_anchor(_fit(None, None), Config(), [100.0], FRAME_W, FRAME_H)
    assert out.status == STATUS_NONE
    assert out.offset_px is None and out.yaw_deg is None
    assert out.lane_width_used is None


def test_anchor_xy_echoed_in_result() -> None:
    cfg = Config(ANCHOR_RATIO=0.5)
    out = measure_at_anchor(_fit(None, None), cfg, [], 200, 100)
    assert out.car_x == 100  # 200 // 2
    assert out.anchor_y == 50  # int(100 * 0.5)
