"""Unit tests for fit.fit_lanes and helpers.

Strategy: synthesize points from known quadratics, run fit, check coefficient
accuracy and rejection-reason wiring.
"""

from __future__ import annotations

import numpy as np

from lane_detect.config import Config
from lane_detect.fit import (
    _fit_lane_edges,
    evaluate_poly,
    evaluate_slope,
    fit_lanes,
)
from lane_detect.types import (
    REJECT_CURVATURE_TOO_LARGE,
    REJECT_NO_POINTS,
    REJECT_Y_SPAN_TOO_SMALL,
    SOURCE_DETECTED,
    SOURCE_MISSING,
    LaneObservation,
)


def _sample_quadratic(a: float, b: float, c: float, y0: int, y1: int, width: int = 0) -> np.ndarray:
    """Build (N, 2) int32 points (x, y) along x = a*y^2 + b*y + c, with optional band width."""
    ys = np.arange(y0, y1 + 1)
    xs = a * ys * ys + b * ys + c
    rng = np.random.default_rng(42)
    if width > 0:
        # Add a band of width `width` so edge polys have something to bracket.
        rows = []
        for offset in (-width, 0, width):
            jitter = rng.normal(0, 0.3, size=ys.shape)
            rows.append(np.stack([xs + offset + jitter, ys], axis=1))
        return np.concatenate(rows, axis=0).astype(np.int32)
    return np.stack([xs.astype(np.int32), ys.astype(np.int32)], axis=1)


def _obs(left: np.ndarray | None, right: np.ndarray | None) -> LaneObservation:
    return LaneObservation(
        left_points=left,
        right_points=right,
        left_source=SOURCE_DETECTED if left is not None else SOURCE_MISSING,
        right_source=SOURCE_DETECTED if right is not None else SOURCE_MISSING,
        frames_left_missing=0 if left is not None else 1,
        frames_right_missing=0 if right is not None else 1,
    )


def test_evaluate_poly_scalar_and_array() -> None:
    coeffs = np.array([0.0, 2.0, 5.0])  # x = 2y + 5
    assert evaluate_poly(coeffs, 3.0) == 11.0
    out = evaluate_poly(coeffs, np.array([0.0, 1.0, 2.0]))
    assert np.allclose(out, [5.0, 7.0, 9.0])


def test_evaluate_slope() -> None:
    coeffs = np.array([0.001, 0.5, 0.0])  # dx/dy = 2*0.001*y + 0.5
    assert evaluate_slope(coeffs, 100.0) == 0.5 + 0.2


def test_fit_recovers_known_quadratic_centerline() -> None:
    left_pts = _sample_quadratic(0.002, -0.3, 100.0, 200, 400)
    right_pts = _sample_quadratic(0.002, -0.3, 250.0, 200, 400)
    cfg = Config(MAX_ABS_A=0.05)  # loosen so the synthetic |a|=0.002 passes
    result = fit_lanes(_obs(left_pts, right_pts), cfg)
    assert result.left_valid and result.right_valid
    assert result.left_poly is not None and result.right_poly is not None
    # Coefficients should be close to the truth.
    assert abs(float(result.left_poly[0]) - 0.002) < 1e-4
    assert abs(float(result.right_poly[2]) - 250.0) < 5.0


def test_none_points_yields_no_points_reject() -> None:
    result = fit_lanes(_obs(None, None), Config())
    assert not result.left_valid and not result.right_valid
    assert result.left_reject_reason == REJECT_NO_POINTS
    assert result.right_reject_reason == REJECT_NO_POINTS


def test_small_y_span_rejected() -> None:
    # 5 points along y in [200, 205] → span = 5, below default MIN_Y_SPAN=30
    pts = _sample_quadratic(0.001, 0.0, 100.0, 200, 205)
    result = fit_lanes(_obs(pts, None), Config())
    assert not result.left_valid
    assert result.left_reject_reason == REJECT_Y_SPAN_TOO_SMALL


def test_overly_curved_rejected() -> None:
    pts = _sample_quadratic(0.5, 0.0, 100.0, 200, 300)  # |a|=0.5 way above MAX_ABS_A=0.01
    result = fit_lanes(_obs(pts, None), Config())
    assert not result.left_valid
    assert result.left_reject_reason == REJECT_CURVATURE_TOO_LARGE


def test_edge_polys_bracket_centerline() -> None:
    """poly_lo / poly_hi should sandwich poly across the y-span."""
    pts = _sample_quadratic(0.001, 0.0, 100.0, 200, 400, width=6)
    poly_lo, poly_hi = _fit_lane_edges(pts, y_bins=20)
    assert poly_lo is not None and poly_hi is not None
    ys = np.linspace(220, 380, 10)
    lo_x = evaluate_poly(poly_lo, ys)
    hi_x = evaluate_poly(poly_hi, ys)
    assert np.all(lo_x < hi_x)


def test_edge_polys_none_when_too_few_bins() -> None:
    pts = _sample_quadratic(0.001, 0.0, 100.0, 200, 205, width=6)
    poly_lo, poly_hi = _fit_lane_edges(pts, y_bins=20)
    # Only ~3 points → fewer than 3 non-empty bins
    assert (poly_lo is None) == (poly_hi is None)


def test_valid_side_has_edge_polys_when_band_present() -> None:
    pts = _sample_quadratic(0.001, 0.0, 100.0, 200, 400, width=6)
    cfg = Config(MAX_ABS_A=0.05)
    result = fit_lanes(_obs(pts, None), cfg)
    assert result.left_valid
    assert result.left_poly_lo is not None
    assert result.left_poly_hi is not None


def test_lo_hi_both_none_or_both_set() -> None:
    """Invariant from design.md §2.5."""
    result = fit_lanes(_obs(None, None), Config())
    assert (result.left_poly_lo is None) == (result.left_poly_hi is None)
    assert (result.right_poly_lo is None) == (result.right_poly_hi is None)
