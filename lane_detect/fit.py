"""Quadratic centerline fit + lane-marking edge polynomials.

Each side produces:
  * a centerline polynomial ``x = a*y^2 + b*y + c`` for measure(),
  * two boundary polynomials ``poly_lo``/``poly_hi`` (per-y-bin min_x / max_x)
    that visualize uses to fill a closed lane-region polygon.

Rejection rules (per side):
  * No points (or None)       → ``valid=False, reason="no_points"``
  * y-span < cfg.MIN_Y_SPAN   → ``valid=False, reason="y_span_too_small"``
  * |a| > cfg.MAX_ABS_A       → ``valid=False, reason="curvature_too_large"``

Pure functions only — no class state, no cv2.
"""

from __future__ import annotations

import warnings

import numpy as np

from lane_detect.config import Config
from lane_detect.types import (
    REJECT_CURVATURE_TOO_LARGE,
    REJECT_NO_POINTS,
    REJECT_Y_SPAN_TOO_SMALL,
    FitResult,
    LaneObservation,
)


def evaluate_poly(coeffs: np.ndarray, y: float | np.ndarray) -> np.ndarray:
    """Evaluate ``x = a*y^2 + b*y + c`` at a scalar or array of y values."""
    a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    y_arr = np.asarray(y, dtype=np.float64)
    return a * y_arr * y_arr + b * y_arr + c


def evaluate_slope(coeffs: np.ndarray, y: float) -> float:
    """Return ``dx/dy = 2*a*y + b`` (analytic derivative)."""
    a, b = float(coeffs[0]), float(coeffs[1])
    return 2.0 * a * y + b


def _fit_one_side(
    points: np.ndarray | None,
    cfg: Config,
) -> tuple[np.ndarray | None, bool, tuple[int, int] | None, str | None]:
    """Fit one side. Returns (poly, valid, y_span, reject_reason)."""
    if points is None or len(points) == 0:
        return None, False, None, REJECT_NO_POINTS

    xs = points[:, 0].astype(np.float64)
    ys = points[:, 1].astype(np.float64)
    y_min = int(ys.min())
    y_max = int(ys.max())
    if y_max - y_min < cfg.MIN_Y_SPAN:
        return None, False, (y_min, y_max), REJECT_Y_SPAN_TOO_SMALL

    with warnings.catch_warnings():
        # Suppress numpy's RankWarning for degenerate (perfectly-linear) point sets;
        # the curvature check below + reject_reason logic handles such cases.
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        coeffs = np.polyfit(ys, xs, cfg.POLY_DEGREE).astype(np.float64)
    # ``polyfit`` returns higher-order coefficients first → [a, b, c] for deg=2.
    if abs(float(coeffs[0])) > cfg.MAX_ABS_A:
        return None, False, (y_min, y_max), REJECT_CURVATURE_TOO_LARGE

    return coeffs, True, (y_min, y_max), None


def _fit_lane_edges(
    points: np.ndarray,
    y_bins: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """For each of ``y_bins`` equal-height bins, take min_x and max_x.

    Fit two quadratics (lo, hi). Returns (None, None) if fewer than 3 non-empty
    bins (under-constrained for deg-2 polyfit).
    """
    xs = points[:, 0].astype(np.float64)
    ys = points[:, 1].astype(np.float64)
    y_min = float(ys.min())
    y_max = float(ys.max())
    if y_max - y_min < 1.0 or y_bins < 3:
        return None, None

    edges = np.linspace(y_min, y_max, y_bins + 1)
    bin_idx = np.clip(np.digitize(ys, edges) - 1, 0, y_bins - 1)

    y_centers: list[float] = []
    lo_x: list[float] = []
    hi_x: list[float] = []
    for b in range(y_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        y_centers.append(float((edges[b] + edges[b + 1]) / 2.0))
        lo_x.append(float(xs[mask].min()))
        hi_x.append(float(xs[mask].max()))

    if len(y_centers) < 3:
        return None, None

    yc = np.asarray(y_centers, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        poly_lo = np.polyfit(yc, np.asarray(lo_x, dtype=np.float64), 2).astype(np.float64)
        poly_hi = np.polyfit(yc, np.asarray(hi_x, dtype=np.float64), 2).astype(np.float64)
    return poly_lo, poly_hi


def fit_lanes(obs: LaneObservation, cfg: Config) -> FitResult:
    """Fit quadratic centerline + edge polynomials for each side."""
    left_poly, left_valid, left_span, left_reason = _fit_one_side(obs.left_points, cfg)
    right_poly, right_valid, right_span, right_reason = _fit_one_side(obs.right_points, cfg)

    left_lo: np.ndarray | None = None
    left_hi: np.ndarray | None = None
    right_lo: np.ndarray | None = None
    right_hi: np.ndarray | None = None
    if left_valid and obs.left_points is not None:
        left_lo, left_hi = _fit_lane_edges(obs.left_points, cfg.EDGE_Y_BINS)
    if right_valid and obs.right_points is not None:
        right_lo, right_hi = _fit_lane_edges(obs.right_points, cfg.EDGE_Y_BINS)

    return FitResult(
        left_poly=left_poly,
        right_poly=right_poly,
        left_valid=left_valid,
        right_valid=right_valid,
        left_y_span=left_span,
        right_y_span=right_span,
        left_reject_reason=left_reason,
        right_reject_reason=right_reason,
        left_poly_lo=left_lo,
        left_poly_hi=left_hi,
        right_poly_lo=right_lo,
        right_poly_hi=right_hi,
    )
