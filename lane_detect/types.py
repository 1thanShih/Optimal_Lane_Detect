"""Pipeline-wide dataclasses and enumerated status constants.

This is the only module every other pipeline module imports for inter-stage
data. Frozen dataclasses enforce that downstream stages cannot mutate upstream
output. Status / reject-reason strings live here as ``Final`` so no module
sprinkles raw string literals across the codebase.

See ``doc/design.md`` §2 (dataclass schemas) and §4 (status / reject enums).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

# --- MeasureResult.status ----------------------------------------------------
STATUS_OK: Final[str] = "ok"
STATUS_LEFT_ONLY_ESTIMATED: Final[str] = "left_only_estimated"
STATUS_RIGHT_ONLY_ESTIMATED: Final[str] = "right_only_estimated"
STATUS_NONE: Final[str] = "none"

MEASURE_STATUSES: Final[frozenset[str]] = frozenset(
    {STATUS_OK, STATUS_LEFT_ONLY_ESTIMATED, STATUS_RIGHT_ONLY_ESTIMATED, STATUS_NONE}
)

# --- SmoothResult.status (superset of MeasureResult.status) ------------------
STATUS_PREDICTED: Final[str] = "predicted"
SMOOTH_STATUSES: Final[frozenset[str]] = MEASURE_STATUSES | {STATUS_PREDICTED}

# --- LaneObservation.*_source ------------------------------------------------
SOURCE_DETECTED: Final[str] = "detected"
SOURCE_MEMORY: Final[str] = "memory"
SOURCE_MISSING: Final[str] = "missing"

OBSERVATION_SOURCES: Final[frozenset[str]] = frozenset(
    {SOURCE_DETECTED, SOURCE_MEMORY, SOURCE_MISSING}
)

# --- FitResult.*_reject_reason -----------------------------------------------
REJECT_NO_POINTS: Final[str] = "no_points"
REJECT_Y_SPAN_TOO_SMALL: Final[str] = "y_span_too_small"
REJECT_CURVATURE_TOO_LARGE: Final[str] = "curvature_too_large"

REJECT_REASONS: Final[frozenset[str]] = frozenset(
    {REJECT_NO_POINTS, REJECT_Y_SPAN_TOO_SMALL, REJECT_CURVATURE_TOO_LARGE}
)


@dataclass(frozen=True)
class FrameContext:
    """A single captured frame with monotonic identity."""

    bgr: np.ndarray
    timestamp: float
    frame_idx: int
    width: int
    height: int


@dataclass(frozen=True)
class PreprocessResult:
    """Per-frame intermediate masks. Values in ``binary`` / mask fields are in {0, 255}."""

    gray: np.ndarray
    binary: np.ndarray
    roi_mask: np.ndarray
    masked_binary: np.ndarray


@dataclass(frozen=True)
class RawDetection:
    """Area-filtered contours; not yet split into left / right."""

    contours: list[np.ndarray]
    areas: list[float]


@dataclass(frozen=True)
class LaneObservation:
    """Per-side classified points with tracker memory state."""

    left_points: np.ndarray | None
    right_points: np.ndarray | None
    left_source: str
    right_source: str
    frames_left_missing: int
    frames_right_missing: int


@dataclass(frozen=True)
class FitResult:
    """Quadratic fit per side, plus optional lane-marking boundary polys for fill drawing.

    ``*_poly`` is the centerline fit used by measure. ``*_poly_lo`` / ``*_poly_hi`` describe
    the inner and outer edges of the lane marking, derived by per-y-bin min_x / max_x —
    visualize uses them to fill a closed lane-region polygon. They are always None together
    and always None when the side is invalid.
    """

    left_poly: np.ndarray | None
    right_poly: np.ndarray | None
    left_valid: bool
    right_valid: bool
    left_y_span: tuple[int, int] | None
    right_y_span: tuple[int, int] | None
    left_reject_reason: str | None
    right_reject_reason: str | None
    left_poly_lo: np.ndarray | None
    left_poly_hi: np.ndarray | None
    right_poly_lo: np.ndarray | None
    right_poly_hi: np.ndarray | None


@dataclass(frozen=True)
class MeasureResult:
    """Per-frame offset/yaw measurement at the car anchor point."""

    offset_px: float | None
    yaw_deg: float | None
    status: str
    lane_width_used: float | None
    lane_width_raw: float | None
    anchor_y: int
    car_x: int


@dataclass(frozen=True)
class SmoothResult:
    """Time-filtered offset/yaw plus predict-mode bookkeeping."""

    offset_px: float | None
    yaw_deg: float | None
    status: str
    predicted: bool
    predict_streak: int


@dataclass(frozen=True)
class RenderInputs:
    """Single argument bundle handed to visualize.render()."""

    frame: FrameContext
    preprocess: PreprocessResult
    observation: LaneObservation
    fit: FitResult
    measure: MeasureResult
    smooth: SmoothResult
    fps: float
