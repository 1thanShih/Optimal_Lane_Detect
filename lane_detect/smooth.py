"""Time-domain smoother with selectable Kalman / EMA backend.

State machine (per design.md §4.4):

    Uninitialized → Tracking → Predicting → Uninitialized

  * In ``Uninitialized``: every frame emits ``status="none"`` regardless of the
    upstream measure status. On the *first* non-none measurement we initialize
    the filter and stay Uninitialized for one frame (the design's 1-frame
    startup latency is intentional — see §4.4 note).
  * In ``Tracking``: on a non-none upstream measurement we update the filter
    and emit ``status="ok"`` plus the smoothed values. The smoother's status
    deliberately collapses ``"left_only_estimated"`` / ``"right_only_estimated"``
    to ``"ok"`` because both are valid observations from the filter's POV.
  * In ``Predicting``: upstream is ``"none"``. We predict only (no update),
    emit ``status="predicted"`` with the predicted values, bump the streak. If
    ``predict_streak >= MAX_PREDICT_FRAMES``, we reset to Uninitialized and
    emit ``status="none"`` — the safety bound in spec §8.4 (avoid stale
    extrapolation "driving into a wall").

Both backends produce identical ``SmoothResult`` shape so they can be swapped
by ``cfg.SMOOTH_BACKEND`` without touching the rest of the pipeline.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from lane_detect.config import Config
from lane_detect.types import (
    STATUS_NONE,
    STATUS_OK,
    STATUS_PREDICTED,
    MeasureResult,
    SmoothResult,
)


class _ScalarFilter(Protocol):
    """Minimal interface each backend exposes for one scalar channel."""

    def init(self, value: float) -> None: ...
    def predict(self) -> float: ...
    def update(self, measurement: float) -> float: ...
    def reset(self) -> None: ...


class _KalmanScalar:
    """1D constant-position Kalman filter, using filterpy."""

    def __init__(self, q: float, r: float) -> None:
        from filterpy.kalman import KalmanFilter

        self._cls = KalmanFilter
        self._q = q
        self._r = r
        self._kf: Any = self._build()

    def _build(self) -> Any:
        kf = self._cls(dim_x=1, dim_z=1)
        kf.F = np.array([[1.0]])
        kf.H = np.array([[1.0]])
        kf.Q = np.array([[self._q]])
        kf.R = np.array([[self._r]])
        kf.P = np.array([[10.0]])
        kf.x = np.array([[0.0]])
        return kf

    def init(self, value: float) -> None:
        self._kf.x = np.array([[value]])
        self._kf.P = np.array([[1.0]])

    def predict(self) -> float:
        self._kf.predict()
        return float(self._kf.x[0, 0])

    def update(self, measurement: float) -> float:
        self._kf.predict()
        self._kf.update(np.array([[measurement]]))
        return float(self._kf.x[0, 0])

    def reset(self) -> None:
        self._kf = self._build()


class _EMAScalar:
    """Exponential moving average backend; predict() echoes the last value."""

    def __init__(self, alpha: float) -> None:
        self._alpha = alpha
        self._x: float | None = None

    def init(self, value: float) -> None:
        self._x = value

    def predict(self) -> float:
        # In EMA, "predict-only" just echoes the last smoothed value.
        return float(self._x) if self._x is not None else 0.0

    def update(self, measurement: float) -> float:
        if self._x is None:
            self._x = measurement
        else:
            self._x = self._alpha * measurement + (1.0 - self._alpha) * self._x
        return self._x

    def reset(self) -> None:
        self._x = None


def _make_offset_filter(cfg: Config) -> _ScalarFilter:
    if cfg.SMOOTH_BACKEND == "ema":
        return _EMAScalar(cfg.EMA_ALPHA)
    return _KalmanScalar(cfg.KALMAN_Q_OFFSET, cfg.KALMAN_R_OFFSET)


def _make_yaw_filter(cfg: Config) -> _ScalarFilter:
    if cfg.SMOOTH_BACKEND == "ema":
        return _EMAScalar(cfg.EMA_ALPHA)
    return _KalmanScalar(cfg.KALMAN_Q_YAW, cfg.KALMAN_R_YAW)


class LaneSmoother:
    """Manages the per-channel filters and the Uninit/Tracking/Predicting state."""

    _STATE_UNINIT = "uninit"
    _STATE_TRACKING = "tracking"

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._offset_filter = _make_offset_filter(cfg)
        self._yaw_filter = _make_yaw_filter(cfg)
        self._state: str = self._STATE_UNINIT
        self._predict_streak: int = 0

    def reset(self) -> None:
        self._offset_filter.reset()
        self._yaw_filter.reset()
        self._state = self._STATE_UNINIT
        self._predict_streak = 0

    def update(self, meas: MeasureResult) -> SmoothResult:
        has_obs = (
            meas.status != STATUS_NONE
            and meas.offset_px is not None
            and meas.yaw_deg is not None
        )

        if self._state == self._STATE_UNINIT:
            if has_obs:
                # Initialize filters but still emit "none" this frame (design §4.4).
                assert meas.offset_px is not None and meas.yaw_deg is not None
                self._offset_filter.init(meas.offset_px)
                self._yaw_filter.init(meas.yaw_deg)
                self._state = self._STATE_TRACKING
                self._predict_streak = 0
            return SmoothResult(
                offset_px=None,
                yaw_deg=None,
                status=STATUS_NONE,
                predicted=False,
                predict_streak=0,
            )

        # Tracking state.
        if has_obs:
            assert meas.offset_px is not None and meas.yaw_deg is not None
            off = self._offset_filter.update(meas.offset_px)
            yaw = self._yaw_filter.update(meas.yaw_deg)
            self._predict_streak = 0
            return SmoothResult(
                offset_px=off,
                yaw_deg=yaw,
                status=STATUS_OK,
                predicted=False,
                predict_streak=0,
            )

        # Upstream is "none" → predict.
        self._predict_streak += 1
        if self._predict_streak > self._cfg.MAX_PREDICT_FRAMES:
            # Safety bound exceeded — reset and bail.
            self.reset()
            return SmoothResult(
                offset_px=None,
                yaw_deg=None,
                status=STATUS_NONE,
                predicted=False,
                predict_streak=0,
            )

        off = self._offset_filter.predict()
        yaw = self._yaw_filter.predict()
        return SmoothResult(
            offset_px=off,
            yaw_deg=yaw,
            status=STATUS_PREDICTED,
            predicted=True,
            predict_streak=self._predict_streak,
        )
