"""Unit tests for LaneSmoother — state machine, both backends, variance check."""

from __future__ import annotations

import numpy as np
import pytest

from lane_detect.config import Config
from lane_detect.smooth import LaneSmoother
from lane_detect.types import (
    STATUS_LEFT_ONLY_ESTIMATED,
    STATUS_NONE,
    STATUS_OK,
    STATUS_PREDICTED,
    MeasureResult,
)


def _ok(offset: float, yaw: float = 0.0) -> MeasureResult:
    return MeasureResult(
        offset_px=offset,
        yaw_deg=yaw,
        status=STATUS_OK,
        lane_width_used=None,
        anchor_y=100,
        car_x=160,
    )


def _est(offset: float, yaw: float = 0.0) -> MeasureResult:
    return MeasureResult(
        offset_px=offset,
        yaw_deg=yaw,
        status=STATUS_LEFT_ONLY_ESTIMATED,
        lane_width_used=140.0,
        anchor_y=100,
        car_x=160,
    )


def _none() -> MeasureResult:
    return MeasureResult(
        offset_px=None,
        yaw_deg=None,
        status=STATUS_NONE,
        lane_width_used=None,
        anchor_y=100,
        car_x=160,
    )


@pytest.fixture(params=["kalman", "ema"])
def smoother(request: pytest.FixtureRequest) -> LaneSmoother:
    cfg = Config(SMOOTH_BACKEND=request.param, MAX_PREDICT_FRAMES=3, EMA_ALPHA=0.3)
    return LaneSmoother(cfg)


def test_first_frame_is_none_even_with_valid_measure(smoother: LaneSmoother) -> None:
    out = smoother.update(_ok(10.0))
    assert out.status == STATUS_NONE
    assert out.offset_px is None and out.yaw_deg is None
    assert out.predicted is False


def test_second_frame_with_valid_measure_emits_ok(smoother: LaneSmoother) -> None:
    smoother.update(_ok(10.0))  # init
    out = smoother.update(_ok(10.0))
    assert out.status == STATUS_OK
    assert out.offset_px is not None and out.yaw_deg is not None


def test_estimated_status_treated_as_observation(smoother: LaneSmoother) -> None:
    smoother.update(_est(5.0))  # initializes
    out = smoother.update(_est(5.0))
    # left_only_estimated is collapsed to "ok" by the smoother
    assert out.status == STATUS_OK


def test_predict_kicks_in_on_none(smoother: LaneSmoother) -> None:
    smoother.update(_ok(10.0))
    smoother.update(_ok(10.0))  # tracking established
    out = smoother.update(_none())
    assert out.status == STATUS_PREDICTED
    assert out.predicted is True
    assert out.predict_streak == 1
    assert out.offset_px is not None


def test_predict_resets_after_max_streak(smoother: LaneSmoother) -> None:
    smoother.update(_ok(10.0))
    smoother.update(_ok(10.0))
    for i in range(1, 4):  # MAX_PREDICT_FRAMES=3
        out = smoother.update(_none())
        if i <= 3:
            assert out.status == STATUS_PREDICTED, f"frame +{i}"
            assert out.predict_streak == i
    # 4th none → reset
    out = smoother.update(_none())
    assert out.status == STATUS_NONE
    assert out.offset_px is None
    # And now we're Uninitialized again, so next _ok still yields "none"
    out2 = smoother.update(_ok(0.0))
    assert out2.status == STATUS_NONE


def test_recovery_from_predict_back_to_tracking(smoother: LaneSmoother) -> None:
    smoother.update(_ok(10.0))
    smoother.update(_ok(10.0))
    smoother.update(_none())  # predict
    out = smoother.update(_ok(10.0))
    assert out.status == STATUS_OK
    assert out.predict_streak == 0
    assert out.predicted is False


def test_kalman_reduces_variance_on_noisy_input() -> None:
    cfg = Config(SMOOTH_BACKEND="kalman", KALMAN_Q_OFFSET=0.5, KALMAN_R_OFFSET=4.0)
    sm = LaneSmoother(cfg)
    rng = np.random.default_rng(0)
    true_val = 5.0
    raw = [true_val + float(rng.normal(0, 3.0)) for _ in range(50)]
    smoothed: list[float] = []
    for r in raw:
        out = sm.update(_ok(r))
        if out.status == STATUS_OK and out.offset_px is not None:
            smoothed.append(out.offset_px)
    assert len(smoothed) >= 40
    assert float(np.std(smoothed)) < float(np.std(raw))


def test_ema_reduces_variance_on_noisy_input() -> None:
    cfg = Config(SMOOTH_BACKEND="ema", EMA_ALPHA=0.2)
    sm = LaneSmoother(cfg)
    rng = np.random.default_rng(1)
    raw = [10.0 + float(rng.normal(0, 4.0)) for _ in range(50)]
    smoothed: list[float] = []
    for r in raw:
        out = sm.update(_ok(r))
        if out.status == STATUS_OK and out.offset_px is not None:
            smoothed.append(out.offset_px)
    assert float(np.std(smoothed)) < float(np.std(raw))


def test_reset_clears_state(smoother: LaneSmoother) -> None:
    smoother.update(_ok(10.0))
    smoother.update(_ok(10.0))
    smoother.reset()
    out = smoother.update(_ok(10.0))
    assert out.status == STATUS_NONE  # back to Uninitialized
