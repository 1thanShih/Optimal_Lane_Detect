"""Unit tests for preprocess.process.

The fixture is a synthetic 240×320 BGR image: white background with two dark
vertical bars (lane stand-ins). We assert that after processing:
  * The output binary is strictly {0, 255}.
  * The bars register as 255 in ``binary`` (lane = white in INV mode).
  * ``masked_binary`` is zero outside the ROI (top half by default).
"""

from __future__ import annotations

import numpy as np

from lane_detect.config import Config
from lane_detect.preprocess import process
from lane_detect.types import FrameContext


def _synthetic_lane_frame() -> FrameContext:
    """White background, two dark bars at x=80 and x=240, height = full frame."""
    h, w = 240, 320
    bgr = np.full((h, w, 3), 240, dtype=np.uint8)  # near-white floor
    bgr[:, 75:85, :] = 30  # left dark bar
    bgr[:, 235:245, :] = 30  # right dark bar
    return FrameContext(bgr=bgr, timestamp=0.0, frame_idx=0, width=w, height=h)


def test_output_shapes_and_dtype() -> None:
    frame = _synthetic_lane_frame()
    cfg = Config()
    out = process(frame, cfg)
    assert out.gray.shape == (frame.height, frame.width)
    assert out.binary.shape == (frame.height, frame.width)
    assert out.roi_mask.shape == (frame.height, frame.width)
    assert out.masked_binary.shape == (frame.height, frame.width)
    for arr in (out.gray, out.binary, out.roi_mask, out.masked_binary):
        assert arr.dtype == np.uint8


def test_binary_values_are_zero_or_255() -> None:
    frame = _synthetic_lane_frame()
    out = process(frame, Config())
    uniques = set(np.unique(out.binary).tolist())
    assert uniques <= {0, 255}
    uniques_masked = set(np.unique(out.masked_binary).tolist())
    assert uniques_masked <= {0, 255}
    uniques_roi = set(np.unique(out.roi_mask).tolist())
    assert uniques_roi <= {0, 255}


def test_dark_bars_register_as_white_after_inv_threshold() -> None:
    frame = _synthetic_lane_frame()
    out = process(frame, Config())
    # Inside the ROI (bottom 55%), the dark bar columns must have many 255 pixels
    # in the masked binary.
    left_strip = out.masked_binary[:, 75:85]
    right_strip = out.masked_binary[:, 235:245]
    assert int(np.sum(left_strip == 255)) > 100
    assert int(np.sum(right_strip == 255)) > 100


def test_masked_binary_is_zero_outside_roi() -> None:
    frame = _synthetic_lane_frame()
    out = process(frame, Config())
    # Default ROI covers y >= 0.45 * H. Top region (y in [0, 0.4*H)) must be 0.
    top_band = out.masked_binary[: int(frame.height * 0.4), :]
    assert int(np.sum(top_band)) == 0


def test_otsu_fallback_branch_runs() -> None:
    frame = _synthetic_lane_frame()
    cfg = Config(USE_OTSU_FALLBACK=True)
    out = process(frame, cfg)
    # Same shape contract; values still 0/255.
    assert set(np.unique(out.binary).tolist()) <= {0, 255}


def test_does_not_mutate_input_bgr() -> None:
    frame = _synthetic_lane_frame()
    snapshot = frame.bgr.copy()
    process(frame, Config())
    assert np.array_equal(frame.bgr, snapshot)
