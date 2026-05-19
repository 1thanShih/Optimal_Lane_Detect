"""Unit tests for detect.find_lane_contours."""

from __future__ import annotations

import cv2
import numpy as np

from lane_detect.config import Config
from lane_detect.detect import find_lane_contours
from lane_detect.types import PreprocessResult


def _make_pre(masked: np.ndarray) -> PreprocessResult:
    """Wrap a masked binary in a minimal PreprocessResult (other fields ignored by detect)."""
    return PreprocessResult(
        gray=masked,
        binary=masked,
        roi_mask=np.full_like(masked, 255),
        masked_binary=masked,
    )


def test_two_thick_bars_yield_two_contours() -> None:
    h, w = 200, 200
    img = np.zeros((h, w), dtype=np.uint8)
    img[50:180, 40:60] = 255  # left bar
    img[50:180, 140:160] = 255  # right bar
    rd = find_lane_contours(_make_pre(img), Config())
    assert len(rd.contours) == 2
    assert len(rd.areas) == 2
    assert all(a >= 500 for a in rd.areas)


def test_below_min_area_filtered_out() -> None:
    img = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (15, 15), 255, -1)  # area ~36, far below 500
    cv2.rectangle(img, (50, 50), (90, 90), 255, -1)  # area ~1681, kept
    rd = find_lane_contours(_make_pre(img), Config())
    assert len(rd.contours) == 1


def test_empty_image_returns_empty_lists() -> None:
    img = np.zeros((100, 100), dtype=np.uint8)
    rd = find_lane_contours(_make_pre(img), Config())
    assert rd.contours == []
    assert rd.areas == []


def test_areas_align_with_contours() -> None:
    h, w = 100, 100
    img = np.zeros((h, w), dtype=np.uint8)
    img[20:80, 20:80] = 255
    rd = find_lane_contours(_make_pre(img), Config())
    assert len(rd.contours) == len(rd.areas) == 1
    assert rd.areas[0] >= 500


def test_custom_min_area_threshold() -> None:
    h, w = 100, 100
    img = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (30, 30), 255, -1)  # ~441 px
    rd_default = find_lane_contours(_make_pre(img), Config())  # MIN_CONTOUR_AREA=500
    rd_loose = find_lane_contours(_make_pre(img), Config(MIN_CONTOUR_AREA=100.0))
    assert len(rd_default.contours) == 0
    assert len(rd_loose.contours) == 1
