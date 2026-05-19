"""Annotated-frame renderer.

Pure function ``render(inputs, cfg) -> np.ndarray``. Copies the input BGR
frame before drawing — never mutates upstream pixels (design.md §3.9).
Does NOT call ``cv2.imshow`` / ``cv2.waitKey``; that's main's responsibility.

Drawing order (back-to-front so later strokes win on overlap):
  1. ROI polygon outline (green)
  2. Filled lane regions (red left, blue right) via ``fit.*_poly_lo/hi`` if
     present; centerline polyline fallback otherwise
  3. Anchor point + offset connector line + lane-center marker
  4. Text overlay (offset / yaw / status / fps; "no lane detected" centered
     when status == "none")
"""

from __future__ import annotations

import cv2
import numpy as np

from lane_detect.config import Config
from lane_detect.types import (
    STATUS_NONE,
    STATUS_PREDICTED,
    LaneObservation,
    RenderInputs,
)


def _draw_roi(canvas: np.ndarray, cfg: Config) -> None:
    h, w = canvas.shape[:2]
    poly = np.array(
        [(int(rx * w), int(ry * h)) for rx, ry in cfg.ROI_POLYGON_RATIOS],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [poly], isClosed=True, color=cfg.COLOR_ROI_BGR, thickness=2)


def _draw_lane_side(
    canvas: np.ndarray,
    obs: LaneObservation,
    side: str,
    cfg: Config,
) -> None:
    points = obs.left_points if side == "left" else obs.right_points
    color = cfg.COLOR_LEFT_BGR if side == "left" else cfg.COLOR_RIGHT_BGR

    if points is not None and len(points) > 0:
        cnt = points.reshape(-1, 1, 2)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [cnt], color)
        cv2.addWeighted(overlay, cfg.LANE_FILL_ALPHA, canvas, 1.0 - cfg.LANE_FILL_ALPHA, 0, canvas)
        cv2.polylines(canvas, [cnt], isClosed=True, color=color, thickness=2)


def _draw_anchor_and_center(
    canvas: np.ndarray,
    inputs: RenderInputs,
    cfg: Config,
) -> None:
    car_x = inputs.measure.car_x
    car_y = inputs.measure.anchor_y
    cv2.circle(canvas, (car_x, car_y), 6, cfg.COLOR_ANCHOR_BGR, -1)
    cv2.circle(canvas, (car_x, car_y), 6, (0, 0, 0), 1)

    # Lane center marker from the smoothed offset (so the cursor doesn't jitter).
    off = inputs.smooth.offset_px
    if off is not None:
        center_x = int(round(car_x - off))
        cv2.line(canvas, (center_x, car_y - 10), (center_x, car_y + 10), cfg.COLOR_CENTER_BGR, 2)
        if abs(center_x - car_x) > 2:
            cv2.arrowedLine(
                canvas,
                (car_x, car_y),
                (center_x, car_y),
                cfg.COLOR_CENTER_BGR,
                2,
                tipLength=0.25,
            )


def _draw_text(canvas: np.ndarray, inputs: RenderInputs, cfg: Config) -> None:
    h, w = canvas.shape[:2]
    s = inputs.smooth

    if s.status == STATUS_PREDICTED:
        text_color = cfg.COLOR_TEXT_PREDICTED_BGR
    elif s.status == STATUS_NONE:
        text_color = cfg.COLOR_TEXT_NONE_BGR
    else:
        text_color = cfg.COLOR_TEXT_OK_BGR

    if s.offset_px is None or s.yaw_deg is None:
        info = f"offset=N/A  yaw=N/A  status={s.status}  fps={inputs.fps:5.1f}"
    else:
        info = (
            f"offset={s.offset_px:+6.1f}px  yaw={s.yaw_deg:+5.2f}deg  "
            f"status={s.status}  fps={inputs.fps:5.1f}"
        )
    cv2.rectangle(canvas, (5, h - 35), (5 + 460, h - 10), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        info,
        (10, h - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        cfg.FONT_SCALE,
        text_color,
        1,
        cv2.LINE_AA,
    )

    if s.status == STATUS_NONE:
        msg = "no lane detected"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(
            canvas,
            msg,
            ((w - tw) // 2, h // 2 + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )


def render(inputs: RenderInputs, cfg: Config) -> np.ndarray:
    """Build an annotated copy of ``inputs.frame.bgr``."""
    canvas = inputs.frame.bgr.copy()
    _draw_roi(canvas, cfg)
    _draw_lane_side(canvas, inputs.observation, "left", cfg)
    _draw_lane_side(canvas, inputs.observation, "right", cfg)
    _draw_anchor_and_center(canvas, inputs, cfg)
    _draw_text(canvas, inputs, cfg)
    return canvas
