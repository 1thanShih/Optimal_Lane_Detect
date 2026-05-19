"""Offset + yaw computation at the car anchor row.

Pure stateless function. Cross-frame lane-width history is held by ``main``
(see design.md §3.7) and passed in as a list of floats (oldest first).

Note on signature: design.md §3.7 specified ``(fit, cfg, history)``, but
``MeasureResult.car_x`` / ``anchor_y`` need the frame dimensions, which aren't
in ``FitResult``. We extend the signature with ``frame_width`` / ``frame_height``
so measure works correctly even when the runtime frame size differs from
``cfg.FRAME_WIDTH`` (e.g. ``--image`` mode loads a PNG of arbitrary size).

Sign convention (spec §9):
  * ``offset_px = car_x - x_center(car_y)``  →  positive = car right of center.
  * ``yaw_deg  = degrees(arctan(slope))``    →  positive = car heading right.
"""

from __future__ import annotations

import math

import numpy as np

from lane_detect.types import (
    STATUS_LEFT_ONLY_ESTIMATED,
    STATUS_NONE,
    STATUS_OK,
    STATUS_RIGHT_ONLY_ESTIMATED,
    LaneObservation,
    MeasureResult,
)
import cv2

def _anchor_xy(cfg: Config, frame_width: int, frame_height: int) -> tuple[int, int]:
    car_x = frame_width // 2
    anchor_y = int(frame_height * cfg.ANCHOR_RATIO)
    return car_x, anchor_y

def _mean_width(history: list[float]) -> float | None:
    if not history:
        return None
    return float(np.mean(history))

def measure_at_anchor(
    obs: LaneObservation,
    cfg: Config,
    lane_width_history: list[float],
    frame_width: int,
    frame_height: int,
) -> MeasureResult:
    """Compute offset & yaw at the anchor row directly from the raw point contours."""
    car_x, anchor_y = _anchor_xy(cfg, frame_width, frame_height)

    def avg_x_in_band(points: np.ndarray | None, band_half: int = 15) -> float | None:
        if points is None or len(points) == 0:
            return None
        mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
        cnt = points.reshape(-1, 1, 2)
        cv2.fillPoly(mask, [cnt], 255)
        y0 = max(0, anchor_y - band_half)
        y1 = min(frame_height, anchor_y + band_half + 1)
        band = mask[y0:y1, :]
        _, xs = np.where(band > 0)
        if len(xs) == 0:
            return None
        return float(np.mean(xs))

    left_x = avg_x_in_band(obs.left_points)
    right_x = avg_x_in_band(obs.right_points)
    
    def calc_yaw(points: np.ndarray | None) -> float | None:
        if points is None or len(points) < 5:
            return None
        pts = points.reshape(-1, 2)
        if getattr(cfg, "ENABLE_YAW_B", False):
            # 方案 B：二次曲線 (np.polyfit)，取微分算 yaw_deg
            xs = pts[:, 0]
            ys = pts[:, 1]
            if np.max(ys) - np.min(ys) < 10:
                return None
            poly = np.polyfit(ys, xs, 2)
            slope = 2 * poly[0] * anchor_y + poly[1]
            return math.degrees(math.atan(slope))
        else:
            # 方案 A：cv2.fitLine 擬合直線
            line = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy = float(line[0][0]), float(line[1][0])
            # 使用 math.atan(vx/vy) 而不是 atan2(vy, vx) 來維持車頭朝正前方 = 0 度的系統定義
            if abs(vy) < 1e-6:
                return 0.0
            return math.degrees(math.atan(vx / vy))

    left_yaw = calc_yaw(obs.left_points)
    right_yaw = calc_yaw(obs.right_points)

    if left_yaw is not None and right_yaw is not None:
        yaw_deg = 0.5 * (left_yaw + right_yaw)
    elif left_yaw is not None:
        yaw_deg = left_yaw
    elif right_yaw is not None:
        yaw_deg = right_yaw
    else:
        yaw_deg = 0.0

    if left_x is not None and right_x is not None:
        lane_width_raw = right_x - left_x
        center_x = 0.5 * (left_x + right_x)
        offset = float(car_x) - center_x
        return MeasureResult(
            offset_px=offset,
            yaw_deg=yaw_deg,
            status=STATUS_OK,
            lane_width_used=None,
            lane_width_raw=lane_width_raw,
            anchor_y=anchor_y,
            car_x=car_x,
        )

    width = _mean_width(lane_width_history)

    if left_x is not None and right_x is None:
        if width is None:
            return MeasureResult(
                offset_px=None,
                yaw_deg=None,
                status=STATUS_NONE,
                lane_width_used=None,
                lane_width_raw=None,
                anchor_y=anchor_y,
                car_x=car_x,
            )
        est_right = left_x + width
        center_x = 0.5 * (left_x + est_right)
        offset = float(car_x) - center_x
        return MeasureResult(
            offset_px=offset,
            yaw_deg=yaw_deg,
            status=STATUS_LEFT_ONLY_ESTIMATED,
            lane_width_used=width,
            lane_width_raw=None,
            anchor_y=anchor_y,
            car_x=car_x,
        )

    if right_x is not None and left_x is None:
        if width is None:
            return MeasureResult(
                offset_px=None,
                yaw_deg=None,
                status=STATUS_NONE,
                lane_width_used=None,
                lane_width_raw=None,
                anchor_y=anchor_y,
                car_x=car_x,
            )
        est_left = right_x - width
        center_x = 0.5 * (est_left + right_x)
        offset = float(car_x) - center_x
        return MeasureResult(
            offset_px=offset,
            yaw_deg=yaw_deg,
            status=STATUS_RIGHT_ONLY_ESTIMATED,
            lane_width_used=width,
            lane_width_raw=None,
            anchor_y=anchor_y,
            car_x=car_x,
        )

    return MeasureResult(
        offset_px=None,
        yaw_deg=None,
        status=STATUS_NONE,
        lane_width_used=None,
        lane_width_raw=None,
        anchor_y=anchor_y,
        car_x=car_x,
    )
