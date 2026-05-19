"""Per-side lane tracker with short-term memory.

State machine (each side independent):
    Missing → Detected → Memory → Detected | Missing

Matching strategy:
  1. If a previous bbox exists (and memory hasn't expired), pick the current
     contour with highest bbox-IoU vs that previous bbox, if above
     ``cfg.OVERLAP_IOU_THRESHOLD``.
  2. Otherwise bisect by centroid x vs frame midline (left = cx < mid).
  3. If a side is unmatched this frame, return the *previous frame's* points
     verbatim with ``source = "memory"``, up to ``cfg.MAX_MEMORY_FRAMES``.

The module deliberately does NOT import cv2 (design.md §3.5). Bounding-box
IoU is a numpy-only proxy for the legacy rasterized-mask overlap; it's a
slightly looser metric but adequate at the default 0.15 threshold.
"""

from __future__ import annotations

import numpy as np

from lane_detect.config import Config
from lane_detect.types import (
    SOURCE_DETECTED,
    SOURCE_MEMORY,
    SOURCE_MISSING,
    LaneObservation,
    RawDetection,
)

# Internal helper type: (points_Nx2, bbox(x_min, y_min, x_max, y_max), centroid_x)
_Cand = tuple[np.ndarray, tuple[int, int, int, int], float]


def _contour_to_points(contour: np.ndarray) -> np.ndarray:
    """Convert OpenCV contour shape (N, 1, 2) -> (N, 2) int32."""
    return contour.reshape(-1, 2).astype(np.int32, copy=False)


def _bbox_of(points: np.ndarray) -> tuple[int, int, int, int]:
    x_min = int(points[:, 0].min())
    y_min = int(points[:, 1].min())
    x_max = int(points[:, 0].max())
    y_max = int(points[:, 1].max())
    return x_min, y_min, x_max, y_max


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0, inter_x1 - inter_x0)
    inter_h = max(0, inter_y1 - inter_y0)
    inter = inter_w * inter_h
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class LaneTracker:
    """Holds previous-frame bboxes/points per side and emits ``LaneObservation``."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._prev_left_points: np.ndarray | None = None
        self._prev_right_points: np.ndarray | None = None
        self._prev_left_bbox: tuple[int, int, int, int] | None = None
        self._prev_right_bbox: tuple[int, int, int, int] | None = None
        self._frames_left_missing: int = 0
        self._frames_right_missing: int = 0

    def reset(self) -> None:
        """Drop all memory; next ``update`` starts cold."""
        self._prev_left_points = None
        self._prev_right_points = None
        self._prev_left_bbox = None
        self._prev_right_bbox = None
        self._frames_left_missing = 0
        self._frames_right_missing = 0

    # ------------------------------------------------------------------
    # update
    # ------------------------------------------------------------------
    def update(self, detection: RawDetection, frame_width: int) -> LaneObservation:
        mid_x = frame_width / 2.0

        candidates: list[_Cand] = []
        for c in detection.contours:
            pts = _contour_to_points(c)
            if pts.size == 0:
                continue
            bbox = _bbox_of(pts)
            cx = float(pts[:, 0].mean())
            candidates.append((pts, bbox, cx))

        used: set[int] = set()
        left_idx = self._match_by_memory(
            candidates,
            used,
            self._prev_left_bbox,
            self._frames_left_missing,
        )
        right_idx = self._match_by_memory(
            candidates,
            used,
            self._prev_right_bbox,
            self._frames_right_missing,
        )

        if left_idx is None:
            left_idx = self._match_by_bisection(candidates, used, mid_x, side="left")
        if right_idx is None:
            right_idx = self._match_by_bisection(candidates, used, mid_x, side="right")

        # Ensure spatial sanity if both matched.
        left_idx, right_idx = self._enforce_left_right_order(candidates, left_idx, right_idx)

        left_points, left_source, frames_left_missing = self._resolve_side(
            candidates,
            left_idx,
            self._prev_left_points,
            self._frames_left_missing,
        )
        right_points, right_source, frames_right_missing = self._resolve_side(
            candidates,
            right_idx,
            self._prev_right_points,
            self._frames_right_missing,
        )

        # Commit state.
        if left_idx is not None:
            self._prev_left_points = candidates[left_idx][0]
            self._prev_left_bbox = candidates[left_idx][1]
        if right_idx is not None:
            self._prev_right_points = candidates[right_idx][0]
            self._prev_right_bbox = candidates[right_idx][1]

        if left_source == SOURCE_MISSING:
            self._prev_left_points = None
            self._prev_left_bbox = None
        if right_source == SOURCE_MISSING:
            self._prev_right_points = None
            self._prev_right_bbox = None

        self._frames_left_missing = frames_left_missing
        self._frames_right_missing = frames_right_missing

        return LaneObservation(
            left_points=left_points,
            right_points=right_points,
            left_source=left_source,
            right_source=right_source,
            frames_left_missing=frames_left_missing,
            frames_right_missing=frames_right_missing,
        )

    # ------------------------------------------------------------------
    # matching helpers
    # ------------------------------------------------------------------
    def _match_by_memory(
        self,
        candidates: list[_Cand],
        used: set[int],
        prev_bbox: tuple[int, int, int, int] | None,
        frames_missing: int,
    ) -> int | None:
        if prev_bbox is None or frames_missing >= self._cfg.MAX_MEMORY_FRAMES:
            return None
        best_iou = self._cfg.OVERLAP_IOU_THRESHOLD
        best_idx: int | None = None
        for i, (_, bbox, _) in enumerate(candidates):
            if i in used:
                continue
            iou = _bbox_iou(prev_bbox, bbox)
            if iou >= best_iou:
                best_iou = iou
                best_idx = i
        if best_idx is not None:
            used.add(best_idx)
        return best_idx

    def _match_by_bisection(
        self,
        candidates: list[_Cand],
        used: set[int],
        mid_x: float,
        side: str,
    ) -> int | None:
        # Prefer the outermost contour on each side (leftmost cx for "left", rightmost
        # cx for "right"). Picking nearest-to-midline tends to grab perspective-skewed
        # mid-frame fragments and miss the real lane that extends to the image border.
        best_idx: int | None = None
        for i, (_, _, cx) in enumerate(candidates):
            if i in used:
                continue
            if side == "left" and cx >= mid_x:
                continue
            if side == "right" and cx < mid_x:
                continue
            if best_idx is None:
                best_idx = i
                continue
            cur_cx = candidates[best_idx][2]
            if side == "left" and cx < cur_cx:
                best_idx = i
            elif side == "right" and cx > cur_cx:
                best_idx = i
        if best_idx is not None:
            used.add(best_idx)
        return best_idx

    def _enforce_left_right_order(
        self,
        candidates: list[_Cand],
        left_idx: int | None,
        right_idx: int | None,
    ) -> tuple[int | None, int | None]:
        """If left's centroid is right of right's centroid, drop the weaker side."""
        if left_idx is None or right_idx is None:
            return left_idx, right_idx
        left_cx = candidates[left_idx][2]
        right_cx = candidates[right_idx][2]
        if left_cx <= right_cx:
            return left_idx, right_idx

        # Order violated. Keep whichever has the stronger memory IoU.
        left_iou = (
            _bbox_iou(self._prev_left_bbox, candidates[left_idx][1])
            if self._prev_left_bbox is not None
            else 0.0
        )
        right_iou = (
            _bbox_iou(self._prev_right_bbox, candidates[right_idx][1])
            if self._prev_right_bbox is not None
            else 0.0
        )
        if left_iou >= right_iou:
            return left_idx, None
        return None, right_idx

    def _resolve_side(
        self,
        candidates: list[_Cand],
        matched_idx: int | None,
        prev_points: np.ndarray | None,
        prev_frames_missing: int,
    ) -> tuple[np.ndarray | None, str, int]:
        if matched_idx is not None:
            return candidates[matched_idx][0], SOURCE_DETECTED, 0

        # Not matched this frame — try memory.
        next_missing = prev_frames_missing + 1
        if prev_points is not None and next_missing <= self._cfg.MAX_MEMORY_FRAMES:
            return prev_points, SOURCE_MEMORY, next_missing
        return None, SOURCE_MISSING, next_missing
