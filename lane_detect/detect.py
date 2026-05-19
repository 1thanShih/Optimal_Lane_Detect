"""Contour extraction from the ROI-masked binary image.

Pure function ``find_lane_contours(pre, cfg) -> RawDetection``. Filters by
``cfg.MIN_CONTOUR_AREA``; does NOT split left vs right (that's the tracker's
job per design.md §3.4). Returns parallel lists ``contours`` and ``areas``.
Empty input ⇒ empty lists, never None.
"""

from __future__ import annotations

import cv2
import numpy as np

from lane_detect.config import Config
from lane_detect.types import PreprocessResult, RawDetection


def min_contour_distance(c1, c2):
    step1 = max(1, len(c1) // 50)
    step2 = max(1, len(c2) // 50)
    pts1 = c1[::step1].reshape(-1, 2).astype(np.float32)
    pts2 = c2[::step2].reshape(-1, 2).astype(np.float32)
    min_dist = float('inf')
    for pt in pts1:
        dists = np.sqrt(np.sum((pts2 - pt) ** 2, axis=1))
        d = float(np.min(dists))
        if d < min_dist:
            min_dist = d
        if min_dist < 1:
            return min_dist
    return min_dist


def find_intersection(line1, line2):
    vx1, vy1, x1, y1 = line1.flatten()
    vx2, vy2, x2, y2 = line2.flatten()
    det = vx1 * vy2 - vy1 * vx2
    if abs(det) < 1e-6:
        return None
    t1 = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / det
    return np.array([x1 + t1 * vx1, y1 + t1 * vy1])


def merge_contours_via_mask(contours, h, w, close_size=7):
    if not contours:
        return None
    if len(contours) == 1:
        return contours[0]
    mask = np.zeros((h, w), dtype=np.uint8)
    for c in contours:
        cv2.drawContours(mask, [c], -1, 255, cv2.FILLED)
    if close_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not found:
        return contours[0]
    return max(found, key=cv2.contourArea)


def resolve_floating_v4(main_contours, floating_contours, h, w, merge_dist=10, ix_thresh=30, ix_to_segment_max=200):
    buckets = [[c] for c in main_contours]
    for float_c in floating_contours:
        bucket_idx = -1
        best_dist = float('inf')
        best_a_idx = -1
        for i, main_c in enumerate(main_contours):
            d = min_contour_distance(float_c, main_c)
            if d < best_dist:
                best_dist = d
                best_a_idx = i
        if best_dist < merge_dist and best_a_idx != -1:
            bucket_idx = best_a_idx

        if bucket_idx == -1 and len(float_c) >= 5:
            float_line = cv2.fitLine(float_c, cv2.DIST_L2, 0, 0.01, 0.01)
            best_total = float('inf')
            best_b_idx = -1
            for i, main_c in enumerate(main_contours):
                if len(main_c) < 5:
                    continue
                main_line = cv2.fitLine(main_c, cv2.DIST_L2, 0, 0.01, 0.01)
                ix_pt = find_intersection(float_line, main_line)
                if ix_pt is None:
                    continue
                pts_float = float_c.reshape(-1, 2).astype(np.float64)
                pts_main = main_c.reshape(-1, 2).astype(np.float64)
                d_float = float(np.min(np.sqrt(np.sum((pts_float - ix_pt) ** 2, axis=1))))
                d_main = float(np.min(np.sqrt(np.sum((pts_main - ix_pt) ** 2, axis=1))))
                if d_float < ix_thresh and d_main < ix_thresh:
                    if d_float < ix_to_segment_max and d_main < ix_to_segment_max:
                        total = d_float + d_main
                        if total < best_total:
                            best_total = total
                            best_b_idx = i
            if best_b_idx != -1:
                bucket_idx = best_b_idx

        if bucket_idx != -1:
            buckets[bucket_idx].append(float_c)

    merged_main_contours = []
    for bucket in buckets:
        if len(bucket) == 1:
            merged_main_contours.append(bucket[0])
        else:
            merged = merge_contours_via_mask(bucket, h, w, close_size=11)
            if merged is not None:
                merged_main_contours.append(merged)
    return merged_main_contours


def clip_contour_to_roi(contour, roi_mask, h, w, min_area=500):
    cmask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(cmask, [contour], -1, 255, cv2.FILLED)
    cmask_in_roi = cv2.bitwise_and(cmask, roi_mask)
    sub_contours, _ = cv2.findContours(cmask_in_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [sc for sc in sub_contours if cv2.contourArea(sc) >= min_area]


def find_lane_contours(pre: PreprocessResult, cfg: Config) -> RawDetection:
    h, w = pre.masked_binary.shape[:2]
    found, _ = cv2.findContours(
        pre.masked_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    
    valid_full = [c for c in found if cv2.contourArea(c) > cfg.MIN_CONTOUR_AREA]

    roi_y_top = int(h * 0.45)
    main_contours = []
    floating_contours = []
    for c in valid_full:
        if np.any(c[:, 0, 1] >= roi_y_top):
            main_contours.append(c)
        else:
            floating_contours.append(c)

    resolved_main = resolve_floating_v4(main_contours, floating_contours, h, w)

    max_area_thresh = 40000
    valid_contours = []
    for c in resolved_main:
        if cv2.contourArea(c) > max_area_thresh:
            sub = clip_contour_to_roi(c, pre.roi_mask, h, w, min_area=cfg.MIN_CONTOUR_AREA)
            valid_contours.extend(sub)
        else:
            valid_contours.append(c)

    areas = [float(cv2.contourArea(c)) for c in valid_contours]
    return RawDetection(contours=valid_contours, areas=areas)
