"""Dump pipeline intermediates for ref/test/test1.png.

Writes to tools/debug/:
  01_input.png             — raw input
  02_gray.png              — after grayscale + blur
  03_binary.png            — after threshold + morph (before ROI)
  04_roi_mask.png          — ROI mask
  05_masked_binary.png     — masked_binary handed to detect
  06_contours_overlay.png  — green outline of every detected contour
  07_tracker_split.png     — red = left side points, blue = right side points
  08_fit_centerline.png    — magenta center polys
  09_fit_band.png          — semi-transparent fill from poly_lo/hi
  10_annotated.png         — final render() output
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from lane_detect.config import Config
from lane_detect.detect import find_lane_contours
from lane_detect.fit import evaluate_poly, fit_lanes
from lane_detect.measure import measure_at_anchor
from lane_detect.preprocess import process
from lane_detect.smooth import LaneSmoother
from lane_detect.tracker import LaneTracker
from lane_detect.types import FrameContext, RenderInputs
from lane_detect.visualize import render


def main(path: str = "ref/test/test1.png") -> int:
    out_dir = Path("tools/debug")
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(path)
    if img is None:
        print(f"cannot read {path}", file=sys.stderr)
        return 1
    h, w = img.shape[:2]
    print(f"input: {path}  {w}x{h}")

    cfg = Config()
    frame = FrameContext(bgr=img, timestamp=0.0, frame_idx=0, width=w, height=h)
    pre = process(frame, cfg)
    raw = find_lane_contours(pre, cfg)

    print(f"contours: {len(raw.contours)} (after area filter)")
    for i, a in enumerate(raw.areas):
        c = raw.contours[i].reshape(-1, 2)
        x_lo, y_lo = c.min(axis=0)
        x_hi, y_hi = c.max(axis=0)
        cx = float(c[:, 0].mean())
        print(f"  [{i}] area={a:.0f}  bbox=({x_lo},{y_lo})-({x_hi},{y_hi})  cx={cx:.1f}")

    tracker = LaneTracker(cfg)
    smoother = LaneSmoother(cfg)
    history: list[float] = []

    # Feed 5 times so the smoother escapes Uninitialized; final-frame snapshots only.
    obs = None
    fit = None
    meas = None
    smoothed = None
    for _ in range(5):
        obs = tracker.update(raw, frame.width)
        fit = fit_lanes(obs, cfg)
        meas = measure_at_anchor(fit, cfg, list(history), frame.width, frame.height)
        smoothed = smoother.update(meas)
        if (
            meas.status == "ok"
            and fit.left_valid
            and fit.right_valid
            and fit.left_poly is not None
            and fit.right_poly is not None
        ):
            anchor_y = float(meas.anchor_y)
            lx = float(evaluate_poly(fit.left_poly, anchor_y))
            rx = float(evaluate_poly(fit.right_poly, anchor_y))
            if rx - lx > 0:
                history.append(rx - lx)

    assert obs is not None and fit is not None and meas is not None and smoothed is not None
    print(f"observation: left_source={obs.left_source}  right_source={obs.right_source}")
    print(
        f"fit:   left_valid={fit.left_valid}  right_valid={fit.right_valid} "
        f"left_y_span={fit.left_y_span}  right_y_span={fit.right_y_span}"
    )
    print(
        f"fit:   left_reject={fit.left_reject_reason!r}  right_reject={fit.right_reject_reason!r}"
    )
    print(f"fit:   left_poly={fit.left_poly}  right_poly={fit.right_poly}")
    print(
        f"fit:   left_lo={fit.left_poly_lo is not None}  left_hi={fit.left_poly_hi is not None} "
        f"right_lo={fit.right_poly_lo is not None}  right_hi={fit.right_poly_hi is not None}"
    )
    print(f"measure: status={meas.status} offset={meas.offset_px} yaw={meas.yaw_deg}")
    print(f"smooth:  status={smoothed.status} offset={smoothed.offset_px} yaw={smoothed.yaw_deg}")

    # Write debug PNGs.
    cv2.imwrite(str(out_dir / "01_input.png"), img)
    cv2.imwrite(str(out_dir / "02_gray.png"), pre.gray)
    cv2.imwrite(str(out_dir / "03_binary.png"), pre.binary)
    cv2.imwrite(str(out_dir / "04_roi_mask.png"), pre.roi_mask)
    cv2.imwrite(str(out_dir / "05_masked_binary.png"), pre.masked_binary)

    overlay = img.copy()
    for i, c in enumerate(raw.contours):
        cv2.drawContours(overlay, [c], -1, (0, 255, 0), 2)
        x, y = c.reshape(-1, 2).mean(axis=0).astype(int)
        cv2.putText(overlay, f"#{i}", (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(str(out_dir / "06_contours_overlay.png"), overlay)

    split = img.copy()
    if obs.left_points is not None:
        for x, y in obs.left_points:
            cv2.circle(split, (int(x), int(y)), 1, (0, 0, 255), -1)
    if obs.right_points is not None:
        for x, y in obs.right_points:
            cv2.circle(split, (int(x), int(y)), 1, (255, 0, 0), -1)
    cv2.imwrite(str(out_dir / "07_tracker_split.png"), split)

    centerline = img.copy()
    for poly, span, color in (
        (fit.left_poly, fit.left_y_span, (0, 0, 255)),
        (fit.right_poly, fit.right_y_span, (255, 0, 0)),
    ):
        if poly is None or span is None:
            continue
        ys = np.linspace(span[0], span[1], 30)
        xs = evaluate_poly(poly, ys)
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(centerline, [pts], False, color, 2)
    cv2.imwrite(str(out_dir / "08_fit_centerline.png"), centerline)

    annotated = render(
        RenderInputs(
            frame=frame,
            preprocess=pre,
            observation=obs,
            fit=fit,
            measure=meas,
            smooth=smoothed,
            fps=30.0,
        ),
        cfg,
    )
    cv2.imwrite(str(out_dir / "10_annotated.png"), annotated)
    print(f"wrote 9 files under {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "ref/test/test1.png"))
