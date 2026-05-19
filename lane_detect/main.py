"""CLI entry-point and pipeline assembler.

This is the only module allowed to:
  * import every pipeline stage,
  * call ``cv2.imshow`` / ``cv2.waitKey``,
  * hold cross-frame ``lane_width_history`` (a bounded deque).

Modes:
  * ``--camera N``  : live USB camera (default ``cfg.CAMERA_INDEX``).
  * ``--video PATH``: video file source.
  * ``--image PATH``: load a single PNG/JPG and feed the pipeline N times
                     so the smoother escapes ``Uninitialized``; useful for
                     reproducible visual verification. No GUI.
  * ``--save PATH`` : write the annotated frame from ``--image`` mode here.
  * ``--log``       : emit one JSON-Lines record per frame on stdout.

The main loop is split into ``run(source, pipeline, cfg, log, on_frame=None)``
so a ``FakeFrameSource`` can drive an end-to-end smoke test headlessly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lane_detect.capture import FakeFrameSource, FrameSource, FrameSourceProtocol
from lane_detect.config import Config
from lane_detect.detect import find_lane_contours
from lane_detect.fit import evaluate_poly, fit_lanes
from lane_detect.measure import measure_at_anchor
from lane_detect.preprocess import process as preprocess
from lane_detect.smooth import LaneSmoother
from lane_detect.tracker import LaneTracker
from lane_detect.types import (
    STATUS_OK,
    FrameContext,
    RenderInputs,
    SmoothResult,
)
from lane_detect.visualize import render


@dataclass
class Pipeline:
    """Mutable per-run state held outside individual pipeline modules."""

    tracker: LaneTracker
    smoother: LaneSmoother
    lane_width_history: deque[float]


def build_pipeline(cfg: Config) -> Pipeline:
    """Construct the per-run stateful objects."""
    return Pipeline(
        tracker=LaneTracker(cfg),
        smoother=LaneSmoother(cfg),
        lane_width_history=deque(maxlen=cfg.LANE_WIDTH_HISTORY_LEN),
    )


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lane_detect", description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, help="USB camera index (default: cfg.CAMERA_INDEX)")
    src.add_argument("--video", type=str, help="path to a video file")
    src.add_argument("--image", type=str, help="path to a single image for verification")
    parser.add_argument("--save", type=str, help="(image mode) save annotated frame to this path")
    parser.add_argument("--log", action="store_true", help="emit JSON Lines on stdout per frame")
    parser.add_argument("--width", type=int, default=None, help="override FRAME_WIDTH")
    parser.add_argument("--height", type=int, default=None, help="override FRAME_HEIGHT")
    parser.add_argument(
        "--image-frames",
        type=int,
        default=5,
        help="how many times to feed a static image through the pipeline (default 5; need ≥3 "
        "to escape smoother Uninitialized state per design.md §4.4)",
    )
    return parser.parse_args(argv)


def _cfg_from_args(args: argparse.Namespace) -> Config:
    overrides: dict[str, object] = {}
    if args.camera is not None:
        overrides["CAMERA_INDEX"] = args.camera
    if args.width is not None:
        overrides["FRAME_WIDTH"] = args.width
    if args.height is not None:
        overrides["FRAME_HEIGHT"] = args.height
    return Config(**overrides)  # type: ignore[arg-type]


def _process_one_frame(
    frame: FrameContext,
    pipeline: Pipeline,
    cfg: Config,
    fps: float,
) -> tuple[np.ndarray, SmoothResult]:
    """Single end-to-end pass; returns (annotated_frame, smoothed_result)."""
    pre = preprocess(frame, cfg)
    raw = find_lane_contours(pre, cfg)
    obs = pipeline.tracker.update(raw, frame.width)
    
    # 退回參考版本：跳過曲線擬合 (fit_lanes)，直接用 Contour 遮罩量測
    meas = measure_at_anchor(
        obs, cfg, list(pipeline.lane_width_history), frame.width, frame.height
    )
    smoothed = pipeline.smoother.update(meas)

    # Maintain lane_width_history only when we got a clean dual-side observation.
    if meas.status == STATUS_OK and meas.lane_width_raw is not None:
        if meas.lane_width_raw > 0:
            pipeline.lane_width_history.append(meas.lane_width_raw)

    annotated = render(
        RenderInputs(
            frame=frame,
            preprocess=pre,
            observation=obs,
            fit=None,  #  bypassed
            measure=meas,
            smooth=smoothed,
            fps=fps,
        ),
        cfg,
    )
    return annotated, smoothed


def _emit_log_line(smoothed: SmoothResult, frame: FrameContext) -> None:
    record = {
        "t": round(frame.timestamp, 4),
        "frame_idx": frame.frame_idx,
        "offset_px": smoothed.offset_px,
        "yaw_deg": smoothed.yaw_deg,
        "status": smoothed.status,
        "predicted": smoothed.predicted,
    }
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def run(
    source: FrameSourceProtocol,
    pipeline: Pipeline,
    cfg: Config,
    log: bool,
    *,
    show_window: bool = True,
    window_name: str = "lane_detect",
    on_frame: Callable[[FrameContext, np.ndarray, SmoothResult], None] | None = None,
) -> None:
    """Drive the pipeline from a frame source until exhaustion or `q` keypress."""
    fps_alpha = 0.1
    fps_smoothed = 0.0
    prev_t = time.monotonic()

    try:
        for frame in source:
            now = time.monotonic()
            dt = max(now - prev_t, 1e-6)
            prev_t = now
            inst_fps = 1.0 / dt
            if fps_smoothed == 0.0:
                fps_smoothed = inst_fps
            else:
                fps_smoothed = fps_alpha * inst_fps + (1.0 - fps_alpha) * fps_smoothed

            annotated, smoothed = _process_one_frame(frame, pipeline, cfg, fps_smoothed)

            if log:
                _emit_log_line(smoothed, frame)
            if on_frame is not None:
                on_frame(frame, annotated, smoothed)

            if show_window:
                cv2.imshow(window_name, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        source.close()
        if show_window:
            cv2.destroyAllWindows()


def _run_image_mode(args: argparse.Namespace, cfg: Config) -> int:
    """Static-image verification path: feed one frame ≥3 times, save the last render."""
    img = cv2.imread(args.image)
    if img is None:
        print(f"--image: cannot read {args.image!r}", file=sys.stderr)
        return 2
    n = max(3, int(args.image_frames))
    frames = [img.copy() for _ in range(n)]
    source = FakeFrameSource(frames)
    pipeline = build_pipeline(cfg)

    last_annotated: list[np.ndarray] = []  # mutable cell

    def grab(_: FrameContext, annotated: np.ndarray, __: SmoothResult) -> None:
        last_annotated.clear()
        last_annotated.append(annotated)

    run(source, pipeline, cfg, args.log, show_window=False, on_frame=grab)

    if not last_annotated:
        print("--image: pipeline produced no frames", file=sys.stderr)
        return 3

    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(out_path), last_annotated[-1])
        assert ok, f"cv2.imwrite failed for {out_path}"
        print(f"--image: saved annotated output to {out_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cfg = _cfg_from_args(args)

    if args.image is not None:
        return _run_image_mode(args, cfg)

    if args.video is not None:
        source: FrameSourceProtocol = FrameSource(args.video, cfg)
    else:
        idx = args.camera if args.camera is not None else cfg.CAMERA_INDEX
        source = FrameSource(idx, cfg)

    pipeline = build_pipeline(cfg)
    run(source, pipeline, cfg, args.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
