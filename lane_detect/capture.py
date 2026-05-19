"""Frame sources: live USB camera, video file, and an in-memory fake for tests.

``FrameSource`` is the only place ``cv2.VideoCapture`` lives. It is an iterator
of :class:`FrameContext`. Open failure raises ``RuntimeError`` immediately in
``__init__`` per doc/design.md §3.2 — pipeline modules never have to defend
against an unopen source.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from typing import Protocol

import cv2
import numpy as np

from lane_detect.config import Config
from lane_detect.types import FrameContext


class FrameSourceProtocol(Protocol):
    """Structural type used by ``main.run`` so it can accept the fake source."""

    def __iter__(self) -> Iterator[FrameContext]: ...
    def __next__(self) -> FrameContext: ...
    def close(self) -> None: ...


class FrameSource:
    """OpenCV-backed iterator over BGR frames from a camera index or video path."""

    def __init__(self, source: int | str, cfg: Config) -> None:
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"FrameSource: cannot open {source!r}")

        if isinstance(source, int):
            # Best-effort apply target resolution / FPS to a live camera.
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
            self._cap.set(cv2.CAP_PROP_FPS, cfg.TARGET_FPS)

        self._frame_idx: int = -1
        self._t0 = time.monotonic()

    def __iter__(self) -> FrameSource:
        return self

    def __next__(self) -> FrameContext:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise StopIteration
        self._frame_idx += 1
        h, w = frame.shape[:2]
        return FrameContext(
            bgr=frame,
            timestamp=time.monotonic() - self._t0,
            frame_idx=self._frame_idx,
            width=int(w),
            height=int(h),
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class FakeFrameSource:
    """Drive the pipeline from an in-memory list of BGR frames. For tests only."""

    def __init__(self, frames: Iterable[np.ndarray]) -> None:
        self._frames: list[np.ndarray] = list(frames)
        self._idx: int = -1
        self._t0 = time.monotonic()

    def __iter__(self) -> FakeFrameSource:
        return self

    def __next__(self) -> FrameContext:
        self._idx += 1
        if self._idx >= len(self._frames):
            raise StopIteration
        frame = self._frames[self._idx]
        h, w = frame.shape[:2]
        return FrameContext(
            bgr=frame,
            timestamp=time.monotonic() - self._t0,
            frame_idx=self._idx,
            width=int(w),
            height=int(h),
        )

    def close(self) -> None:  # pragma: no cover - no-op
        return None
