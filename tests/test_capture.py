"""Unit tests for capture module — only FakeFrameSource is exercised here.

Real ``FrameSource`` requires a camera or video file; that path is covered by
the smoke test in test_main.py via mocking / real video, not here.
"""

from __future__ import annotations

import numpy as np
import pytest

from lane_detect.capture import FakeFrameSource


def _make_frame(value: int) -> np.ndarray:
    return np.full((48, 64, 3), value, dtype=np.uint8)


def test_fake_frame_source_iterates_in_order() -> None:
    frames = [_make_frame(i * 10) for i in range(3)]
    source = FakeFrameSource(frames)
    out = list(source)
    assert len(out) == 3
    for idx, ctx in enumerate(out):
        assert ctx.frame_idx == idx
        assert ctx.width == 64
        assert ctx.height == 48
        assert ctx.bgr.shape == (48, 64, 3)
        assert int(ctx.bgr[0, 0, 0]) == idx * 10


def test_fake_frame_source_stop_iteration_when_exhausted() -> None:
    source = FakeFrameSource([_make_frame(0)])
    next(source)
    with pytest.raises(StopIteration):
        next(source)


def test_fake_frame_source_timestamp_monotonic() -> None:
    source = FakeFrameSource([_make_frame(0), _make_frame(0)])
    t1 = next(source).timestamp
    t2 = next(source).timestamp
    assert t2 >= t1


def test_fake_frame_source_close_is_noop() -> None:
    source = FakeFrameSource([_make_frame(0)])
    # close() should not raise even before iteration
    source.close()
