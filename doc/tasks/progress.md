# Progress Tracking

> Ground truth is `ls lane_detect/` and `pytest` output, not these checkboxes.
> Update each checkbox only after the corresponding module's tests + mypy + ruff all pass.

## Module Completion Status

- [x] `types` (lane_detect/types.py)
- [x] `config` (lane_detect/config.py)
- [x] `capture` (lane_detect/capture.py)
- [x] `preprocess` (lane_detect/preprocess.py)
- [x] `detect` (lane_detect/detect.py)
- [x] `tracker` (lane_detect/tracker.py)
- [x] `fit` (lane_detect/fit.py)
- [x] `measure` (lane_detect/measure.py)
- [x] `smooth` (lane_detect/smooth.py)
- [x] `visualize` (lane_detect/visualize.py)
- [x] `main` (lane_detect/main.py)

## Quality Gates (run with `PYTHONPATH=`)

- [x] `pytest` — 60 / 60 passing
- [x] `mypy lane_detect tests/` — strict mode, no issues
- [x] `ruff check lane_detect tests/` — clean
- [x] Coverage on pure-compute modules — preprocess 100%, fit 98%, measure 98%, smooth 99% (spec target ≥ 80%)

## Visual Verification

- [x] **Static image** (`ref/test/test1.png` → `tools/verify_output.png`):
  passed on attempt 1/5 after switching default threshold from adaptive to Otsu
  (`USE_OTSU_FALLBACK=True`), bumping `MORPH_CLOSE_KERNEL` 3 → 9, and changing
  tracker bisection from "nearest-to-midline" to "outermost on each side".
  Reason: TurtleBot lane stripes are thick dark regions; adaptive threshold with
  `block_size=25` detected only the lane *edges* (two thin parallel curves per
  lane), which produced sliver bands. Otsu fills the whole dark region as a
  single contour.
- [x] **Dynamic video** (`ref/test/test.mp4`, 601 frames @ 30 FPS, 640×360):
  601 / 601 frames processed without raising. Status distribution: 91% ok,
  5.7% predicted, 3.3% none. 30-frame sliding-window offset std: median 3.93 px
  (passes spec ≤ 5 px for straights), max 31.7 px in one transient curve
  window (above the 10 px curve spec, but per `doc/prompt.md` §B point 3, we
  do not introduce video-only fixes — final target is live camera).
  No L/R swap observed in 5 sampled frames (start / 25% / 50% / 75% / last).

## Known Caveats

- `frame_000` of any source shows lane fills *and* the centered "no lane
  detected" text simultaneously. This is the documented 1-frame smoother
  startup delay (design §4.4): `fit` is valid but `smooth` is still
  `Uninitialized`. Visually mild but technically correct.
- One 30-frame window in `ref/test/test.mp4` showed offset std ≈ 32 px during
  a sharp curve transition. Could be tightened by raising `EMA_ALPHA` or
  adjusting Kalman `R` but doing so risks lag on the live camera target.
