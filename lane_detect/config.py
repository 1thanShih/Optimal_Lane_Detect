"""Single source of truth for tunable parameters.

The pipeline modules import ``Config`` and treat it as read-only. ``main.py``
constructs one instance after CLI parsing and passes it to every stage.
Test code should construct its own Config to avoid leaking state across tests.

Note: this module deliberately depends only on the standard library. It must
never import cv2, numpy, or any pipeline module.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    """Frozen container of every tunable knob in the pipeline.

    All fields are immutable after creation; they are intended to be passed
    around as a single source of truth.  The inline comments below describe the
    practical effect of each knob so that users can tune the system without
    reading the source code.
    """

    # ------- Capture --------------------------------------------------------
    # Index of the USB camera (or video source) used by `capture.py`.
    CAMERA_INDEX: int = 0
    # Desired width/height of each captured frame.  Frames are resized to
    # this resolution before any processing; larger values give more detail
    # but increase CPU load.
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    TARGET_FPS: int = 30

    # ------- Preprocess -----------------------------------------------------
    
    # Kernel size for Gaussian blur; must be odd. Larger kernels smooth more
    # noise but can erase thin lane markings.
    BLUR_KERNEL: int = 5

    # Block size for adaptive thresholding (must be odd). Used only when
    # `USE_OTSU_FALLBACK` is False.
    ADAPTIVE_BLOCK_SIZE: int = 25
    
    # Constant subtracted from the mean in adaptive thresholding.
    ADAPTIVE_C: int = 10
    
    # Default to Otsu: the lanes on the TurtleBot floor are thick dark stripes on a
    # near-white background, which Otsu's single global threshold captures as filled
    # regions. Adaptive thresholding would treat them as edges only (block_size << lane
    # width). Flip to False to test adaptive on Pi if lighting becomes uneven.
    USE_OTSU_FALLBACK: bool = True
    # Kernel size for morphological opening (remove small speckles).
    MORPH_OPEN_KERNEL: int = 3
    # Kernel size for morphological closing (fill small gaps). Larger values
    # merge nearby fragments but can also wipe thin lane lines.
    MORPH_CLOSE_KERNEL: int = 9
    
    # If True, strictly crop the image using the ROI mask during preprocessing.
    # If False, the full image is processed to preserve lane continuity, and ROI is 
    # only used as a reference boundary for tracking logic.
    STRICT_ROI: bool = True
    # ROI polygon as (x_ratio, y_ratio) tuples in CCW order, bottom half full width
    # by default (matches legacy ref/file/lane_detection_HGL_v2.py).
    # Normalised ROI polygon (x_ratio, y_ratio) in counter‑clockwise order.
    # The default covers the lower half of the image, matching the original
    # reference implementation.  Adjusting these ratios lets you focus on a
    # different vertical region (e.g. a higher ROI for a forward‑looking camera).
    ROI_POLYGON_RATIOS: tuple[tuple[float, float], ...] = (
        (0.0, 1.0),
        (0.0, 0.45),
        (1.0, 0.45),
        (1.0, 1.0),
    )

    # ------- Detect ---------------------------------------------------------
    # Minimum contour area (in pixels) to be considered a lane line.
    # Smaller contours are usually noise; raising this value makes the system
    # more robust to speckles but may discard tiny lane fragments.
    MIN_CONTOUR_AREA: float = 500.0

    # ------- Tracker --------------------------------------------------------
    # Maximum number of consecutive frames a side may be missing before
    # the tracker forgets its previous position.
    MAX_MEMORY_FRAMES: int = 15
    # IoU threshold for matching a new contour with the previous frame's bounding
    # box.  Lower values make matching stricter; higher values tolerate more drift.
    OVERLAP_IOU_THRESHOLD: float = 0.15

    # ------- Fit ------------------------------------------------------------
    # Degree of polynomial used by the (optional) fitting stage. 2 = quadratic.
    POLY_DEGREE: int = 2
    # Minimum vertical span a contour must cover to be considered for fitting.
    MIN_Y_SPAN: int = 30  # px; reject if (y_max - y_min) < this
    # Maximum absolute quadratic coefficient; filters out overly curved fits.
    MAX_ABS_A: float = 0.01  # px / y**2; reject when |a| larger (over-curved)
    # Number of bins used when fitting the upper/lower lane boundaries.
    EDGE_Y_BINS: int = 20

    # ------- Measure --------------------------------------------------------
    # Ratio (0‑1) of image height where the anchor point is placed. 0.85 places
    # the measurement line near the bottom of the image.
    ANCHOR_RATIO: float = 0.50
    # Number of recent lane‑width samples kept for width‑estimation when only one
    # side is visible.
    LANE_WIDTH_HISTORY_LEN: int = 30

    # ------- Smooth ---------------------------------------------------------
    # Smoothing backend – either a Kalman filter or an exponential moving
    # average (EMA).  Kalman gives more realistic physical dynamics; EMA is cheap.
    SMOOTH_BACKEND: str = "kalman"  # "kalman" | "ema"
    # Kalman process noise (Q) and measurement noise (R) for the offset.
    KALMAN_Q_OFFSET: float = 0.5
    KALMAN_R_OFFSET: float = 4.0
    # Same for yaw (when yaw calculation is enabled).
    KALMAN_Q_YAW: float = 0.1
    KALMAN_R_YAW: float = 1.0
    # EMA blending factor (alpha). Larger values follow recent measurements more
    # closely.
    EMA_ALPHA: float = 0.4
    # How many future frames can be predicted when no lane is detected.
    MAX_PREDICT_FRAMES: int = 15

    # ------- Visualize ------------------------------------------------------
    # BGR (OpenCV order) colour palette used by the visualiser.
    COLOR_LEFT_BGR: tuple[int, int, int] = (0, 0, 255)   # Red for left lane
    COLOR_RIGHT_BGR: tuple[int, int, int] = (255, 0, 0)  # Blue for right lane
    COLOR_CENTER_BGR: tuple[int, int, int] = (0, 255, 255)  # Cyan for lane centre
    COLOR_ROI_BGR: tuple[int, int, int] = (0, 200, 0)   # Green ROI outline
    COLOR_ANCHOR_BGR: tuple[int, int, int] = (255, 255, 255)  # White anchor point
    COLOR_TEXT_OK_BGR: tuple[int, int, int] = (255, 255, 255)  # White status text
    COLOR_TEXT_PREDICTED_BGR: tuple[int, int, int] = (0, 255, 255)  # Cyan when predicted
    COLOR_TEXT_NONE_BGR: tuple[int, int, int] = (160, 160, 160)  # Gray when no lane
    FONT_SCALE: float = 0.6
    LANE_FILL_ALPHA: float = 0.45  # Blend factor for filled lane regions

    # Internal — used only by tests / future hooks; populated nowhere yet.
    # Reserved for future extensions; left empty on purpose.
    _reserved: tuple[str, ...] = field(default_factory=tuple)

    # -------------------------------------------------------
    # NEW FEATURE: yaw calculation mode selection
    # -------------------------------------------------------
    # When False (default) the system uses the lightweight
    # contour‑averaging method (scheme A) and reports yaw = 0.0.
    # When True the pipeline falls back to scheme B which fits a
    # line (or quadratic curve) to each side and computes yaw from the
    # slope.  This is more computationally expensive but provides a true
    # heading angle.  Users can enable it via `--enable-yaw-b` CLI flag or
    # by overriding the config in code: `Config(ENABLE_YAW_B=True)`.
    ENABLE_YAW_B: bool = False
