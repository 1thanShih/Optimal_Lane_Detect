"""Per-frame image cleaning: gray, blur, threshold, morph, ROI mask.

Pure function ``process(frame, cfg) -> PreprocessResult``. No mutable state,
no cv2.imshow / VideoCapture. Threshold method is adaptive by default; flip
``cfg.USE_OTSU_FALLBACK`` to switch to Otsu (per spec §10 / design §3.3).

Lane markings are dark on the light floor (see ``ref/test/test1.png``), so we
use ``THRESH_BINARY_INV`` — lane pixels end up as 255 in the binary mask.
"""

from __future__ import annotations

import cv2
import numpy as np

from lane_detect.config import Config
from lane_detect.types import FrameContext, PreprocessResult


def _build_roi_mask(height: int, width: int, cfg: Config) -> np.ndarray:
    """Rasterize the ROI polygon from ratio-coordinates into a uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    poly = np.array(
        [(int(rx * width), int(ry * height)) for rx, ry in cfg.ROI_POLYGON_RATIOS],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [poly], 255)
    return mask


def process(frame: FrameContext, cfg: Config) -> PreprocessResult:
    """Run gray → blur → threshold → morph → ROI on a single frame."""
    gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)

    k = cfg.BLUR_KERNEL | 1  # ensure odd
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    if cfg.USE_OTSU_FALLBACK:
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        block = cfg.ADAPTIVE_BLOCK_SIZE | 1
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            cfg.ADAPTIVE_C,
        )

    open_k = cv2.getStructuringElement(
        cv2.MORPH_RECT, (cfg.MORPH_OPEN_KERNEL, cfg.MORPH_OPEN_KERNEL)
    )
    close_k = cv2.getStructuringElement(
        cv2.MORPH_RECT, (cfg.MORPH_CLOSE_KERNEL, cfg.MORPH_CLOSE_KERNEL)
    )
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)

    roi_mask = _build_roi_mask(frame.height, frame.width, cfg)
    
    if getattr(cfg, "STRICT_ROI", False):
        masked_binary = cv2.bitwise_and(cleaned, roi_mask)
    else:
        masked_binary = cleaned

    return PreprocessResult(
        gray=blurred,
        binary=cleaned,
        roi_mask=roi_mask,
        masked_binary=masked_binary,
    )
