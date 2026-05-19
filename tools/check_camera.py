"""One-off helper to confirm a USB camera can be opened by OpenCV.

Not part of the lane_detect package. Run directly:
    python tools/check_camera.py            # uses index 0
    python tools/check_camera.py --camera 1
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--seconds", type=float, default=3.0, help="preview duration")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[check_camera] Failed to open camera index {args.camera}", file=sys.stderr)
        return 1

    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if not ok:
            print("[check_camera] Frame read failed mid-stream", file=sys.stderr)
            cap.release()
            return 2
        cv2.imshow("check_camera", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[check_camera] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
