"""Camera open helpers (Gesture Assistant fallback across indices)."""

from __future__ import annotations

import cv2


def open_camera(preferred: int = 1, max_index: int = 4, target_fps: int = 30) -> cv2.VideoCapture:
    """Open preferred camera index, falling back to any working index.

    On many Macs with Continuity Camera, index 0 is the phone and the built-in
    webcam is index 1 (same default as Gesture Assistant).
    """
    candidates = [preferred] + [i for i in range(max_index) if i != preferred]
    for index in candidates:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                if index != preferred:
                    print(f"Camera {preferred} unavailable; using camera {index}.")
                cap.set(cv2.CAP_PROP_FPS, target_fps)
                return cap
        cap.release()
    raise RuntimeError(
        "Could not open any camera. Grant Camera access in macOS System Settings "
        "(Privacy & Security -> Camera) or Windows Settings (Privacy -> Camera)."
    )
