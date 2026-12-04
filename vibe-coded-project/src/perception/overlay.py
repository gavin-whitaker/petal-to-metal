"""Shared OpenCV landmark overlay drawing helpers for CLI and Qt preview."""

from __future__ import annotations

import cv2
import numpy as np

from src.perception.features import LEFT_BROW_LANDMARKS, RIGHT_BROW_LANDMARKS

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def draw_hand_skeleton(frame: np.ndarray, landmarks_norm: np.ndarray) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _z in landmarks_norm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 220, 80), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, (0, 255, 255), -1, cv2.LINE_AA)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = 20
    cv2.rectangle(
        frame,
        (max(0, min(xs) - pad), max(0, min(ys) - pad)),
        (min(w, max(xs) + pad), min(h, max(ys) + pad)),
        (80, 220, 80),
        2,
    )


def draw_face_mesh_sparse(frame: np.ndarray, landmarks_norm: np.ndarray) -> None:
    """Draw a light face outline + eyebrow arches so expression tracking is visible."""
    h, w = frame.shape[:2]
    key = [33, 133, 362, 263, 61, 291, 13, 14, 1, 152]
    for idx in key:
        if idx < len(landmarks_norm):
            x, y = int(landmarks_norm[idx, 0] * w), int(landmarks_norm[idx, 1] * h)
            cv2.circle(frame, (x, y), 2, (0, 200, 255), -1, cv2.LINE_AA)
    for brow_chain in (LEFT_BROW_LANDMARKS, RIGHT_BROW_LANDMARKS):
        pts = [
            (int(landmarks_norm[i, 0] * w), int(landmarks_norm[i, 1] * h))
            for i in brow_chain
            if i < len(landmarks_norm)
        ]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, (255, 220, 0), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 2, (255, 255, 0), -1, cv2.LINE_AA)
