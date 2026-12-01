"""Geometric feature extraction for hand landmarks and face blendshapes.

Hand features follow the Jarvis / gesture_assistant design (93-D):
  - 63 normalized coords (wrist-centered, max-distance scale)
  - 15 pairwise distances among wrist + fingertips
  - 15 joint angles (arccos at inner finger joints)

Face features remain multimodal-course specific (~56-D):
  - 52 ordered ARKit-compatible blendshapes
  - 4 geometric ratios (EAR L/R, MAR, brow-eye)
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Hand topology (MediaPipe Hands / HandLandmarker)
# ---------------------------------------------------------------------------
NUM_HAND_LANDMARKS = 21
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
PIP_JOINTS = [INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
FINGER_TIPS_NO_THUMB = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

FINGER_CHAINS = [
    [WRIST, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP],
    [WRIST, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP],
    [WRIST, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP],
    [WRIST, RING_MCP, RING_PIP, RING_DIP, RING_TIP],
    [WRIST, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP],
]

DISTANCE_LANDMARKS = [WRIST] + FINGERTIPS
_DISTANCE_PAIRS = list(combinations(DISTANCE_LANDMARKS, 2))
_EPS = 1e-8

NUM_COORD_FEATURES = NUM_HAND_LANDMARKS * 3  # 63
NUM_DISTANCE_FEATURES = len(_DISTANCE_PAIRS)  # 15
NUM_ANGLE_FEATURES = len(FINGER_CHAINS) * 3  # 15
HAND_FEATURE_DIM = NUM_COORD_FEATURES + NUM_DISTANCE_FEATURES + NUM_ANGLE_FEATURES  # 93

# ---------------------------------------------------------------------------
# Face blendshapes + geometry
# ---------------------------------------------------------------------------
BLENDSHAPE_NAMES: list[str] = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
]

FACE_FEATURE_DIM = 56  # 52 blendshapes + 4 ratios
LEFT_EYE = [33, 159, 133, 145]
RIGHT_EYE = [362, 386, 263, 374]
MOUTH = [61, 13, 291, 14]
LEFT_BROW = 70
RIGHT_BROW = 300
LEFT_BROW_LANDMARKS = [70, 63, 105, 66, 107]
RIGHT_BROW_LANDMARKS = [300, 293, 334, 296, 336]


def landmarks_to_array(
    landmarks: Any,
    image_size: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Convert MediaPipe landmarks into (21, 3), optionally aspect-corrected.

    MediaPipe normalizes x by width and y by height. Multiplying by
    ``(width, height, width)`` restores true aspect ratio (Jarvis approach).
    """
    if hasattr(landmarks, "landmark"):
        landmarks = landmarks.landmark

    if isinstance(landmarks, np.ndarray) or (
        isinstance(landmarks, (list, tuple))
        and len(landmarks) > 0
        and not hasattr(landmarks[0], "x")
    ):
        arr = np.asarray(landmarks, dtype=np.float64).reshape(-1, 3)
    else:
        arr = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)

    if arr.shape[0] < NUM_HAND_LANDMARKS:
        raise ValueError(f"Expected {NUM_HAND_LANDMARKS} hand landmarks, got {arr.shape[0]}")
    arr = arr[:NUM_HAND_LANDMARKS, :3].copy()

    if image_size is not None:
        width, height = image_size
        arr = arr * np.array([width, height, width], dtype=np.float64)
    return arr


def normalize_hand_landmarks(points: np.ndarray) -> np.ndarray:
    """Wrist-centering + max-distance scale normalization (Jarvis)."""
    centered = points - points[WRIST]
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < _EPS:
        return centered
    return centered / scale


def _pairwise_distances(normalized: np.ndarray) -> np.ndarray:
    return np.array(
        [np.linalg.norm(normalized[i] - normalized[j]) for i, j in _DISTANCE_PAIRS],
        dtype=np.float64,
    )


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < _EPS:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
    return float(np.arccos(cos_theta))


def _joint_angles(points: np.ndarray) -> np.ndarray:
    angles = []
    for chain in FINGER_CHAINS:
        for k in range(1, 4):
            angles.append(_joint_angle(points[chain[k - 1]], points[chain[k]], points[chain[k + 1]]))
    return np.asarray(angles, dtype=np.float64)


def extract_hand_features(
    landmarks: np.ndarray | Sequence,
    image_size: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Jarvis-style 93-D hand feature vector (translation/scale invariant)."""
    points = landmarks_to_array(landmarks, image_size=image_size)
    normalized = normalize_hand_landmarks(points)
    feats = np.concatenate(
        [normalized.flatten(), _pairwise_distances(normalized), _joint_angles(normalized)]
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    assert feats.shape[0] == HAND_FEATURE_DIM, feats.shape
    return feats


def order_blendshapes(blendshapes: Iterable | dict[str, float] | None) -> np.ndarray:
    scores = {name: 0.0 for name in BLENDSHAPE_NAMES}
    if blendshapes is None:
        return np.asarray([scores[n] for n in BLENDSHAPE_NAMES], dtype=np.float64)

    if isinstance(blendshapes, dict):
        for name, value in blendshapes.items():
            if name in scores:
                scores[name] = float(value)
        return np.asarray([scores[n] for n in BLENDSHAPE_NAMES], dtype=np.float64)

    for item in blendshapes:
        name = getattr(item, "category_name", None) or getattr(item, "name", None)
        score = getattr(item, "score", None)
        if name is None or score is None:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                name, score = item[0], item[1]
            else:
                continue
        if name in scores:
            scores[name] = float(score)
    return np.asarray([scores[n] for n in BLENDSHAPE_NAMES], dtype=np.float64)


def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _aspect_ratio(pts: np.ndarray, indices: Sequence[int]) -> float:
    outer, top, inner, bottom = (pts[i] for i in indices)
    vertical = _euclidean(top, bottom)
    horizontal = _euclidean(outer, inner)
    if horizontal < _EPS:
        return 0.0
    return vertical / horizontal


def extract_face_geometry_ratios(
    landmarks: np.ndarray | Sequence,
    image_size: Optional[Sequence[int]] = None,
) -> np.ndarray:
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("Expected face landmarks shape (N, 3)")
    pts = pts[:, :3].copy()
    if image_size is not None:
        width, height = image_size
        pts = pts * np.array([width, height, width], dtype=np.float64)
    if pts.shape[0] < 468:
        raise ValueError(f"Expected >=468 face landmarks, got {pts.shape[0]}")

    ear_l = _aspect_ratio(pts, LEFT_EYE)
    ear_r = _aspect_ratio(pts, RIGHT_EYE)
    mar = _aspect_ratio(pts, MOUTH)

    left_eye_center = pts[LEFT_EYE].mean(axis=0)
    right_eye_center = pts[RIGHT_EYE].mean(axis=0)
    iod = _euclidean(left_eye_center, right_eye_center) or _EPS
    left_brow_pts = pts[LEFT_BROW_LANDMARKS]
    right_brow_pts = pts[RIGHT_BROW_LANDMARKS]
    # Use full brow arch when available; fall back gracefully if only outer points are populated
    if np.any(left_brow_pts[1:]) and np.any(right_brow_pts[1:]):
        brow_mid = 0.5 * (left_brow_pts.mean(axis=0) + right_brow_pts.mean(axis=0))
    else:
        brow_mid = 0.5 * (pts[LEFT_BROW] + pts[RIGHT_BROW])
    eye_mid = 0.5 * (left_eye_center + right_eye_center)
    brow_eye = _euclidean(brow_mid, eye_mid) / iod
    return np.asarray([ear_l, ear_r, mar, brow_eye], dtype=np.float64)


def extract_face_features(
    blendshapes: Iterable | dict[str, float] | None,
    landmarks: np.ndarray | Sequence | None = None,
    image_size: Optional[Sequence[int]] = None,
) -> np.ndarray:
    blend = order_blendshapes(blendshapes)
    if landmarks is None:
        ratios = np.zeros(4, dtype=np.float64)
    else:
        ratios = extract_face_geometry_ratios(landmarks, image_size=image_size)
    feats = np.concatenate([blend, ratios])
    assert feats.shape[0] == FACE_FEATURE_DIM, feats.shape
    return feats


def hand_feature_names() -> list[str]:
    return [f"f{i}" for i in range(HAND_FEATURE_DIM)]


def face_feature_names() -> list[str]:
    return [f"f{i}" for i in range(FACE_FEATURE_DIM)]
