"""Geometric feature extraction for hand landmarks and face blendshapes."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

# Canonical ARKit-compatible blendshape order (MediaPipe FaceLandmarker)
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

HAND_FEATURE_DIM = 36
FACE_FEATURE_DIM = 56  # 52 blendshapes + 4 ratios

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

# Consecutive bone chains for interior joint angles (15 angles)
FINGER_CHAINS = [
    [WRIST, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP],
    [WRIST, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP],
    [WRIST, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP],
    [WRIST, RING_MCP, RING_PIP, RING_DIP, RING_TIP],
    [WRIST, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP],
]

# Face mesh landmark indices commonly used for EAR / MAR (MediaPipe Face Mesh topology)
# Left eye: outer, top, inner, bottom approximations
LEFT_EYE = [33, 159, 133, 145]
RIGHT_EYE = [362, 386, 263, 374]
MOUTH = [61, 13, 291, 14]  # left, top, right, bottom
LEFT_BROW = 70
RIGHT_BROW = 300
NOSE_BRIDGE = 6


def _as_xyz(landmarks: np.ndarray | Sequence) -> np.ndarray:
    """Convert landmarks to (N, 3) float array."""
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.ndim == 1:
        raise ValueError("Expected landmark array with shape (N, 3) or list of points")
    if arr.shape[-1] >= 3:
        return arr[:, :3].copy()
    raise ValueError(f"Landmark last dimension must be >= 3, got {arr.shape}")


def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _cosine_angle(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-8) -> float:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < eps or n2 < eps:
        return 0.0
    cos = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.clip(cos, -1.0, 1.0))


def normalize_hand_landmarks(landmarks: np.ndarray | Sequence) -> np.ndarray:
    """Translate relative to wrist and scale by wrist→middle-MCP distance."""
    pts = _as_xyz(landmarks)
    if pts.shape[0] < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {pts.shape[0]}")
    wrist = pts[WRIST]
    centered = pts - wrist
    scale = _euclidean(pts[WRIST], pts[MIDDLE_MCP])
    if scale < 1e-8:
        scale = 1e-8
    return centered / scale


def extract_hand_features(landmarks: np.ndarray | Sequence) -> np.ndarray:
    """
    Extract scale- and translation-invariant hand features (~36 dims).

    - 15 pairwise distances (5 fingertips→wrist + adjacent fingertip pairs + MCP spans)
    - 15 interior finger joint angles (cosine between consecutive bone vectors)
    - 6 summary extras (thumb-index proximity, mean tip distance, curl proxies)
    """
    norm = normalize_hand_landmarks(landmarks)

    distances: list[float] = []
    # 5 fingertip-to-wrist distances
    for tip in FINGERTIPS:
        distances.append(_euclidean(norm[tip], norm[WRIST]))
    # 4 adjacent fingertip distances
    for a, b in zip(FINGERTIPS[:-1], FINGERTIPS[1:]):
        distances.append(_euclidean(norm[a], norm[b]))
    # 6 additional structural distances for a stable 15-d distance block
    structural_pairs = [
        (INDEX_MCP, PINKY_MCP),
        (THUMB_TIP, INDEX_TIP),
        (INDEX_MCP, MIDDLE_MCP),
        (MIDDLE_MCP, RING_MCP),
        (RING_MCP, PINKY_MCP),
        (THUMB_MCP, INDEX_MCP),
    ]
    for a, b in structural_pairs:
        distances.append(_euclidean(norm[a], norm[b]))
    distances = distances[:15]

    angles: list[float] = []
    for chain in FINGER_CHAINS:
        # 3 interior joints per finger (bones i→i+1 vs i+1→i+2) = 15 total
        for i in range(len(chain) - 2):
            v1 = norm[chain[i + 1]] - norm[chain[i]]
            v2 = norm[chain[i + 2]] - norm[chain[i + 1]]
            angles.append(_cosine_angle(v1, v2))
    angles = angles[:15]

    tip_dists = [distances[i] for i in range(5)]
    extras = [
        _euclidean(norm[THUMB_TIP], norm[INDEX_TIP]),  # pinch proximity
        float(np.mean(tip_dists)),
        float(np.std(tip_dists)),
        float(np.mean(angles)),
        distances[0],  # thumb extension proxy
        distances[1],  # index extension proxy
    ]

    feats = np.asarray(distances + angles + extras, dtype=np.float64)
    assert feats.shape[0] == HAND_FEATURE_DIM, feats.shape
    return feats


def order_blendshapes(
    blendshapes: Iterable | dict[str, float] | None,
) -> np.ndarray:
    """
    Return a length-52 vector ordered by BLENDSHAPE_NAMES.

    Accepts MediaPipe Categories (objects with .category_name / .score),
    a name→score mapping, or None.
    """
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
            # allow (name, score) tuples
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                name, score = item[0], item[1]
            else:
                continue
        if name in scores:
            scores[name] = float(score)
    return np.asarray([scores[n] for n in BLENDSHAPE_NAMES], dtype=np.float64)


def _aspect_ratio(pts: np.ndarray, indices: Sequence[int]) -> float:
    """Vertical/horizontal aspect ratio for a 4-point contour (outer, top, inner, bottom)."""
    outer, top, inner, bottom = (pts[i] for i in indices)
    vertical = _euclidean(top, bottom)
    horizontal = _euclidean(outer, inner)
    if horizontal < 1e-8:
        return 0.0
    return vertical / horizontal


def extract_face_geometry_ratios(landmarks: np.ndarray | Sequence) -> np.ndarray:
    """EAR left/right, MAR, and brow-to-eye distance normalized by inter-ocular distance."""
    pts = _as_xyz(landmarks)
    if pts.shape[0] < 468:
        # Some FaceLandmarker outputs use 478 landmarks; require at least classic 468.
        raise ValueError(f"Expected >=468 face landmarks, got {pts.shape[0]}")

    ear_l = _aspect_ratio(pts, LEFT_EYE)
    ear_r = _aspect_ratio(pts, RIGHT_EYE)
    mar = _aspect_ratio(pts, MOUTH)

    left_eye_center = pts[LEFT_EYE].mean(axis=0)
    right_eye_center = pts[RIGHT_EYE].mean(axis=0)
    iod = _euclidean(left_eye_center, right_eye_center)
    if iod < 1e-8:
        iod = 1e-8

    brow_mid = 0.5 * (pts[LEFT_BROW] + pts[RIGHT_BROW])
    eye_mid = 0.5 * (left_eye_center + right_eye_center)
    brow_eye = _euclidean(brow_mid, eye_mid) / iod

    return np.asarray([ear_l, ear_r, mar, brow_eye], dtype=np.float64)


def extract_face_features(
    blendshapes: Iterable | dict[str, float] | None,
    landmarks: np.ndarray | Sequence | None = None,
) -> np.ndarray:
    """Combine 52 ordered blendshape scores with 4 geometric ratios (~56 dims)."""
    blend = order_blendshapes(blendshapes)
    if landmarks is None:
        ratios = np.zeros(4, dtype=np.float64)
    else:
        ratios = extract_face_geometry_ratios(landmarks)
    feats = np.concatenate([blend, ratios])
    assert feats.shape[0] == FACE_FEATURE_DIM, feats.shape
    return feats


def hand_feature_names() -> list[str]:
    return [f"f{i}" for i in range(HAND_FEATURE_DIM)]


def face_feature_names() -> list[str]:
    return [f"f{i}" for i in range(FACE_FEATURE_DIM)]
