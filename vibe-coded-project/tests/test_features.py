"""Unit tests for hand/face feature engineering (Gesture Assistant 93-D hand)."""

from __future__ import annotations

import numpy as np
import pytest

from src.perception.features import (
    BLENDSHAPE_NAMES,
    FACE_FEATURE_DIM,
    HAND_FEATURE_DIM,
    extract_face_features,
    extract_hand_features,
    landmarks_to_array,
    normalize_hand_landmarks,
    order_blendshapes,
)


def _synthetic_hand(scale: float = 1.0, offset: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 5.0, size=(21, 3))
    base[0] = np.array([200.0, 300.0, 0.0])
    base[9] = np.array([200.0, 220.0, 0.0])
    for tip, mcp in [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)]:
        base[mcp] = base[0] + np.array([10.0 * (tip // 4), -40.0, 0.0])
        base[tip] = base[0] + np.array([10.0 * (tip // 4), -120.0, 0.0])
    if offset is None:
        offset = np.zeros(3)
    return base * scale + offset


def _synthetic_face() -> np.ndarray:
    pts = np.zeros((478, 3), dtype=np.float64)
    pts[33] = [-0.05, 0.05, 0.0]
    pts[159] = [-0.03, 0.07, 0.0]
    pts[133] = [-0.01, 0.05, 0.0]
    pts[145] = [-0.03, 0.03, 0.0]
    pts[362] = [0.01, 0.05, 0.0]
    pts[386] = [0.03, 0.07, 0.0]
    pts[263] = [0.05, 0.05, 0.0]
    pts[374] = [0.03, 0.03, 0.0]
    pts[61] = [-0.03, -0.02, 0.0]
    pts[13] = [0.0, 0.0, 0.0]
    pts[291] = [0.03, -0.02, 0.0]
    pts[14] = [0.0, -0.04, 0.0]
    pts[70] = [-0.03, 0.12, 0.0]
    pts[300] = [0.03, 0.12, 0.0]
    return pts


def test_hand_feature_dim():
    feats = extract_hand_features(_synthetic_hand())
    assert feats.shape == (HAND_FEATURE_DIM,)
    assert HAND_FEATURE_DIM == 93
    assert np.isfinite(feats).all()


def test_hand_translation_invariance():
    base = _synthetic_hand()
    shifted = _synthetic_hand(offset=np.array([350.0, -120.0, 25.0]))
    a = extract_hand_features(base)
    b = extract_hand_features(shifted)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_hand_scale_invariance():
    base = _synthetic_hand(scale=1.0)
    scaled = _synthetic_hand(scale=2.7)
    a = extract_hand_features(base)
    b = extract_hand_features(scaled)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_aspect_correction_changes_geometry():
    norm = np.linspace(0, 1, 63).reshape(21, 3)
    a = landmarks_to_array(norm, image_size=(640, 480))
    b = landmarks_to_array(norm, image_size=(1280, 720))
    assert not np.allclose(a, b)


def test_normalize_hand_wrist_at_origin():
    pts = _synthetic_hand(offset=np.array([10.0, 20.0, 30.0]))
    norm = normalize_hand_landmarks(pts)
    np.testing.assert_allclose(norm[0], np.zeros(3), atol=1e-8)


def test_blendshape_ordering_stable():
    assert len(BLENDSHAPE_NAMES) == 52
    mapping = {"eyeBlinkLeft": 0.9, "jawOpen": 0.4, "browInnerUp": 0.7}
    vec = order_blendshapes(mapping)
    assert vec.shape == (52,)
    assert vec[BLENDSHAPE_NAMES.index("eyeBlinkLeft")] == pytest.approx(0.9)


def test_face_feature_dim_and_ratios():
    blend = {name: 0.0 for name in BLENDSHAPE_NAMES}
    blend["mouthSmileLeft"] = 0.5
    feats = extract_face_features(blend, _synthetic_face(), image_size=(640, 480))
    assert feats.shape == (FACE_FEATURE_DIM,)
    assert np.isfinite(feats).all()
