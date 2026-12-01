"""Unit tests for hand/face feature engineering."""

from __future__ import annotations

import numpy as np
import pytest

from src.perception.features import (
    BLENDSHAPE_NAMES,
    FACE_FEATURE_DIM,
    HAND_FEATURE_DIM,
    extract_face_features,
    extract_hand_features,
    normalize_hand_landmarks,
    order_blendshapes,
)


def _synthetic_hand(scale: float = 1.0, offset: np.ndarray | None = None) -> np.ndarray:
    """Build a plausible open-ish hand landmark cloud."""
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 0.05, size=(21, 3))
    # Stretch fingers along +y from wrist
    for tip, mcp in [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)]:
        base[mcp] = np.array([0.05 * (tip // 4), 0.2, 0.0])
        base[tip] = np.array([0.05 * (tip // 4), 0.45, 0.0])
    base[0] = np.zeros(3)
    base[9] = np.array([0.0, 0.2, 0.0])  # middle MCP for scale
    if offset is None:
        offset = np.zeros(3)
    return base * scale + offset


def _synthetic_face() -> np.ndarray:
    """Minimal 478-point face mesh with usable eye/mouth landmarks."""
    pts = np.zeros((478, 3), dtype=np.float64)
    # Left eye
    pts[33] = [-0.05, 0.05, 0.0]
    pts[159] = [-0.03, 0.07, 0.0]
    pts[133] = [-0.01, 0.05, 0.0]
    pts[145] = [-0.03, 0.03, 0.0]
    # Right eye
    pts[362] = [0.01, 0.05, 0.0]
    pts[386] = [0.03, 0.07, 0.0]
    pts[263] = [0.05, 0.05, 0.0]
    pts[374] = [0.03, 0.03, 0.0]
    # Mouth
    pts[61] = [-0.03, -0.02, 0.0]
    pts[13] = [0.0, 0.0, 0.0]
    pts[291] = [0.03, -0.02, 0.0]
    pts[14] = [0.0, -0.04, 0.0]
    # Brows
    pts[70] = [-0.03, 0.12, 0.0]
    pts[300] = [0.03, 0.12, 0.0]
    return pts


def test_hand_feature_dim():
    feats = extract_hand_features(_synthetic_hand())
    assert feats.shape == (HAND_FEATURE_DIM,)
    assert np.isfinite(feats).all()


def test_hand_translation_invariance():
    base = _synthetic_hand()
    shifted = _synthetic_hand(offset=np.array([3.5, -2.0, 1.25]))
    a = extract_hand_features(base)
    b = extract_hand_features(shifted)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_hand_scale_invariance():
    base = _synthetic_hand(scale=1.0)
    scaled = _synthetic_hand(scale=2.7)
    a = extract_hand_features(base)
    b = extract_hand_features(scaled)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_normalize_hand_wrist_at_origin():
    pts = _synthetic_hand(offset=np.array([1.0, 2.0, 3.0]))
    norm = normalize_hand_landmarks(pts)
    np.testing.assert_allclose(norm[0], np.zeros(3), atol=1e-8)


def test_blendshape_ordering_stable():
    assert len(BLENDSHAPE_NAMES) == 52
    mapping = {"eyeBlinkLeft": 0.9, "jawOpen": 0.4, "browInnerUp": 0.7}
    vec = order_blendshapes(mapping)
    assert vec.shape == (52,)
    assert vec[BLENDSHAPE_NAMES.index("eyeBlinkLeft")] == pytest.approx(0.9)
    assert vec[BLENDSHAPE_NAMES.index("jawOpen")] == pytest.approx(0.4)
    assert vec[BLENDSHAPE_NAMES.index("browInnerUp")] == pytest.approx(0.7)


def test_face_feature_dim_and_ratios():
    blend = {name: 0.0 for name in BLENDSHAPE_NAMES}
    blend["mouthSmileLeft"] = 0.5
    feats = extract_face_features(blend, _synthetic_face())
    assert feats.shape == (FACE_FEATURE_DIM,)
    assert np.isfinite(feats).all()
    # last 4 are geometric ratios
    assert (feats[-4:] >= 0).all()
