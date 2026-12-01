"""Unit tests for multimodal fusion gating and debounce."""

from __future__ import annotations

from src.engine.fusion import FusionEngine


def _config(mode: str = "gated", cooldown: float = 1.5, window: int = 5) -> dict:
    return {
        "confidence": {"hand_min": 0.5, "face_min": 0.5},
        "fusion": {
            "mode": mode,
            "window_size": window,
            "smoothing": "majority",
            "cooldown_seconds": cooldown,
            "unlock_face": "eyebrow_raise",
        },
        "gated_macros": {
            "peace": "play_pause",
            "pinch": "screenshot",
            "open_palm": "volume_up",
        },
        "compound_macros": [
            {"hand": "peace", "face": "eyebrow_raise", "action": "play_pause"},
            {"hand": "pinch", "face": "left_wink", "action": "screenshot"},
        ],
    }


def test_gated_mode_suppresses_without_unlock():
    engine = FusionEngine(_config("gated", cooldown=0.0, window=1))
    # Active hand + neutral face should NOT trigger
    for i in range(3):
        d = engine.update("peace", 0.9, "neutral", 0.9, timestamp=float(i))
        assert d.triggered is False
        assert d.reason == "face_locked"


def test_gated_mode_fires_with_unlock():
    engine = FusionEngine(_config("gated", cooldown=0.0, window=1))
    d = engine.update("peace", 0.95, "eyebrow_raise", 0.95, timestamp=0.0)
    assert d.triggered is True
    assert d.action == "play_pause"


def test_cooldown_debounce():
    engine = FusionEngine(_config("gated", cooldown=1.5, window=1))
    d1 = engine.update("peace", 0.95, "eyebrow_raise", 0.95, timestamp=0.0)
    assert d1.triggered is True
    d2 = engine.update("peace", 0.95, "eyebrow_raise", 0.95, timestamp=0.5)
    assert d2.triggered is False
    assert d2.reason == "cooldown"
    d3 = engine.update("pinch", 0.95, "eyebrow_raise", 0.95, timestamp=2.0)
    assert d3.triggered is True
    assert d3.action == "screenshot"


def test_compound_mode_requires_pair():
    engine = FusionEngine(_config("compound", cooldown=0.0, window=1))
    miss = engine.update("peace", 0.9, "neutral", 0.9, timestamp=0.0)
    assert miss.triggered is False
    hit = engine.update("peace", 0.9, "eyebrow_raise", 0.9, timestamp=1.0)
    assert hit.triggered is True
    assert hit.action == "play_pause"


def test_majority_smoothing_rejects_single_frame_spike():
    engine = FusionEngine(_config("gated", cooldown=0.0, window=5))
    # Fill with neutrals
    for i in range(4):
        engine.update("neutral", 0.9, "neutral", 0.9, timestamp=float(i))
    # Single spike should not immediately unlock+fire via majority
    d = engine.update("peace", 0.99, "eyebrow_raise", 0.99, timestamp=5.0)
    # After one spike, majority still neutral / locked
    assert d.hand_label == "neutral" or d.triggered is False
