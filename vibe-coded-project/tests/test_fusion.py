"""Unit tests for fusion trigger modes and Gesture Assistant debounce."""

from __future__ import annotations

from src.engine.debouncer import TemporalDebouncer
from src.engine.fusion import FusionEngine


def _config(mode: str = "hand", cooldown: float = 0.0, window: int = 5) -> dict:
    return {
        "confidence": {"hand_min": 0.5, "face_min": 0.5},
        "fusion": {
            "mode": mode,
            "window_size": window,
            "consistency_threshold": max(1, window // 2 + 1) if window > 1 else 1,
            "cooldown_seconds": cooldown,
            "repeat_labels": ["open_palm", "fist"],
        },
        "hand_macros": {
            "peace": "play_pause",
            "pinch": "screenshot",
            "open_palm": "volume_up",
        },
        "compound_macros": [
            {"hand": "peace", "face": "mouth_open", "action": "play_pause"},
            {"hand": "pinch", "face": "left_wink", "action": "screenshot"},
        ],
    }


def test_hand_mode_fires_without_face_unlock():
    engine = FusionEngine(_config("hand", cooldown=0.0, window=1))
    d = engine.update("peace", 0.95, "neutral", 0.9, timestamp=0.0)
    assert d.triggered is True
    assert d.action == "play_pause"


def test_hand_mode_ignores_neutral_hand():
    engine = FusionEngine(_config("hand", cooldown=0.0, window=1))
    d = engine.update("neutral", 0.95, "mouth_open", 0.95, timestamp=0.0)
    assert d.triggered is False


def test_rearm_requires_release():
    engine = FusionEngine(_config("hand", cooldown=0.0, window=1))
    d1 = engine.update("peace", 0.95, "neutral", 0.9, timestamp=0.0)
    assert d1.triggered is True
    d2 = engine.update("peace", 0.95, "neutral", 0.9, timestamp=1.0)
    assert d2.triggered is False  # still holding — disarmed
    # release
    engine.update("neutral", 0.95, "neutral", 0.9, timestamp=2.0)
    d3 = engine.update("peace", 0.95, "neutral", 0.9, timestamp=3.0)
    assert d3.triggered is True


def test_compound_mode_requires_pair():
    engine = FusionEngine(_config("compound", cooldown=0.0, window=1))
    miss = engine.update("peace", 0.9, "neutral", 0.9, timestamp=0.0)
    assert miss.triggered is False
    hit = engine.update("peace", 0.9, "mouth_open", 0.9, timestamp=1.0)
    assert hit.triggered is True
    assert hit.action == "play_pause"


def test_debouncer_consistency():
    deb = TemporalDebouncer(window_size=5, consistency_threshold=3, cooldown_seconds=0.0)
    assert deb.update("peace", now=0.0) is None
    assert deb.update("peace", now=0.1) is None
    assert deb.update("peace", now=0.2) == "peace"
