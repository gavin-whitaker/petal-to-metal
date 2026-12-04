"""Unit tests for profile, trigger engine, macro runner, custom gestures, and assistant core."""

from __future__ import annotations

import numpy as np

from src.engine.assistant import AssistantCore
from src.engine.macros import MacroRunner, validate_step, window_bounds_for
from src.engine.triggers import TriggerEngine
from src.models.custom_gestures import SampleStore, retrain_custom_hand_model
from src.perception.tracker import FramePerception
from src.profile import Binding, Macro, Profile, default_profile, load_profile, save_profile, validate_profile


def test_profile_roundtrip_and_validation(tmp_path):
    p = tmp_path / "profile.json"
    prof = default_profile()
    save_profile(prof, p)
    loaded = load_profile(p)
    assert loaded.settings.fusion_mode == prof.settings.fusion_mode
    assert set(loaded.macros.keys()) == set(prof.macros.keys())
    assert validate_profile(loaded) == []

    loaded.bindings.append(Binding(id="dup", gesture="peace", hand="any", face="any", trigger="tap", macro="missing_macro"))
    warnings = validate_profile(loaded)
    assert any("missing macro" in w for w in warnings)
    assert any("Duplicate binding" in w for w in warnings)


def test_trigger_engine_tap_hold_combo_and_deferral():
    bindings = [
        Binding(id="tap_peace", gesture="peace", hand="left", face="any", trigger="tap", macro="m_tap"),
        Binding(id="hold_peace", gesture="peace", hand="left", face="any", trigger="hold", seconds=0.5, macro="m_hold"),
        Binding(id="combo_fist", gesture="fist", hand="any", face="any", trigger="combo", then="open_palm", within=1.0, macro="m_combo"),
    ]
    eng = TriggerEngine(bindings, fusion_mode="hand")

    # Wrong hand should not match left-only binding
    assert eng.update("peace", hand="right", face="neutral", now=0.0) == []
    assert eng.update(None, hand="right", face="neutral", now=0.1) == []

    # Tap deferred while hold is also bound; release early -> fires tap
    assert eng.update("peace", hand="left", face="neutral", now=1.0) == []
    assert eng.hold_progress(1.25) > 0.4
    ev = eng.update(None, hand="left", face="neutral", now=1.3)
    assert [e.macro for e in ev] == ["m_tap"]

    # Hold past 0.5s -> fires hold, release does NOT fire deferred tap
    assert eng.update("peace", hand="left", face="neutral", now=2.0) == []
    ev_hold = eng.update("peace", hand="left", face="neutral", now=2.6)
    assert [e.macro for e in ev_hold] == ["m_hold"]
    assert eng.update(None, hand="left", face="neutral", now=2.7) == []

    # Combo fist -> open_palm within 1.0s
    assert eng.update("fist", hand="right", face="neutral", now=3.0) == []
    assert eng.update(None, hand="right", face="neutral", now=3.1) == []
    ev_combo = eng.update("open_palm", hand="right", face="neutral", now=3.5)
    assert [e.macro for e in ev_combo] == ["m_combo"]


def test_trigger_engine_face_cue_filter():
    bindings = [
        Binding(id="eyebrow_shot", gesture="pinch", hand="any", face="eyebrow_raise", trigger="tap", macro="screenshot"),
    ]
    eng = TriggerEngine(bindings, fusion_mode="compound")
    assert eng.update("pinch", hand="right", face="neutral", now=0.0) == []
    assert eng.update(None, hand="right", face="neutral", now=0.1) == []
    ev = eng.update("pinch", hand="right", face="eyebrow_raise", now=0.5)
    assert [e.macro for e in ev] == ["screenshot"]


def test_macros_validation_and_window_bounds():
    assert validate_step({"type": "window", "position": "left_half"}) is None
    assert validate_step({"type": "window", "position": "invalid"}) is not None
    assert window_bounds_for("left_half", 0, 0, 1920, 1080) == (0, 0, 960, 1080)
    assert window_bounds_for("right_half", 0, 0, 1920, 1080) == (960, 0, 960, 1080)

    runner = MacroRunner(dry_run=True)
    res = runner.run_sync(Macro(id="test", name="Test", steps=[{"type": "media_key", "key": "play_pause"}]))
    assert res.startswith("DRY_RUN:")
    runner.shutdown()


def test_custom_gesture_store_and_retrain(tmp_path):
    store = SampleStore(root=tmp_path / "samples")
    rng = np.random.default_rng(7)
    pts = rng.normal(0.0, 10.0, size=(20, 21, 3))
    pts[:, 0, :] = [200.0, 300.0, 0.0]
    count = store.add_samples("rock_on", pts)
    assert count == 20
    assert store.list_gestures() == {"rock_on": 20}

    artifact, acc, classes = retrain_custom_hand_model(
        store, out_dir=tmp_path / "models", epochs=5
    )
    assert artifact.exists()
    assert "rock_on" in classes
    assert 0.0 <= acc <= 1.0


def test_assistant_core_smoke():
    prof = default_profile()
    prof.settings.dry_run = True
    core = AssistantCore(prof)
    st = core.process_perception(FramePerception(), timestamp=0.0)
    assert st.hand_label == "neutral"
    assert st.face_label == "neutral"
    core.shutdown()
