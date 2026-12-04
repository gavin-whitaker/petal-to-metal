"""Shared multimodal assistant coordinator used by both CLI and desktop app."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from src.engine.debouncer import TemporalDebouncer
from src.engine.macros import MacroRunner
from src.engine.triggers import TriggerEngine, TriggerEvent
from src.models.baseline import HeuristicFaceClassifier, HeuristicHandClassifier
from src.models.custom_gestures import user_hand_artifact_path
from src.models.inference import StreamPredictor, load_face_predictor, load_hand_predictor
from src.perception.tracker import FramePerception
from src.profile import Profile
from src.utils import load_config, resolve_path


@dataclass
class FrameState:
    hand_label: str = "neutral"
    hand_confidence: float = 0.0
    handedness: str = "any"
    stable_hand: str | None = None
    face_label: str = "neutral"
    face_confidence: float = 0.0
    face_calibrated: bool = True
    hold_progress: float = 0.0
    triggered_events: list[TriggerEvent] | None = None


class AssistantCore:
    """Coordinates hand/face classification, debouncing, triggers, and macro execution."""

    def __init__(
        self,
        profile: Profile,
        on_log: Callable[[str], None] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        self.profile = profile
        self.on_log = on_log
        self.runner = MacroRunner(
            dry_run=profile.settings.dry_run,
            on_log=on_log,
            on_quit=on_quit,
        )
        self._hand_heuristic = HeuristicHandClassifier()
        self._hand_clf: StreamPredictor | None = None
        self._face_clf: StreamPredictor | None = None
        self._debouncer: TemporalDebouncer | None = None
        self._triggers: TriggerEngine | None = None
        self._face_window: deque[str] = deque(maxlen=5)
        self._face_calibrated = True
        self.reload_profile(profile, reload_models=True)

    def _load_predictors(self) -> None:
        try:
            cfg = load_config()
        except Exception:
            cfg = {}
        hand_classes = list(cfg.get("hand_classes") or ["open_palm", "fist", "peace", "thumbs_up", "pinch", "neutral"])
        face_classes = list(cfg.get("face_classes") or ["neutral", "eyebrow_raise", "left_wink", "right_wink", "mouth_open"])

        s = self.profile.settings
        user_hand = user_hand_artifact_path()

        hand_choice = getattr(s, "hand_model", None) or (
            "heuristic" if s.prefer_hand_baseline else "auto"
        )
        if hand_choice == "auto":
            hand_choice = "custom" if user_hand.exists() else "mlp"

        self._hand_clf = self._load_stream_choice(
            stream="hand",
            choice=hand_choice,
            classes=hand_classes,
            user_artifact=user_hand,
            fallback_path=resolve_path((cfg.get("paths") or {}).get("hand_model", "models/trained/hand_best.joblib")),
        )

        face_choice = getattr(s, "face_model", None) or (
            "heuristic" if s.prefer_face_baseline else "rf"
        )
        self._face_clf = self._load_stream_choice(
            stream="face",
            choice=face_choice,
            classes=face_classes,
            user_artifact=None,
            fallback_path=resolve_path((cfg.get("paths") or {}).get("face_model", "models/trained/face_best.joblib")),
        )
        self._face_calibrated = self._face_clf.model_type != "baseline"
        self._face_window.clear()

    def _load_stream_choice(
        self,
        stream: str,
        choice: str,
        classes: list[str],
        user_artifact: Path | None,
        fallback_path: Path,
    ) -> StreamPredictor:
        loader = load_hand_predictor if stream == "hand" else load_face_predictor
        if choice == "heuristic":
            return loader(None, use_baseline=True, classes=classes)

        candidate: Path | None = None
        if choice == "custom" and user_artifact is not None:
            candidate = user_artifact
        elif choice in ("rf", "svm", "mlp"):
            candidate = resolve_path(f"models/trained/{stream}_{choice}.joblib")
            if not candidate.exists():
                candidate = fallback_path

        if candidate is not None and candidate.exists():
            return loader(candidate, use_baseline=False, classes=classes)

        if self.on_log is not None:
            self.on_log(f"[{stream}] Model '{choice}' not found; falling back to heuristic.")
        return loader(None, use_baseline=True, classes=classes)

    def reload_profile(self, profile: Profile, reload_models: bool = False) -> None:
        self.profile = profile
        s = profile.settings
        self.runner.dry_run = s.dry_run
        self._debouncer = TemporalDebouncer(
            window_size=s.window_size,
            consistency_threshold=s.consistency_threshold,
            cooldown_seconds=s.cooldown_seconds,
            repeat_labels=["open_palm", "fist"],
        )
        if self._triggers is None:
            self._triggers = TriggerEngine(profile.bindings, fusion_mode=s.fusion_mode)
        else:
            self._triggers.set_bindings(profile.bindings, fusion_mode=s.fusion_mode)
        if reload_models or self._hand_clf is None or self._face_clf is None:
            self._load_predictors()

    def reset_face_calibration(self) -> None:
        if self._face_clf is not None and isinstance(self._face_clf.model, HeuristicFaceClassifier):
            self._face_clf.model.reset_calibration()
            self._face_calibrated = False
            self._face_window.clear()

    def process_perception(self, perc: FramePerception, timestamp: float) -> FrameState:
        s = self.profile.settings
        hand_label, hand_conf = "neutral", 0.0
        face_label, face_conf = "neutral", 0.0

        if perc.hand_landmarks is not None and self._hand_clf is not None:
            if self._hand_clf.model_type == "baseline":
                hand_label = self._hand_heuristic.predict_one_landmarks(perc.hand_landmarks)
                hand_conf = 1.0
            elif perc.hand_features is not None:
                hand_label, hand_conf, _ = self._hand_clf.predict(perc.hand_features)

        if perc.face_features is not None and self._face_clf is not None:
            if (
                not self._face_calibrated
                and isinstance(self._face_clf.model, HeuristicFaceClassifier)
            ):
                self._face_calibrated = self._face_clf.model.update_calibration(perc.face_features)
            raw_face, face_conf, _ = self._face_clf.predict(perc.face_features)
            self._face_window.append(raw_face)
            face_label = Counter(self._face_window).most_common(1)[0][0]

        gated_hand = hand_label if (hand_conf >= s.hand_min_confidence and hand_label != "neutral") else None
        gated_face = face_label if face_conf >= s.face_min_confidence else "neutral"

        assert self._debouncer is not None and self._triggers is not None
        self._debouncer.update(gated_hand, now=timestamp)
        stable_hand = self._debouncer.stable_label

        events = self._triggers.update(
            gesture=stable_hand,
            hand=perc.handedness,
            face=gated_face,
            now=timestamp,
        )
        for ev in events:
            macro = self.profile.macros.get(ev.macro)
            if macro is not None:
                self.runner.run_async(macro)

        return FrameState(
            hand_label=hand_label if gated_hand else "neutral",
            hand_confidence=hand_conf,
            handedness=perc.handedness,
            stable_hand=stable_hand,
            face_label=gated_face,
            face_confidence=face_conf,
            face_calibrated=self._face_calibrated,
            hold_progress=self._triggers.hold_progress(timestamp),
            triggered_events=events,
        )

    def shutdown(self) -> None:
        self.runner.shutdown()
