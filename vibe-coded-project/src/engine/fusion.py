"""Multimodal fusion, temporal smoothing, and safety gating."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FusionDecision:
    hand_label: str = "neutral"
    face_label: str = "neutral"
    hand_confidence: float = 0.0
    face_confidence: float = 0.0
    triggered: bool = False
    action: str | None = None
    mode: str = "gated"
    reason: str = ""


@dataclass
class FusionEngine:
    """
    Combine hand + face predictions with sliding-window smoothing and cooldown.

    Modes:
      - gated: face unlock expression enables hand macros; neutral face suppresses.
      - compound: specific (hand, face) pairs map to actions.
    """

    config: dict[str, Any]
    _hand_hist: deque = field(init=False, repr=False)
    _face_hist: deque = field(init=False, repr=False)
    _ema_hand: dict[str, float] = field(default_factory=dict, repr=False)
    _ema_face: dict[str, float] = field(default_factory=dict, repr=False)
    _last_trigger_ts: float = field(default=-1e9, repr=False)

    def __post_init__(self) -> None:
        fusion = self.config.get("fusion", {})
        self.window_size = int(fusion.get("window_size", 5))
        self.smoothing = str(fusion.get("smoothing", "majority"))
        self.ema_alpha = float(fusion.get("ema_alpha", 0.4))
        self.cooldown = float(fusion.get("cooldown_seconds", 1.5))
        self.mode = str(fusion.get("mode", "gated"))
        self.unlock_face = str(fusion.get("unlock_face", "eyebrow_raise"))
        self.hand_min = float(self.config.get("confidence", {}).get("hand_min", 0.55))
        self.face_min = float(self.config.get("confidence", {}).get("face_min", 0.55))
        self.gated_macros = dict(self.config.get("gated_macros", {}))
        self.compound_macros = list(self.config.get("compound_macros", []))
        self._hand_hist = deque(maxlen=self.window_size)
        self._face_hist = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._hand_hist.clear()
        self._face_hist.clear()
        self._ema_hand.clear()
        self._ema_face.clear()
        self._last_trigger_ts = -1e9

    def _smooth(self, history: deque, ema: dict[str, float], label: str, conf: float) -> tuple[str, float]:
        history.append((label, conf))
        if self.smoothing == "ema":
            # decay others slightly, boost current
            for k in list(ema.keys()):
                ema[k] *= 1.0 - self.ema_alpha
            ema[label] = ema.get(label, 0.0) * (1.0 - self.ema_alpha) + self.ema_alpha * conf
            best = max(ema.items(), key=lambda kv: kv[1])
            return best[0], float(best[1])

        # majority vote on labels; confidence = mean conf of winning label
        labels = [h[0] for h in history]
        winner, _count = Counter(labels).most_common(1)[0]
        confs = [c for lab, c in history if lab == winner]
        return winner, float(sum(confs) / max(len(confs), 1))

    def _lookup_action(self, hand: str, face: str) -> tuple[str | None, str]:
        if self.mode == "compound":
            for rule in self.compound_macros:
                if rule.get("hand") == hand and rule.get("face") == face:
                    return rule.get("action"), "compound_match"
            return None, "no_compound_match"

        # gated
        if face != self.unlock_face:
            return None, "face_locked"
        action = self.gated_macros.get(hand)
        if action is None or hand == "neutral":
            return None, "no_gated_macro"
        return action, "gated_unlock"

    def update(
        self,
        hand_label: str,
        hand_confidence: float,
        face_label: str,
        face_confidence: float,
        timestamp: float,
    ) -> FusionDecision:
        # Apply confidence floors before smoothing
        if hand_confidence < self.hand_min:
            hand_label = "neutral"
        if face_confidence < self.face_min:
            face_label = "neutral"

        smooth_hand, hand_c = self._smooth(
            self._hand_hist, self._ema_hand, hand_label, hand_confidence
        )
        smooth_face, face_c = self._smooth(
            self._face_hist, self._ema_face, face_label, face_confidence
        )

        decision = FusionDecision(
            hand_label=smooth_hand,
            face_label=smooth_face,
            hand_confidence=hand_c,
            face_confidence=face_c,
            mode=self.mode,
        )

        if timestamp - self._last_trigger_ts < self.cooldown:
            decision.reason = "cooldown"
            return decision

        action, reason = self._lookup_action(smooth_hand, smooth_face)
        decision.reason = reason
        if action is None:
            return decision

        decision.triggered = True
        decision.action = action
        self._last_trigger_ts = timestamp
        return decision
