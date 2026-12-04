"""Hand-trigger fusion with Gesture Assistant temporal debounce (re-arm + cooldown)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.engine.debouncer import TemporalDebouncer


@dataclass
class FusionDecision:
    hand_label: str = "neutral"
    face_label: str = "neutral"
    hand_confidence: float = 0.0
    face_confidence: float = 0.0
    triggered: bool = False
    action: str | None = None
    mode: str = "hand"
    reason: str = ""
    stable_hand: str | None = None


@dataclass
class FusionEngine:
    """
    Modes:
      - hand: hand poses alone map to macros (default; no face unlock)
      - compound: specific (hand, face) pairs map to actions
    """

    config: dict[str, Any]
    _debouncer: TemporalDebouncer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        fusion = self.config.get("fusion", {})
        self.mode = str(fusion.get("mode", "hand"))
        self.hand_min = float(self.config.get("confidence", {}).get("hand_min", 0.6))
        self.face_min = float(self.config.get("confidence", {}).get("face_min", 0.55))
        self.hand_macros = dict(
            self.config.get("hand_macros") or self.config.get("gated_macros") or {}
        )
        self.compound_macros = list(self.config.get("compound_macros", []))
        repeat = list(fusion.get("repeat_labels", ["open_palm", "fist"]))
        self._debouncer = TemporalDebouncer(
            window_size=int(fusion.get("window_size", 7)),
            consistency_threshold=int(fusion.get("consistency_threshold", 5)),
            cooldown_seconds=float(fusion.get("cooldown_seconds", 1.0)),
            repeat_labels=repeat,
        )

    def reset(self) -> None:
        self._debouncer.reset()

    def _action_for(self, hand: str, face: str) -> tuple[str | None, str]:
        if self.mode == "compound":
            for rule in self.compound_macros:
                if rule.get("hand") == hand and rule.get("face") == face:
                    return rule.get("action"), "compound_match"
            return None, "no_compound_match"

        if hand in (None, "neutral"):
            return None, "neutral_hand"
        action = self.hand_macros.get(hand)
        if action is None:
            return None, "no_hand_macro"
        return action, "hand_trigger"

    def update(
        self,
        hand_label: str,
        hand_confidence: float,
        face_label: str,
        face_confidence: float,
        timestamp: float,
    ) -> FusionDecision:
        # Confidence gate → treat as no-gesture for debounce buffer
        gated_hand = hand_label if hand_confidence >= self.hand_min else None
        if hand_label == "neutral":
            gated_hand = None

        face = face_label if face_confidence >= self.face_min else "neutral"

        decision = FusionDecision(
            hand_label=hand_label if gated_hand else "neutral",
            face_label=face,
            hand_confidence=hand_confidence,
            face_confidence=face_confidence,
            mode=self.mode,
        )

        if self.mode == "compound":
            # Debounce on compound key string
            key = f"{gated_hand}|{face}" if gated_hand else None
            fired = self._debouncer.update(key, now=timestamp)
            decision.stable_hand = self._debouncer.stable_label
            if fired is None:
                decision.reason = "waiting" if gated_hand else "no_hand"
                return decision
            hand_f, face_f = fired.split("|", 1)
            action, reason = self._action_for(hand_f, face_f)
        else:
            fired = self._debouncer.update(gated_hand, now=timestamp)
            decision.stable_hand = self._debouncer.stable_label
            if fired is None:
                if gated_hand and self._debouncer.last_fired == gated_hand:
                    decision.reason = "hold_disarmed"
                elif gated_hand and self._debouncer.cooldown_remaining(timestamp) > 0:
                    decision.reason = "cooldown"
                else:
                    decision.reason = "waiting" if gated_hand else "no_hand"
                return decision
            action, reason = self._action_for(fired, face)

        decision.reason = reason
        if action is None:
            return decision
        decision.triggered = True
        decision.action = action
        return decision
