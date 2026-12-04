"""Gesture trigger engine: tap, hold, combo, hand filter, face cue gate, and tap deferral."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.profile import Binding


@dataclass
class TriggerEvent:
    binding_id: str
    macro: str
    gesture: str
    trigger: str
    hand: str
    face: str


class TriggerEngine:
    """Evaluates confirmed hand + face states against configured bindings.

    Conflict rule:
      - If a gesture has only tap bindings for the current (hand, face), tap fires immediately on entry.
      - If it also has a hold binding or starts a combo, the tap is deferred until release and fires
        only if neither the hold nor the combo completed.
    """

    def __init__(self, bindings: Iterable[Binding], fusion_mode: str = "hand") -> None:
        self.bindings = [b for b in bindings if b.enabled]
        self.fusion_mode = fusion_mode
        self._active_gesture: str | None = None
        self._active_hand: str = "any"
        self._active_face: str = "any"
        self._active_since: float = 0.0
        self._hold_fired_ids: set[str] = set()
        self._deferred_tap: Binding | None = None
        self._pending_combo_from: str | None = None
        self._pending_combo_until: float = 0.0
        self._combo_consumed: bool = False

    def set_bindings(self, bindings: Iterable[Binding], fusion_mode: str | None = None) -> None:
        self.bindings = [b for b in bindings if b.enabled]
        if fusion_mode is not None:
            self.fusion_mode = fusion_mode
        self.reset()

    def reset(self) -> None:
        self._active_gesture = None
        self._active_hand = "any"
        self._active_face = "any"
        self._active_since = 0.0
        self._hold_fired_ids.clear()
        self._deferred_tap = None
        self._pending_combo_from = None
        self._pending_combo_until = 0.0
        self._combo_consumed = False

    def _matches_filters(self, b: Binding, hand: str, face: str) -> bool:
        if b.hand != "any" and hand != "any" and b.hand != hand:
            return False
        if b.hand != "any" and hand == "any":
            return False
        if self.fusion_mode == "compound":
            # In compound mode, require explicit face match unless binding specifies face="any"
            if b.face != "any" and b.face != face:
                return False
            if b.face == "any" and face == "neutral":
                return False
        else:
            if b.face != "any" and b.face != face:
                return False
        return True

    def hold_progress(self, now: float) -> float:
        """Return 0..1 progress for the longest/earliest active hold binding."""
        if not self._active_gesture:
            return 0.0
        holds = [
            b
            for b in self.bindings
            if b.trigger == "hold"
            and b.gesture == self._active_gesture
            and b.id not in self._hold_fired_ids
            and self._matches_filters(b, self._active_hand, self._active_face)
        ]
        if not holds:
            return 0.0
        target = min(max(b.seconds, 0.05) for b in holds)
        return min(1.0, max(0.0, (now - self._active_since) / target))

    def update(
        self,
        gesture: str | None,
        hand: str = "any",
        face: str = "neutral",
        now: float = 0.0,
    ) -> list[TriggerEvent]:
        events: list[TriggerEvent] = []
        norm_gesture = None if gesture in (None, "neutral") else gesture

        # Expire stale combo window
        if self._pending_combo_from and now > self._pending_combo_until:
            self._pending_combo_from = None

        # Gesture changed or released
        if norm_gesture != self._active_gesture:
            # Flush deferred tap on release if neither hold nor combo fired
            if (
                self._deferred_tap is not None
                and not self._hold_fired_ids
                and not self._combo_consumed
            ):
                b = self._deferred_tap
                events.append(
                    TriggerEvent(
                        binding_id=b.id,
                        macro=b.macro,
                        gesture=b.gesture,
                        trigger="tap",
                        hand=self._active_hand,
                        face=self._active_face,
                    )
                )

            self._deferred_tap = None
            self._hold_fired_ids.clear()
            self._combo_consumed = False
            self._active_gesture = norm_gesture
            self._active_hand = hand
            self._active_face = face
            self._active_since = now

            if norm_gesture is not None:
                # 1. Check if this completes a pending combo
                if self._pending_combo_from is not None:
                    for b in self.bindings:
                        if (
                            b.trigger == "combo"
                            and b.gesture == self._pending_combo_from
                            and b.then == norm_gesture
                            and self._matches_filters(b, hand, face)
                        ):
                            events.append(
                                TriggerEvent(
                                    binding_id=b.id,
                                    macro=b.macro,
                                    gesture=f"{b.gesture}->{b.then}",
                                    trigger="combo",
                                    hand=hand,
                                    face=face,
                                )
                            )
                            self._combo_consumed = True
                    self._pending_combo_from = None

                # 2. Check if this starts a new combo
                combo_starts = [
                    b
                    for b in self.bindings
                    if b.trigger == "combo"
                    and b.gesture == norm_gesture
                    and self._matches_filters(b, hand, face)
                ]
                if combo_starts:
                    self._pending_combo_from = norm_gesture
                    self._pending_combo_until = now + max(b.within for b in combo_starts)

                # 3. Check tap vs hold/combo deferral
                taps = [
                    b
                    for b in self.bindings
                    if b.trigger == "tap"
                    and b.gesture == norm_gesture
                    and self._matches_filters(b, hand, face)
                ]
                holds = [
                    b
                    for b in self.bindings
                    if b.trigger == "hold"
                    and b.gesture == norm_gesture
                    and self._matches_filters(b, hand, face)
                ]
                if taps and not self._combo_consumed:
                    if holds or combo_starts:
                        self._deferred_tap = taps[0]
                    else:
                        b = taps[0]
                        events.append(
                            TriggerEvent(
                                binding_id=b.id,
                                macro=b.macro,
                                gesture=b.gesture,
                                trigger="tap",
                                hand=hand,
                                face=face,
                            )
                        )
            return events

        # Same gesture held across frames: update face/hand & evaluate hold bindings
        if norm_gesture is not None:
            self._active_hand = hand
            self._active_face = face
            elapsed = now - self._active_since
            for b in self.bindings:
                if (
                    b.trigger == "hold"
                    and b.gesture == norm_gesture
                    and b.id not in self._hold_fired_ids
                    and elapsed >= max(b.seconds, 0.05)
                    and self._matches_filters(b, hand, face)
                ):
                    self._hold_fired_ids.add(b.id)
                    events.append(
                        TriggerEvent(
                            binding_id=b.id,
                            macro=b.macro,
                            gesture=b.gesture,
                            trigger="hold",
                            hand=hand,
                            face=face,
                        )
                    )
        return events
