"""Temporal filtering / debouncing ported from Jarvis gesture_assistant."""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Iterable, Optional


class TemporalDebouncer:
    """Sliding-window majority filter with cooldown and re-arm logic."""

    def __init__(
        self,
        window_size: int = 7,
        consistency_threshold: int = 5,
        cooldown_seconds: float = 1.0,
        repeat_labels: Optional[Iterable[str]] = None,
    ):
        if not 1 <= consistency_threshold <= window_size:
            raise ValueError("Need 1 <= consistency_threshold <= window_size")
        self.window_size = window_size
        self.consistency_threshold = consistency_threshold
        self.cooldown_seconds = cooldown_seconds
        self.repeat_labels = set(repeat_labels or [])
        self.buffer: deque[Optional[str]] = deque(maxlen=window_size)
        self.last_fired: Optional[str] = None
        self.last_fire_time: float = float("-inf")

    def reset(self) -> None:
        self.buffer.clear()
        self.last_fired = None
        self.last_fire_time = float("-inf")

    @property
    def stable_label(self) -> Optional[str]:
        counts = Counter(label for label in self.buffer if label is not None)
        if not counts:
            return None
        label, count = counts.most_common(1)[0]
        return label if count >= self.consistency_threshold else None

    def cooldown_remaining(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        return max(0.0, self.cooldown_seconds - (now - self.last_fire_time))

    def update(self, label: Optional[str], now: Optional[float] = None) -> Optional[str]:
        now = time.monotonic() if now is None else now
        self.buffer.append(label)
        stable = self.stable_label

        if stable != self.last_fired:
            self.last_fired = None  # re-arm once the fired gesture is released
        if stable is None:
            return None
        if self.cooldown_remaining(now) > 0:
            return None
        if self.last_fired == stable and stable not in self.repeat_labels:
            return None

        self.last_fired = stable
        self.last_fire_time = now
        return stable
