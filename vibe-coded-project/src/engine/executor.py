"""Safe OS action dispatcher with dry-run mode."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class ActionExecutor:
    """Dispatch named macros via pynput. Respects config dry_run toggle."""

    MEDIA_KEYS = {
        "media_play_pause",
        "media_volume_up",
        "media_volume_down",
        "media_next",
        "media_previous",
    }

    def __init__(self, config: dict[str, Any]) -> None:
        exec_cfg = config.get("executor", {})
        self.dry_run = bool(exec_cfg.get("dry_run", True))
        self.action_map: dict[str, list[str]] = {
            name: list(spec.get("keys", []))
            for name, spec in exec_cfg.get("actions", {}).items()
        }
        self._controller = None
        self._key_module = None
        if not self.dry_run:
            self._init_pynput()

    def _init_pynput(self) -> None:
        from pynput.keyboard import Controller, Key

        self._controller = Controller()
        self._key_module = Key

    def set_dry_run(self, enabled: bool) -> None:
        self.dry_run = enabled
        if not enabled and self._controller is None:
            self._init_pynput()

    def _resolve_key(self, name: str):
        Key = self._key_module
        mapping = {
            "cmd": Key.cmd,
            "command": Key.cmd,
            "ctrl": Key.ctrl,
            "control": Key.ctrl,
            "alt": Key.alt,
            "shift": Key.shift,
            "space": Key.space,
            "enter": Key.enter,
            "tab": Key.tab,
            "esc": Key.esc,
            "media_play_pause": Key.media_play_pause,
            "media_volume_up": Key.media_volume_up,
            "media_volume_down": Key.media_volume_down,
            "media_next": Key.media_next,
            "media_previous": Key.media_previous,
        }
        if name in mapping:
            return mapping[name]
        if len(name) == 1:
            return name
        # fallback attribute lookup
        return getattr(Key, name, name)

    def execute(self, action: str | None) -> str:
        if not action:
            return "noop"
        keys = self.action_map.get(action)
        if keys is None:
            msg = f"unknown_action:{action}"
            logger.warning(msg)
            return msg

        if self.dry_run:
            msg = f"DRY_RUN:{action} keys={keys}"
            print(msg)
            return msg

        assert self._controller is not None and self._key_module is not None
        resolved = [self._resolve_key(k) for k in keys]
        # Press modifiers then tap final key, or tap single media key
        if len(resolved) == 1:
            self._controller.tap(resolved[0])
        else:
            # hold all but last, tap last
            for k in resolved[:-1]:
                self._controller.press(k)
            try:
                self._controller.tap(resolved[-1])
            finally:
                for k in reversed(resolved[:-1]):
                    self._controller.release(k)
        msg = f"EXECUTED:{action}"
        print(msg)
        return msg
