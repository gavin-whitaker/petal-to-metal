"""Cross-platform macro step execution (macOS + Windows) on a background thread pool."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from src.profile import Macro

logger = logging.getLogger(__name__)

STEP_TYPES = (
    "hotkey",
    "press_key",
    "type_text",
    "media_key",
    "open_app",
    "open_url",
    "delay_ms",
    "window",
    "applescript",
    "shell",
    "notification",
    "quit_assistant",
)

WINDOW_POSITIONS = (
    "left_half",
    "right_half",
    "top_half",
    "bottom_half",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "maximize",
    "center",
)

MEDIA_KEYS = (
    "play_pause",
    "next",
    "previous",
    "volume_up",
    "volume_down",
    "mute",
)


def window_bounds_for(
    position: str,
    screen_x: int,
    screen_y: int,
    screen_w: int,
    screen_h: int,
) -> tuple[int, int, int, int]:
    """Compute (x, y, width, height) within a screen's work area."""
    hw = screen_w // 2
    hh = screen_h // 2
    mapping = {
        "left_half": (screen_x, screen_y, hw, screen_h),
        "right_half": (screen_x + hw, screen_y, screen_w - hw, screen_h),
        "top_half": (screen_x, screen_y, screen_w, hh),
        "bottom_half": (screen_x, screen_y + hh, screen_w, screen_h - hh),
        "top_left": (screen_x, screen_y, hw, hh),
        "top_right": (screen_x + hw, screen_y, screen_w - hw, hh),
        "bottom_left": (screen_x, screen_y + hh, hw, screen_h - hh),
        "bottom_right": (screen_x + hw, screen_y + hh, screen_w - hw, screen_h - hh),
        "maximize": (screen_x, screen_y, screen_w, screen_h),
        "center": (
            screen_x + screen_w // 6,
            screen_y + screen_h // 6,
            (screen_w * 2) // 3,
            (screen_h * 2) // 3,
        ),
    }
    if position not in mapping:
        raise ValueError(f"Unknown window position: {position}")
    return mapping[position]


def validate_step(step: dict[str, Any]) -> str | None:
    """Return an error string if invalid, else None."""
    stype = step.get("type")
    if stype not in STEP_TYPES:
        return f"Unknown step type: {stype!r}"
    if stype == "hotkey" and not step.get("keys"):
        return "hotkey step requires 'keys'"
    if stype == "press_key" and not step.get("key"):
        return "press_key step requires 'key'"
    if stype == "media_key" and step.get("key") not in MEDIA_KEYS:
        return f"media_key must be one of {MEDIA_KEYS}"
    if stype == "window" and step.get("position") not in WINDOW_POSITIONS:
        return f"window position must be one of {WINDOW_POSITIONS}"
    return None


def _resolve_pynput_key(name: str):
    from pynput.keyboard import Key

    low = name.lower().strip()
    mapping = {
        "cmd": Key.cmd,
        "command": Key.cmd,
        "win": Key.cmd,
        "super": Key.cmd,
        "ctrl": Key.ctrl,
        "control": Key.ctrl,
        "alt": Key.alt,
        "option": Key.alt,
        "shift": Key.shift,
        "space": Key.space,
        "enter": Key.enter,
        "return": Key.enter,
        "tab": Key.tab,
        "esc": Key.esc,
        "escape": Key.esc,
        "backspace": Key.backspace,
        "delete": Key.delete,
        "up": Key.up,
        "down": Key.down,
        "left": Key.left,
        "right": Key.right,
        "play_pause": Key.media_play_pause,
        "media_play_pause": Key.media_play_pause,
        "volume_up": Key.media_volume_up,
        "media_volume_up": Key.media_volume_up,
        "volume_down": Key.media_volume_down,
        "media_volume_down": Key.media_volume_down,
        "next": Key.media_next,
        "media_next": Key.media_next,
        "previous": Key.media_previous,
        "media_previous": Key.media_previous,
        "mute": getattr(Key, "media_volume_mute", Key.media_volume_down),
    }
    if low in mapping:
        return mapping[low]
    if len(low) == 1:
        return low
    return getattr(Key, low, low)


def _tile_window_macos(position: str) -> None:
    from AppKit import NSScreen

    main = NSScreen.mainScreen()
    frame = main.visibleFrame()
    full = main.frame()
    # AppKit origin is bottom-left; AppleScript uses top-left
    sx = int(frame.origin.x)
    sy = int(full.size.height - (frame.origin.y + frame.size.height))
    sw = int(frame.size.width)
    sh = int(frame.size.height)
    x, y, w, h = window_bounds_for(position, sx, sy, sw, sh)
    script = (
        'tell application "System Events" to tell (first process whose frontmost is true)\n'
        f"  set position of front window to {{{x}, {y}}}\n"
        f"  set size of front window to {{{w}, {h}}}\n"
        "end tell"
    )
    subprocess.run(["osascript", "-e", script], check=False)


def _tile_window_windows(position: str) -> None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", RECT), ("rcWork", RECT), ("dwFlags", wintypes.DWORD)]

    monitor = user32.MonitorFromWindow(hwnd, 2)
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return
    work = info.rcWork
    x, y, w, h = window_bounds_for(
        position,
        work.left,
        work.top,
        work.right - work.left,
        work.bottom - work.top,
    )
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.MoveWindow(hwnd, x, y, w, h, True)


class MacroRunner:
    """Executes Macro step sequences asynchronously without blocking the camera loop."""

    def __init__(
        self,
        dry_run: bool = True,
        on_log: Callable[[str], None] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        self.dry_run = dry_run
        self.on_log = on_log
        self.on_quit = on_quit
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="macro")
        self._keyboard = None

    def _log(self, msg: str) -> None:
        logger.info(msg)
        if self.on_log is not None:
            self.on_log(msg)

    def _kb(self):
        if self._keyboard is None:
            from pynput.keyboard import Controller

            self._keyboard = Controller()
        return self._keyboard

    def run_async(self, macro: Macro) -> None:
        self._pool.submit(self.run_sync, macro)

    def run_sync(self, macro: Macro) -> str:
        if self.dry_run:
            summary = f"DRY_RUN:{macro.name} ({len(macro.steps)} steps)"
            self._log(summary)
            return summary

        for step in macro.steps:
            err = validate_step(step)
            if err:
                self._log(f"SKIP_INVALID_STEP:{macro.name}: {err}")
                continue
            self._exec_step(step)
        summary = f"EXECUTED:{macro.name}"
        self._log(summary)
        return summary

    def _exec_step(self, step: dict[str, Any]) -> None:
        stype = step["type"]
        if stype == "delay_ms":
            time.sleep(max(0.0, float(step.get("ms", 100)) / 1000.0))
        elif stype == "hotkey":
            keys = [_resolve_pynput_key(k) for k in step["keys"]]
            kb = self._kb()
            for k in keys[:-1]:
                kb.press(k)
            try:
                kb.tap(keys[-1])
            finally:
                for k in reversed(keys[:-1]):
                    kb.release(k)
        elif stype == "press_key":
            self._kb().tap(_resolve_pynput_key(step["key"]))
        elif stype == "type_text":
            self._kb().type(str(step.get("text", "")))
        elif stype == "media_key":
            self._kb().tap(_resolve_pynput_key(step["key"]))
        elif stype == "open_app":
            app = str(step.get("app", ""))
            if sys.platform == "darwin":
                subprocess.Popen(["open", "-a", app])
            elif sys.platform == "win32":
                os.startfile(app)  # type: ignore[attr-defined]
            else:
                subprocess.Popen([app])
        elif stype == "open_url":
            webbrowser.open(str(step.get("url", "")))
        elif stype == "window":
            pos = str(step["position"])
            if sys.platform == "darwin":
                _tile_window_macos(pos)
            elif sys.platform == "win32":
                _tile_window_windows(pos)
        elif stype == "applescript":
            if sys.platform == "darwin":
                subprocess.run(["osascript", "-e", str(step.get("script", ""))], check=False)
        elif stype == "shell":
            subprocess.Popen(str(step.get("command", "")), shell=True)
        elif stype == "notification":
            title = str(step.get("title", "Multimodal Assistant"))
            body = str(step.get("body", ""))
            if sys.platform == "darwin":
                esc = body.replace('"', '\\"')
                subprocess.run(
                    ["osascript", "-e", f'display notification "{esc}" with title "{title}"'],
                    check=False,
                )
            else:
                self._log(f"[notify] {title}: {body}")
        elif stype == "quit_assistant":
            if self.on_quit is not None:
                self.on_quit()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
