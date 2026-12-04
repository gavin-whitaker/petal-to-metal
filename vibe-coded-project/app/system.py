"""Cross-platform OS integration: permissions, launch-at-login, and installed app discovery."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

APP_NAME = "Multimodal Assistant"
BUNDLE_ID = "com.gavinwhitaker.multimodalassistant"


def _launch_agent_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{BUNDLE_ID}.plist"


def is_launch_at_login_enabled() -> bool:
    if sys.platform == "darwin":
        return _launch_agent_path().exists()
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Run",
                0,
                winreg.KEY_READ,
            ) as key:
                winreg.QueryValueEx(key, APP_NAME)
                return True
        except OSError:
            return False
    return False


def set_launch_at_login(enabled: bool) -> None:
    if sys.platform == "darwin":
        plist_path = _launch_agent_path()
        if not enabled:
            if plist_path.exists():
                plist_path.unlink()
            return
        plist_path.parent.mkdir(parents=True, exist_ok=True)
        if getattr(sys, "frozen", False):
            args = ["open", "-a", APP_NAME, "--args", "--background"]
        else:
            args = [sys.executable, "-m", "app", "--background"]
        data = {
            "Label": BUNDLE_ID,
            "ProgramArguments": args,
            "RunAtLoad": True,
            "KeepAlive": False,
        }
        with open(plist_path, "wb") as f:
            plistlib.dump(data, f)
        return

    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            if not enabled:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                except FileNotFoundError:
                    pass
                return
            if getattr(sys, "frozen", False):
                cmd = f'"{sys.executable}" --background'
            else:
                cmd = f'"{sys.executable}" -m app --background'
            winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, cmd)


def accessibility_granted() -> bool | None:
    """Return True/False on macOS, or None where not required (Windows/Linux)."""
    if sys.platform != "darwin":
        return None
    try:
        import ctypes

        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return None


def prompt_accessibility() -> None:
    if sys.platform == "darwin":
        subprocess.run(
            ["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"],
            check=False,
        )


def open_camera_privacy_settings() -> None:
    if sys.platform == "darwin":
        subprocess.run(
            ["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"],
            check=False,
        )
    elif sys.platform == "win32":
        os.startfile("ms-settings:privacy-webcam")  # type: ignore[attr-defined]


def list_installed_apps() -> list[str]:
    """Return user-friendly app names or executables on macOS and Windows."""
    apps: list[str] = []
    if sys.platform == "darwin":
        for folder in (Path("/Applications"), Path.home() / "Applications"):
            if folder.exists():
                for item in sorted(folder.glob("*.app")):
                    apps.append(item.stem)
    elif sys.platform == "win32":
        start_dirs = [
            Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs",
            Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for sdir in start_dirs:
            if sdir.exists():
                for lnk in sorted(sdir.rglob("*.lnk")):
                    apps.append(str(lnk))
    return sorted(set(apps))
