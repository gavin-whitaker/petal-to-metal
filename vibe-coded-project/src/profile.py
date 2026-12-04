"""User profile schema, persistence, and defaults for the Multimodal Assistant."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.utils import app_support_dir, load_config

PROFILE_VERSION = 1


def default_profile_path() -> Path:
    return app_support_dir() / "profile.json"


def user_models_dir() -> Path:
    return app_support_dir() / "models"


def user_samples_dir() -> Path:
    return app_support_dir() / "samples"


def log_file_path() -> Path:
    return app_support_dir() / "logs" / "assistant.log"


@dataclass
class Settings:
    camera: int = 1
    target_fps: int = 30
    fusion_mode: str = "hand"  # "hand" | "compound"
    hand_model: str = "heuristic"  # "auto" | "custom" | "mlp" | "svm" | "rf" | "heuristic"
    face_model: str = "heuristic"  # "heuristic" | "mlp" | "svm" | "rf"
    prefer_hand_baseline: bool = True
    prefer_face_baseline: bool = True
    detect_max_dim: int = 640
    hand_min_confidence: float = 0.6
    face_min_confidence: float = 0.55
    window_size: int = 7
    consistency_threshold: int = 5
    cooldown_seconds: float = 1.0
    dry_run: bool = True
    start_on_launch: bool = False
    launch_at_login: bool = False


@dataclass
class Macro:
    id: str
    name: str
    steps: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Binding:
    id: str
    gesture: str
    hand: str = "any"       # "any" | "left" | "right"
    face: str = "any"       # "any" | "neutral" | "eyebrow_raise" | "left_wink" | "right_wink" | "mouth_open"
    trigger: str = "tap"    # "tap" | "hold" | "combo"
    seconds: float = 1.0    # hold duration
    then: str = ""          # second gesture for combo
    within: float = 1.5     # combo window in seconds
    macro: str = ""
    enabled: bool = True


@dataclass
class CustomGesture:
    name: str
    sample_count: int = 0


@dataclass
class Profile:
    version: int = PROFILE_VERSION
    settings: Settings = field(default_factory=Settings)
    macros: dict[str, Macro] = field(default_factory=dict)
    bindings: list[Binding] = field(default_factory=list)
    custom_gestures: list[CustomGesture] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "settings": asdict(self.settings),
            "macros": {
                mid: {"name": m.name, "steps": list(m.steps)}
                for mid, m in self.macros.items()
            },
            "bindings": [asdict(b) for b in self.bindings],
            "custom_gestures": [asdict(g) for g in self.custom_gestures],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Profile":
        raw_settings = dict(data.get("settings") or {})
        valid_fields = set(Settings.__dataclass_fields__)
        filtered_settings = {k: v for k, v in raw_settings.items() if k in valid_fields}
        settings = Settings(**filtered_settings)

        macros: dict[str, Macro] = {}
        for mid, mdata in (data.get("macros") or {}).items():
            macros[str(mid)] = Macro(
                id=str(mid),
                name=str(mdata.get("name", mid)),
                steps=[dict(s) for s in (mdata.get("steps") or [])],
            )

        bindings: list[Binding] = []
        b_fields = set(Binding.__dataclass_fields__)
        for idx, bdata in enumerate(data.get("bindings") or []):
            clean = {k: v for k, v in bdata.items() if k in b_fields}
            clean.setdefault("id", f"b_{idx + 1}")
            bindings.append(Binding(**clean))

        gestures: list[CustomGesture] = []
        for gdata in data.get("custom_gestures") or []:
            if isinstance(gdata, dict) and gdata.get("name"):
                gestures.append(
                    CustomGesture(
                        name=str(gdata["name"]),
                        sample_count=int(gdata.get("sample_count", 0)),
                    )
                )

        return cls(
            version=int(data.get("version", PROFILE_VERSION)),
            settings=settings,
            macros=macros,
            bindings=bindings,
            custom_gestures=gestures,
        )


def _screenshot_step() -> dict[str, Any]:
    if sys.platform == "darwin":
        return {"type": "hotkey", "keys": ["cmd", "shift", "4"]}
    return {"type": "hotkey", "keys": ["win", "shift", "s"]}


def default_profile() -> Profile:
    """Build a default profile reproducing config/config.yaml + cross-platform extras."""
    try:
        cfg = load_config()
    except Exception:
        cfg = {}

    conf = cfg.get("confidence", {})
    fusion = cfg.get("fusion", {})
    live = cfg.get("live", {})
    exec_cfg = cfg.get("executor", {})

    settings = Settings(
        camera=int(cfg.get("camera_index", 1)),
        target_fps=int(cfg.get("target_fps", 30)),
        fusion_mode=str(fusion.get("mode", "hand")),
        prefer_hand_baseline=bool(live.get("prefer_hand_baseline", True)),
        prefer_face_baseline=bool(live.get("prefer_face_baseline", True)),
        detect_max_dim=int(live.get("detect_max_dim") or 640),
        hand_min_confidence=float(conf.get("hand_min", 0.6)),
        face_min_confidence=float(conf.get("face_min", 0.55)),
        window_size=int(fusion.get("window_size", 7)),
        consistency_threshold=int(fusion.get("consistency_threshold", 5)),
        cooldown_seconds=float(fusion.get("cooldown_seconds", 1.0)),
        dry_run=bool(exec_cfg.get("dry_run", True)),
    )

    macros = {
        "volume_up": Macro(
            id="volume_up",
            name="Volume Up",
            steps=[{"type": "media_key", "key": "volume_up"}],
        ),
        "volume_down": Macro(
            id="volume_down",
            name="Volume Down",
            steps=[{"type": "media_key", "key": "volume_down"}],
        ),
        "play_pause": Macro(
            id="play_pause",
            name="Play / Pause",
            steps=[{"type": "media_key", "key": "play_pause"}],
        ),
        "next_track": Macro(
            id="next_track",
            name="Next Track",
            steps=[{"type": "media_key", "key": "next"}],
        ),
        "screenshot": Macro(
            id="screenshot",
            name="Screenshot",
            steps=[_screenshot_step()],
        ),
        "tile_left": Macro(
            id="tile_left",
            name="Tile Window Left",
            steps=[{"type": "window", "position": "left_half"}],
        ),
        "tile_right": Macro(
            id="tile_right",
            name="Tile Window Right",
            steps=[{"type": "window", "position": "right_half"}],
        ),
    }

    bindings = [
        Binding(id="b_open_palm", gesture="open_palm", hand="any", face="any", trigger="tap", macro="volume_up"),
        Binding(id="b_fist", gesture="fist", hand="any", face="any", trigger="tap", macro="volume_down"),
        Binding(id="b_peace", gesture="peace", hand="any", face="any", trigger="tap", macro="play_pause"),
        Binding(id="b_thumbs_up", gesture="thumbs_up", hand="any", face="any", trigger="tap", macro="next_track"),
        Binding(id="b_pinch", gesture="pinch", hand="any", face="any", trigger="tap", macro="screenshot"),
        Binding(
            id="b_tile_left_hold",
            gesture="peace",
            hand="left",
            face="any",
            trigger="hold",
            seconds=1.2,
            macro="tile_left",
            enabled=False,
        ),
        Binding(
            id="b_eyebrow_screenshot",
            gesture="pinch",
            hand="any",
            face="eyebrow_raise",
            trigger="tap",
            macro="screenshot",
            enabled=False,
        ),
    ]

    return Profile(
        version=PROFILE_VERSION,
        settings=settings,
        macros=macros,
        bindings=bindings,
        custom_gestures=[],
    )


def validate_profile(profile: Profile) -> list[str]:
    """Return human-readable warnings for conflicting or broken bindings."""
    warnings: list[str] = []
    seen_exact: dict[tuple[str, str, str, str, str], str] = {}
    for b in profile.bindings:
        if not b.enabled:
            continue
        if b.macro not in profile.macros:
            warnings.append(f"Binding '{b.id}' references missing macro '{b.macro}'.")
        key = (b.gesture, b.hand, b.face, b.trigger, b.then if b.trigger == "combo" else "")
        if key in seen_exact:
            warnings.append(
                f"Duplicate binding: '{b.gesture}' ({b.hand}, face={b.face}, {b.trigger}) "
                f"conflicts with '{seen_exact[key]}'."
            )
        else:
            seen_exact[key] = b.id
    return warnings


def load_profile(path: Path | None = None) -> Profile:
    p = path or default_profile_path()
    if not p.exists():
        prof = default_profile()
        save_profile(prof, p)
        return prof
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return Profile.from_dict(data)
    except Exception:
        prof = default_profile()
        save_profile(prof, p)
        return prof


def save_profile(profile: Profile, path: Path | None = None) -> Path:
    p = path or default_profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(profile.to_dict(), f, indent=2)
    return p
