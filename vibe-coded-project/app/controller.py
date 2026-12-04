"""Qt controller wrapping Profile persistence and SampleStore."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from src.models.custom_gestures import SampleStore
from src.profile import Profile, load_profile, save_profile


class ProfileController(QObject):
    """Emits `changed(reload_models)` whenever settings, bindings, macros, or gestures change."""

    changed = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.profile: Profile = load_profile()
        self.samples: SampleStore = SampleStore()

    def save(self, reload_models: bool = False) -> None:
        save_profile(self.profile)
        self.changed.emit(reload_models)
