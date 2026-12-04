"""Settings tab: camera, fusion mode, model options, launch-at-login, and OS permissions."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from app.system import (
    accessibility_granted,
    is_launch_at_login_enabled,
    open_camera_privacy_settings,
    prompt_accessibility,
    set_launch_at_login,
)


class SettingsView(QWidget):
    def __init__(self, controller: ProfileController) -> None:
        super().__init__()
        self.controller = controller
        s = controller.profile.settings

        root = QVBoxLayout(self)

        # Recognition & Fusion settings
        rec_box = QGroupBox("Recognition & Fusion")
        form = QFormLayout(rec_box)

        self.camera_sb = QSpinBox()
        self.camera_sb.setRange(0, 10)
        self.camera_sb.setValue(s.camera)

        self.fusion_cb = QComboBox()
        self.fusion_cb.addItems(["hand", "compound"])
        self.fusion_cb.setCurrentText(s.fusion_mode)

        self.hand_base_cb = QCheckBox("Use Jarvis hand heuristic (recommended out of the box)")
        self.hand_base_cb.setChecked(s.prefer_hand_baseline)

        self.face_base_cb = QCheckBox("Use calibrated face heuristic (recommended out of the box)")
        self.face_base_cb.setChecked(s.prefer_face_baseline)

        self.hand_conf_sb = QDoubleSpinBox()
        self.hand_conf_sb.setRange(0.1, 0.99)
        self.hand_conf_sb.setSingleStep(0.05)
        self.hand_conf_sb.setValue(s.hand_min_confidence)

        self.face_conf_sb = QDoubleSpinBox()
        self.face_conf_sb.setRange(0.1, 0.99)
        self.face_conf_sb.setSingleStep(0.05)
        self.face_conf_sb.setValue(s.face_min_confidence)

        self.window_sb = QSpinBox()
        self.window_sb.setRange(1, 25)
        self.window_sb.setValue(s.window_size)

        self.thresh_sb = QSpinBox()
        self.thresh_sb.setRange(1, 25)
        self.thresh_sb.setValue(s.consistency_threshold)

        self.cooldown_sb = QDoubleSpinBox()
        self.cooldown_sb.setRange(0.0, 10.0)
        self.cooldown_sb.setSingleStep(0.1)
        self.cooldown_sb.setValue(s.cooldown_seconds)

        form.addRow("Camera Index:", self.camera_sb)
        form.addRow("Fusion Mode:", self.fusion_cb)
        form.addRow(self.hand_base_cb)
        form.addRow(self.face_base_cb)
        form.addRow("Min Hand Confidence:", self.hand_conf_sb)
        form.addRow("Min Face Confidence:", self.face_conf_sb)
        form.addRow("Debounce Window:", self.window_sb)
        form.addRow("Consistency Threshold:", self.thresh_sb)
        form.addRow("Cooldown (s):", self.cooldown_sb)
        root.addWidget(rec_box)

        # App & Startup
        app_box = QGroupBox("Startup & Behavior")
        app_layout = QVBoxLayout(app_box)
        self.start_on_launch_cb = QCheckBox("Start assistant automatically on launch")
        self.start_on_launch_cb.setChecked(s.start_on_launch)
        self.launch_login_cb = QCheckBox("Launch at login")
        self.launch_login_cb.setChecked(is_launch_at_login_enabled())
        app_layout.addWidget(self.start_on_launch_cb)
        app_layout.addWidget(self.launch_login_cb)
        root.addWidget(app_box)

        # Permissions
        perm_box = QGroupBox("Permissions")
        perm_layout = QVBoxLayout(perm_box)
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Camera access is required to read webcam frames."))
        cam_btn = QPushButton("Open Camera Privacy Settings")
        cam_btn.clicked.connect(open_camera_privacy_settings)
        cam_row.addWidget(cam_btn)
        perm_layout.addLayout(cam_row)

        if sys.platform == "darwin":
            ax_row = QHBoxLayout()
            granted = accessibility_granted()
            self.ax_lbl = QLabel(
                f"Accessibility (macOS keystrokes/window tiling): {'Granted' if granted else 'Not granted'}"
            )
            ax_btn = QPushButton("Open Accessibility Settings")
            ax_btn.clicked.connect(prompt_accessibility)
            ax_row.addWidget(self.ax_lbl)
            ax_row.addWidget(ax_btn)
            perm_layout.addLayout(ax_row)
        else:
            perm_layout.addWidget(QLabel("Windows does not require separate Accessibility permission."))
        root.addWidget(perm_box)

        save_btn = QPushButton("Save Settings")
        save_btn.setMinimumHeight(34)
        save_btn.clicked.connect(self._save)
        root.addWidget(save_btn)
        root.addStretch()

    def _save(self) -> None:
        s = self.controller.profile.settings
        prev_hand = s.prefer_hand_baseline
        prev_face = s.prefer_face_baseline

        s.camera = int(self.camera_sb.value())
        s.fusion_mode = self.fusion_cb.currentText()
        s.prefer_hand_baseline = self.hand_base_cb.isChecked()
        s.prefer_face_baseline = self.face_base_cb.isChecked()
        s.hand_min_confidence = float(self.hand_conf_sb.value())
        s.face_min_confidence = float(self.face_conf_sb.value())
        s.window_size = int(self.window_sb.value())
        s.consistency_threshold = int(self.thresh_sb.value())
        s.cooldown_seconds = float(self.cooldown_sb.value())
        s.start_on_launch = self.start_on_launch_cb.isChecked()
        s.launch_at_login = self.launch_login_cb.isChecked()

        set_launch_at_login(s.launch_at_login)
        reload_models = (prev_hand != s.prefer_hand_baseline) or (prev_face != s.prefer_face_baseline)
        self.controller.save(reload_models=reload_models)
