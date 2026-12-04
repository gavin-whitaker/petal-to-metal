"""Live tab: camera preview, hand+face predictions, hold progress, controls, and activity log."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from app.engine import EngineThread


class LiveView(QWidget):
    def __init__(self, controller: ProfileController, engine: EngineThread) -> None:
        super().__init__()
        self.controller = controller
        self.engine = engine
        self._running = False

        root = QHBoxLayout(self)

        # Left column: video preview + controls
        left = QVBoxLayout()
        self.preview = QLabel("Camera is off. Click 'Start Assistant' to begin.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 420)
        self.preview.setStyleSheet(
            "background-color: #0F172A; color: #94A3B8; border-radius: 8px; font-size: 14px;"
        )
        left.addWidget(self.preview, stretch=1)

        controls = QHBoxLayout()
        self.start_btn = QPushButton("Start Assistant")
        self.start_btn.setMinimumHeight(36)
        self.start_btn.clicked.connect(self.toggle)
        controls.addWidget(self.start_btn)

        self.dry_run_cb = QCheckBox("Dry Run (safe preview)")
        self.dry_run_cb.setChecked(self.controller.profile.settings.dry_run)
        self.dry_run_cb.toggled.connect(self._toggle_dry_run)
        controls.addWidget(self.dry_run_cb)

        self.recalib_btn = QPushButton("Recalibrate Face")
        self.recalib_btn.clicked.connect(self.engine.recalibrate_face)
        controls.addWidget(self.recalib_btn)
        controls.addStretch()
        left.addLayout(controls)
        root.addLayout(left, stretch=3)

        # Right column: live telemetry + activity log
        right = QVBoxLayout()
        status_box = QGroupBox("Live Perception")
        status_layout = QVBoxLayout(status_box)
        self.fps_lbl = QLabel("FPS: --")
        self.hand_lbl = QLabel("Hand: neutral (0.00) | side: any")
        self.stable_lbl = QLabel("Confirmed Hand: -")
        self.face_lbl = QLabel("Face: neutral (0.00)")
        self.calib_lbl = QLabel("Face Calibration: ready")
        self.hold_bar = QProgressBar()
        self.hold_bar.setRange(0, 100)
        self.hold_bar.setFormat("Hold Trigger: %p%")

        for w in (
            self.fps_lbl,
            self.hand_lbl,
            self.stable_lbl,
            self.face_lbl,
            self.calib_lbl,
            self.hold_bar,
        ):
            status_layout.addWidget(w)
        right.addWidget(status_box)

        log_box = QGroupBox("Activity Log")
        log_layout = QVBoxLayout(log_box)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(300)
        log_layout.addWidget(self.log_text)
        right.addWidget(log_box, stretch=1)

        root.addLayout(right, stretch=2)

        self.engine.frame_ready.connect(self._on_frame)
        self.engine.state_changed.connect(self._on_state)
        self.engine.log_message.connect(self.append_log)
        self.engine.running_changed.connect(self._on_running)
        self.engine.error.connect(lambda msg: self.append_log(f"ERROR: {msg}"))
        self.controller.changed.connect(self._sync_profile)

    def _sync_profile(self, _reload: bool) -> None:
        self.dry_run_cb.blockSignals(True)
        self.dry_run_cb.setChecked(self.controller.profile.settings.dry_run)
        self.dry_run_cb.blockSignals(False)

    def _toggle_dry_run(self, checked: bool) -> None:
        self.controller.profile.settings.dry_run = checked
        self.controller.save(reload_models=False)
        self.append_log(f"dry_run = {checked}")

    def toggle(self) -> None:
        if self._running:
            self.engine.stop_engine(wait=False)
        else:
            self.engine.preview_enabled = True
            self.engine.start_engine()

    def _on_running(self, running: bool) -> None:
        self._running = running
        self.start_btn.setText("Stop Assistant" if running else "Start Assistant")
        if not running:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Camera is off. Click 'Start Assistant' to begin.")

    def _on_frame(self, img: QImage) -> None:
        pix = QPixmap.fromImage(img)
        scaled = pix.scaled(
            self.preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(scaled)

    def _on_state(self, st: dict) -> None:
        self.fps_lbl.setText(f"FPS: {st['fps']:.1f}")
        self.hand_lbl.setText(
            f"Hand: {st['hand_label']} ({st['hand_confidence']:.2f}) | side: {st['handedness']}"
        )
        self.stable_lbl.setText(f"Confirmed Hand: {st['stable_hand']}")
        self.face_lbl.setText(f"Face: {st['face_label']} ({st['face_confidence']:.2f})")
        self.calib_lbl.setText(
            "Face Calibration: calibrated" if st["face_calibrated"] else "Face Calibration: warming up..."
        )
        self.hold_bar.setValue(int(st["hold_progress"] * 100))

    def append_log(self, text: str) -> None:
        self.log_text.appendPlainText(text)
