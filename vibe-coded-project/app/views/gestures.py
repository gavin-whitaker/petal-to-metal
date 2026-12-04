"""Gestures tab: built-in + custom hand gestures, webcam recording, and MLP retraining."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from app.engine import EngineThread
from src.models.custom_gestures import SampleStore, retrain_custom_hand_model

BUILTIN_HAND_GESTURES = ["open_palm", "fist", "peace", "thumbs_up", "pinch", "neutral"]


class RetrainWorker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(float, list)
    failed = Signal(str)

    def __init__(self, store: SampleStore) -> None:
        super().__init__()
        self.store = store

    def run(self) -> None:
        try:
            _path, acc, classes = retrain_custom_hand_model(
                self.store,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.finished_ok.emit(acc, classes)
        except Exception as exc:
            self.failed.emit(str(exc))


class GesturesView(QWidget):
    def __init__(self, controller: ProfileController, engine: EngineThread) -> None:
        super().__init__()
        self.controller = controller
        self.engine = engine
        self._worker: RetrainWorker | None = None

        root = QVBoxLayout(self)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Gesture", "Type", "Custom Samples"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        root.addWidget(self.table)

        self.status_lbl = QLabel("Record custom hand gestures (200 frames) and retrain the MLP.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        root.addWidget(self.status_lbl)
        root.addWidget(self.progress)

        btns = QHBoxLayout()
        rec_new_btn = QPushButton("Record New Gesture")
        rec_sel_btn = QPushButton("Add Samples to Selected")
        retrain_btn = QPushButton("Retrain Model")
        del_btn = QPushButton("Delete Selected")
        rec_new_btn.clicked.connect(self._record_new)
        rec_sel_btn.clicked.connect(self._record_selected)
        retrain_btn.clicked.connect(self._retrain)
        del_btn.clicked.connect(self._delete)
        btns.addWidget(rec_new_btn)
        btns.addWidget(rec_sel_btn)
        btns.addWidget(retrain_btn)
        btns.addWidget(del_btn)
        btns.addStretch()
        root.addLayout(btns)

        self.engine.recording_progress.connect(self._on_rec_progress)
        self.engine.recording_finished.connect(self._on_rec_finished)
        self.controller.changed.connect(lambda _: self.refresh())
        self.refresh()

    def refresh(self) -> None:
        counts = self.controller.samples.list_gestures()
        all_names = list(BUILTIN_HAND_GESTURES)
        for name in counts:
            if name not in all_names:
                all_names.append(name)

        self.table.setRowCount(len(all_names))
        for r, name in enumerate(all_names):
            gtype = "built-in" if name in BUILTIN_HAND_GESTURES else "custom"
            cnt = str(counts.get(name, 0))
            for c, val in enumerate((name, gtype, cnt)):
                self.table.setItem(r, c, QTableWidgetItem(val))

    def _selected_name(self) -> str | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        return item.text() if item else None

    def _record_new(self) -> None:
        name, ok = QInputDialog.getText(self, "New Gesture", "Gesture name (e.g. rock_on):")
        if not ok or not name.strip():
            return
        clean = name.strip().lower().replace(" ", "_")
        self.engine.preview_enabled = True
        self.engine.start_recording(clean, count=200, delay=3.0)

    def _record_selected(self) -> None:
        name = self._selected_name()
        if not name:
            return
        self.engine.preview_enabled = True
        self.engine.start_recording(name, count=200, delay=3.0)

    def _on_rec_progress(self, msg: str, done: int, total: int) -> None:
        self.status_lbl.setText(msg)
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(done)

    def _on_rec_finished(self, gesture: str, total: int) -> None:
        self.status_lbl.setText(f"Saved {total} total samples for '{gesture}'. Click 'Retrain Model'.")
        existing = {g.name for g in self.controller.profile.custom_gestures}
        if gesture not in BUILTIN_HAND_GESTURES and gesture not in existing:
            from src.profile import CustomGesture

            self.controller.profile.custom_gestures.append(CustomGesture(name=gesture, sample_count=total))
        else:
            for g in self.controller.profile.custom_gestures:
                if g.name == gesture:
                    g.sample_count = total
        self.controller.save(reload_models=False)
        self.refresh()

    def _retrain(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._worker = RetrainWorker(self.controller.samples)
        self._worker.progress.connect(lambda pct, msg: (self.progress.setValue(pct), self.status_lbl.setText(msg)))
        self._worker.finished_ok.connect(self._on_retrain_ok)
        self._worker.failed.connect(lambda err: QMessageBox.warning(self, "Retrain Failed", err))
        self._worker.start()

    def _on_retrain_ok(self, acc: float, classes: list) -> None:
        self.status_lbl.setText(
            f"Retrained MLP on {len(classes)} classes (val accuracy: {acc:.1%})."
        )
        self.controller.profile.settings.hand_model = "custom"
        self.controller.profile.settings.prefer_hand_baseline = False
        self.controller.save(reload_models=True)

    def _delete(self) -> None:
        name = self._selected_name()
        if not name or name in BUILTIN_HAND_GESTURES:
            return
        self.controller.samples.delete(name)
        self.controller.profile.custom_gestures = [
            g for g in self.controller.profile.custom_gestures if g.name != name
        ]
        self.controller.save(reload_models=False)
        self.refresh()
