"""Bindings tab: map (gesture, hand, face, trigger) -> macro with conflict warnings."""

from __future__ import annotations

import uuid

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from src.profile import Binding, validate_profile

HAND_GESTURES = ["open_palm", "fist", "peace", "thumbs_up", "pinch"]
FACE_CUES = ["any", "neutral", "eyebrow_raise", "left_wink", "right_wink", "mouth_open"]


class BindingDialog(QDialog):
    def __init__(
        self,
        gestures: list[str],
        macros: list[str],
        existing: Binding | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Binding" if existing else "Add Binding")
        layout = QFormLayout(self)

        self.gesture_cb = QComboBox()
        self.gesture_cb.setEditable(True)
        self.gesture_cb.addItems(gestures)

        self.hand_cb = QComboBox()
        self.hand_cb.addItems(["any", "left", "right"])

        self.face_cb = QComboBox()
        self.face_cb.addItems(FACE_CUES)

        self.trigger_cb = QComboBox()
        self.trigger_cb.addItems(["tap", "hold", "combo"])

        self.seconds_sb = QDoubleSpinBox()
        self.seconds_sb.setRange(0.2, 10.0)
        self.seconds_sb.setSingleStep(0.1)
        self.seconds_sb.setValue(1.0)

        self.then_cb = QComboBox()
        self.then_cb.setEditable(True)
        self.then_cb.addItems(gestures)

        self.within_sb = QDoubleSpinBox()
        self.within_sb.setRange(0.3, 5.0)
        self.within_sb.setSingleStep(0.1)
        self.within_sb.setValue(1.5)

        self.macro_cb = QComboBox()
        self.macro_cb.addItems(macros)

        if existing:
            self.gesture_cb.setCurrentText(existing.gesture)
            self.hand_cb.setCurrentText(existing.hand)
            self.face_cb.setCurrentText(existing.face)
            self.trigger_cb.setCurrentText(existing.trigger)
            self.seconds_sb.setValue(existing.seconds)
            self.then_cb.setCurrentText(existing.then or gestures[0])
            self.within_sb.setValue(existing.within)
            if existing.macro in macros:
                self.macro_cb.setCurrentText(existing.macro)

        layout.addRow("Hand Gesture:", self.gesture_cb)
        layout.addRow("Hand Side:", self.hand_cb)
        layout.addRow("Face Cue:", self.face_cb)
        layout.addRow("Trigger Type:", self.trigger_cb)
        layout.addRow("Hold Seconds:", self.seconds_sb)
        layout.addRow("Combo Second Gesture:", self.then_cb)
        layout.addRow("Combo Window (s):", self.within_sb)
        layout.addRow("Macro:", self.macro_cb)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addRow(btns)

    def to_binding(self, bid: str | None = None, enabled: bool = True) -> Binding:
        return Binding(
            id=bid or f"b_{uuid.uuid4().hex[:8]}",
            gesture=self.gesture_cb.currentText().strip(),
            hand=self.hand_cb.currentText(),
            face=self.face_cb.currentText(),
            trigger=self.trigger_cb.currentText(),
            seconds=float(self.seconds_sb.value()),
            then=self.then_cb.currentText().strip() if self.trigger_cb.currentText() == "combo" else "",
            within=float(self.within_sb.value()),
            macro=self.macro_cb.currentText(),
            enabled=enabled,
        )


class BindingsView(QWidget):
    def __init__(self, controller: ProfileController) -> None:
        super().__init__()
        self.controller = controller

        root = QVBoxLayout(self)
        self.warning_lbl = QLabel("")
        self.warning_lbl.setStyleSheet("color: #F59E0B; font-weight: bold;")
        root.addWidget(self.warning_lbl)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Enabled", "Gesture", "Hand", "Face Cue", "Trigger", "Params", "Macro"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._on_item_changed)
        root.addWidget(self.table)

        btns = QHBoxLayout()
        add_btn = QPushButton("Add Binding")
        edit_btn = QPushButton("Edit Selected")
        del_btn = QPushButton("Delete Selected")
        add_btn.clicked.connect(self._add)
        edit_btn.clicked.connect(self._edit)
        del_btn.clicked.connect(self._delete)
        btns.addWidget(add_btn)
        btns.addWidget(edit_btn)
        btns.addWidget(del_btn)
        btns.addStretch()
        root.addLayout(btns)

        self.controller.changed.connect(lambda _: self.refresh())
        self.refresh()

    def _gesture_choices(self) -> list[str]:
        custom = [g.name for g in self.controller.profile.custom_gestures]
        return HAND_GESTURES + [g for g in custom if g not in HAND_GESTURES]

    def refresh(self) -> None:
        self.table.blockSignals(True)
        bindings = self.controller.profile.bindings
        self.table.setRowCount(len(bindings))
        for r, b in enumerate(bindings):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if b.enabled else Qt.CheckState.Unchecked)
            self.table.setItem(r, 0, chk)

            params = "-"
            if b.trigger == "hold":
                params = f"{b.seconds:.1f}s"
            elif b.trigger == "combo":
                params = f"-> {b.then} ({b.within:.1f}s)"

            for c, val in enumerate([b.gesture, b.hand, b.face, b.trigger, params, b.macro], start=1):
                item = QTableWidgetItem(val)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)

        warnings = validate_profile(self.controller.profile)
        self.warning_lbl.setText(" | ".join(warnings) if warnings else "")

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self.controller.profile.bindings):
            self.controller.profile.bindings[row].enabled = (
                item.checkState() == Qt.CheckState.Checked
            )
            self.controller.save(reload_models=False)

    def _add(self) -> None:
        macros = list(self.controller.profile.macros.keys())
        if not macros:
            return
        dlg = BindingDialog(self._gesture_choices(), macros, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.controller.profile.bindings.append(dlg.to_binding())
            self.controller.save(reload_models=False)

    def _edit(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.controller.profile.bindings):
            return
        existing = self.controller.profile.bindings[row]
        macros = list(self.controller.profile.macros.keys())
        dlg = BindingDialog(self._gesture_choices(), macros, existing=existing, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.controller.profile.bindings[row] = dlg.to_binding(
                bid=existing.id, enabled=existing.enabled
            )
            self.controller.save(reload_models=False)

    def _delete(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self.controller.profile.bindings):
            self.controller.profile.bindings.pop(row)
            self.controller.save(reload_models=False)
