"""Macros tab: macro library and step editor with shortcut recorder, app picker, and Test Run."""

from __future__ import annotations

import uuid
from typing import Callable

from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProfileController
from app.system import list_installed_apps
from src.engine.macros import MEDIA_KEYS, STEP_TYPES, WINDOW_POSITIONS, MacroRunner
from src.profile import Macro


def _qkeyseq_to_list(seq: QKeySequence) -> list[str]:
    text = seq.toString(QKeySequence.SequenceFormat.PortableText)
    if not text:
        return []
    parts = [p.strip().lower() for p in text.split("+") if p.strip()]
    return ["cmd" if p == "meta" else p for p in parts]


class StepDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Macro Step")
        layout = QFormLayout(self)

        self.type_cb = QComboBox()
        self.type_cb.addItems(list(STEP_TYPES))
        self.type_cb.currentTextChanged.connect(self._update_fields)

        self.keyseq = QKeySequenceEdit()
        self.text_edit = QLineEdit()
        self.media_cb = QComboBox()
        self.media_cb.addItems(list(MEDIA_KEYS))
        self.window_cb = QComboBox()
        self.window_cb.addItems(list(WINDOW_POSITIONS))
        self.app_cb = QComboBox()
        self.app_cb.setEditable(True)
        self.app_cb.addItems(list_installed_apps()[:100])
        self.delay_sb = QSpinBox()
        self.delay_sb.setRange(10, 10000)
        self.delay_sb.setValue(200)

        layout.addRow("Step Type:", self.type_cb)
        layout.addRow("Hotkey:", self.keyseq)
        layout.addRow("Text / URL / Command / Key:", self.text_edit)
        layout.addRow("Media Key:", self.media_cb)
        layout.addRow("Window Position:", self.window_cb)
        layout.addRow("Application:", self.app_cb)
        layout.addRow("Delay (ms):", self.delay_sb)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addRow(btns)
        self._update_fields(self.type_cb.currentText())

    def _update_fields(self, stype: str) -> None:
        self.keyseq.setEnabled(stype == "hotkey")
        self.media_cb.setEnabled(stype == "media_key")
        self.window_cb.setEnabled(stype == "window")
        self.app_cb.setEnabled(stype == "open_app")
        self.delay_sb.setEnabled(stype == "delay_ms")
        self.text_edit.setEnabled(
            stype in ("press_key", "type_text", "open_url", "applescript", "shell", "notification")
        )

    def to_step(self) -> dict:
        stype = self.type_cb.currentText()
        if stype == "hotkey":
            return {"type": "hotkey", "keys": _qkeyseq_to_list(self.keyseq.keySequence()) or ["space"]}
        if stype == "press_key":
            return {"type": "press_key", "key": self.text_edit.text().strip() or "space"}
        if stype == "type_text":
            return {"type": "type_text", "text": self.text_edit.text()}
        if stype == "media_key":
            return {"type": "media_key", "key": self.media_cb.currentText()}
        if stype == "open_app":
            return {"type": "open_app", "app": self.app_cb.currentText().strip()}
        if stype == "open_url":
            return {"type": "open_url", "url": self.text_edit.text().strip()}
        if stype == "delay_ms":
            return {"type": "delay_ms", "ms": int(self.delay_sb.value())}
        if stype == "window":
            return {"type": "window", "position": self.window_cb.currentText()}
        if stype == "applescript":
            return {"type": "applescript", "script": self.text_edit.text()}
        if stype == "shell":
            return {"type": "shell", "command": self.text_edit.text()}
        if stype == "notification":
            return {"type": "notification", "title": "Multimodal Assistant", "body": self.text_edit.text()}
        return {"type": stype}


class MacrosView(QWidget):
    def __init__(
        self,
        controller: ProfileController,
        log: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self.controller = controller
        self._log = log
        self._runner = MacroRunner(dry_run=controller.profile.settings.dry_run, on_log=log)

        root = QHBoxLayout(self)

        # Left: Macro list
        left = QVBoxLayout()
        left.addWidget(QLabel("Macros"))
        self.macro_list = QListWidget()
        self.macro_list.currentRowChanged.connect(self._on_select_macro)
        left.addWidget(self.macro_list)

        m_btns = QHBoxLayout()
        new_btn = QPushButton("New")
        del_btn = QPushButton("Delete")
        new_btn.clicked.connect(self._new_macro)
        del_btn.clicked.connect(self._delete_macro)
        m_btns.addWidget(new_btn)
        m_btns.addWidget(del_btn)
        left.addLayout(m_btns)
        root.addLayout(left, stretch=1)

        # Right: Steps editor
        right = QVBoxLayout()
        self.steps_title = QLabel("Steps")
        right.addWidget(self.steps_title)
        self.steps_list = QListWidget()
        right.addWidget(self.steps_list)

        s_btns = QHBoxLayout()
        add_step_btn = QPushButton("Add Step")
        rm_step_btn = QPushButton("Remove Step")
        test_btn = QPushButton("Test Run")
        add_step_btn.clicked.connect(self._add_step)
        rm_step_btn.clicked.connect(self._remove_step)
        test_btn.clicked.connect(self._test_run)
        s_btns.addWidget(add_step_btn)
        s_btns.addWidget(rm_step_btn)
        s_btns.addStretch()
        s_btns.addWidget(test_btn)
        right.addLayout(s_btns)
        root.addLayout(right, stretch=2)

        self.controller.changed.connect(lambda _: self._sync())
        self._macro_ids: list[str] = []
        self._sync()

    def _sync(self) -> None:
        self._runner.dry_run = self.controller.profile.settings.dry_run
        cur = self.macro_list.currentRow()
        self.macro_list.blockSignals(True)
        self.macro_list.clear()
        self._macro_ids = list(self.controller.profile.macros.keys())
        for mid in self._macro_ids:
            m = self.controller.profile.macros[mid]
            self.macro_list.addItem(f"{m.name} ({mid})")
        self.macro_list.blockSignals(False)
        if self._macro_ids:
            self.macro_list.setCurrentRow(max(0, min(cur, len(self._macro_ids) - 1)))
            self._on_select_macro(self.macro_list.currentRow())
        else:
            self.steps_list.clear()

    def _current_macro(self) -> Macro | None:
        row = self.macro_list.currentRow()
        if 0 <= row < len(self._macro_ids):
            return self.controller.profile.macros.get(self._macro_ids[row])
        return None

    def _on_select_macro(self, row: int) -> None:
        self.steps_list.clear()
        m = self._current_macro()
        if m is None:
            return
        self.steps_title.setText(f"Steps for: {m.name}")
        for idx, step in enumerate(m.steps, start=1):
            self.steps_list.addItem(f"{idx}. {step}")

    def _new_macro(self) -> None:
        name, ok = QInputDialog.getText(self, "New Macro", "Macro name:")
        if not ok or not name.strip():
            return
        mid = "".join(c if c.isalnum() or c == "_" else "_" for c in name.strip().lower())
        if mid in self.controller.profile.macros:
            mid = f"{mid}_{uuid.uuid4().hex[:4]}"
        self.controller.profile.macros[mid] = Macro(id=mid, name=name.strip(), steps=[])
        self.controller.save(reload_models=False)

    def _delete_macro(self) -> None:
        m = self._current_macro()
        if m is None:
            return
        self.controller.profile.macros.pop(m.id, None)
        self.controller.save(reload_models=False)

    def _add_step(self) -> None:
        m = self._current_macro()
        if m is None:
            return
        dlg = StepDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            m.steps.append(dlg.to_step())
            self.controller.save(reload_models=False)

    def _remove_step(self) -> None:
        m = self._current_macro()
        row = self.steps_list.currentRow()
        if m is not None and 0 <= row < len(m.steps):
            m.steps.pop(row)
            self.controller.save(reload_models=False)

    def _test_run(self) -> None:
        m = self._current_macro()
        if m is not None:
            self._runner.dry_run = self.controller.profile.settings.dry_run
            self._runner.run_async(m)
