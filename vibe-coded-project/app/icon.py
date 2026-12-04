"""Programmatic app and menu-bar / system-tray icons (cross-platform)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap


def app_icon(size: int = 256) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#0F2D33"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(8, 8, size - 16, size - 16, size * 0.22, size * 0.22)

    pen = QPen(QColor("#38D9C0"))
    pen.setWidth(max(3, size // 28))
    p.setPen(pen)
    cx, cy = size // 2, size // 2
    r = size // 4
    p.drawEllipse(cx - r, cy - r, r * 2, r * 2)
    p.setBrush(QColor("#38D9C0"))
    dot_r = max(4, size // 24)
    for dx, dy in [(-r // 2, -r // 4), (r // 2, -r // 4), (0, r // 3)]:
        p.drawEllipse(cx + dx - dot_r, cy + dy - dot_r, dot_r * 2, dot_r * 2)
    p.end()
    return QIcon(pix)


def tray_icon(active: bool = False) -> QIcon:
    size = 64
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = QColor("#22C55E") if active else QColor("#94A3B8")
    p.setBrush(color)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(10, 10, size - 20, size - 20)
    p.setBrush(QColor("#0F172A"))
    p.drawEllipse(22, 22, size - 44, size - 44)
    p.end()
    return QIcon(pix)
