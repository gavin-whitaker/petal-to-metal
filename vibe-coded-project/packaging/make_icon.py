"""Render Multimodal Assistant icons (.icns on macOS, .ico for Windows)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication


def render_png(out_path: Path, size: int) -> None:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#0F2D33"))
    p.setPen(Qt.PenStyle.NoPen)
    margin = max(2, size // 32)
    p.drawRoundedRect(margin, margin, size - 2 * margin, size - 2 * margin, size * 0.22, size * 0.22)

    pen = QPen(QColor("#38D9C0"))
    pen.setWidth(max(2, size // 28))
    p.setPen(pen)
    cx, cy = size // 2, size // 2
    r = size // 4
    p.drawEllipse(cx - r, cy - r, r * 2, r * 2)
    p.setBrush(QColor("#38D9C0"))
    dot_r = max(2, size // 24)
    for dx, dy in [(-r // 2, -r // 4), (r // 2, -r // 4), (0, r // 3)]:
        p.drawEllipse(cx + dx - dot_r, cy + dy - dot_r, dot_r * 2, dot_r * 2)
    p.end()
    img.save(str(out_path), "PNG")


def main() -> None:
    _app = QApplication.instance() or QApplication(sys.argv)
    out_dir = Path(__file__).resolve().parent
    png_256 = out_dir / "icon_256.png"
    render_png(png_256, 256)

    # Save .ico for Windows if QImage supports it, else keep PNG
    img = QImage(str(png_256))
    img.save(str(out_dir / "MultimodalAssistant.ico"), "ICO")

    if sys.platform == "darwin":
        import shutil

        iconset = out_dir / "MultimodalAssistant.iconset"
        if iconset.exists():
            shutil.rmtree(iconset)
        iconset.mkdir(exist_ok=True)
        for sz in (16, 32, 128, 256, 512):
            render_png(iconset / f"icon_{sz}x{sz}.png", sz)
            render_png(iconset / f"icon_{sz}x{sz}@2x.png", sz * 2)
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(out_dir / "MultimodalAssistant.icns")],
            check=True,
        )
    print(f"Icons generated in {out_dir}")


if __name__ == "__main__":
    main()
