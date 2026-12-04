"""Entry point for the Multimodal Gesture Assistant desktop app (macOS & Windows).

Run from source: python -m app [--background]
"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from src.profile import log_file_path
from src.utils import app_support_dir

INSTANCE_KEY = (
    "MultimodalAssistantSingleInstance"
    if sys.platform == "win32"
    else str(app_support_dir() / "instance.sock")
)


def setup_logging() -> None:
    lp = log_file_path()
    lp.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(lp, maxBytes=1_000_000, backupCount=2)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()])
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def persist_matplotlib_cache() -> None:
    cache = app_support_dir() / "matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)


def notify_running_instance() -> bool:
    sock = QLocalSocket()
    sock.connectToServer(INSTANCE_KEY)
    if sock.waitForConnected(300):
        sock.write(b"show")
        sock.waitForBytesWritten(300)
        sock.disconnectFromServer()
        return True
    return False


def main() -> None:
    setup_logging()
    persist_matplotlib_cache()
    background = "--background" in sys.argv
    app = QApplication(sys.argv)
    app.setApplicationName("Multimodal Assistant")
    app.setQuitOnLastWindowClosed(False)
    if notify_running_instance():
        return

    from app.controller import ProfileController
    from app.engine import EngineThread
    from app.icon import app_icon
    from app.main_window import MainWindow

    app.setWindowIcon(app_icon())
    controller = ProfileController()
    engine = EngineThread(controller.profile, controller.samples)
    window = MainWindow(controller, engine)
    engine_log = logging.getLogger("engine")
    engine.log_message.connect(engine_log.info)
    engine.error.connect(engine_log.error)

    QLocalServer.removeServer(INSTANCE_KEY)
    server = QLocalServer()
    server.listen(INSTANCE_KEY)
    server.newConnection.connect(lambda: (server.nextPendingConnection(), window.show_dashboard()))

    if background:
        engine.preview_enabled = False
    else:
        window.show_dashboard()
    if controller.profile.settings.start_on_launch:
        QTimer.singleShot(300, window.live.toggle)
    app.aboutToQuit.connect(lambda: engine.stop_engine(wait=True))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
