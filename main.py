"""Entry point for OpenWebRX+ Desktop GUI Client."""

from __future__ import annotations

import ctypes
import os
import sys

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from openwebrx_gui.main_window import MainWindow


def _get_paths() -> tuple[str, str]:
    """Return (writable_app_dir, bundled_resource_dir) for dev or PyInstaller exe."""
    if getattr(sys, "frozen", False):
        app_dir = os.path.dirname(sys.executable)
        res_dir = getattr(sys, "_MEIPASS", app_dir)
    else:
        app_dir = os.path.dirname(os.path.abspath(__file__))
        res_dir = app_dir
    return app_dir, res_dir


def main() -> int:
    # Ensure Windows taskbar displays our custom YO3IWA app icon
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("yo3iwa.openwebrx.desktop.1")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("OpenWebRX+ YO3IWA")

    app_dir, res_dir = _get_paths()
    config_path = os.path.join(app_dir, "config.json")

    icon_path = os.path.join(res_dir, "assets", "yo3iwa.ico")
    if not os.path.exists(icon_path):
        icon_path = os.path.join(app_dir, "assets", "yo3iwa.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    win = MainWindow(config_path=config_path)
    if os.path.exists(icon_path):
        win.setWindowIcon(QIcon(icon_path))
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
