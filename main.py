"""Entry point for OpenWebRX+ Desktop GUI Client."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile

_MUTEX_NAME = "Local\\YO3IWA_OpenWebRX_Desktop_GUI_SingleInstance"
_HWND_FILE = os.path.join(tempfile.gettempdir(), "yo3iwa_openwebrx_gui.hwnd")
_ERROR_ALREADY_EXISTS = 183
_SW_SHOW = 5
_SW_RESTORE = 9


def _acquire_single_instance_win32():
    """Acquire a Windows kernel named mutex. Returns handle if primary, or None if already running."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool
    handle = kernel32.CreateMutexW(None, False, _MUTEX_NAME)
    if not handle:
        return True  # Fallback: don't block startup if OS call fails unexpectedly
    if ctypes.get_last_error() == _ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return None
    return handle


def _bring_existing_window_to_front() -> None:
    """Restore and focus the already-running OpenWebRX+ Desktop GUI window on Windows."""
    if sys.platform != "win32":
        return
    try:
        with open(_HWND_FILE, "r", encoding="utf-8") as f:
            hwnd = int(f.read().strip())
        if hwnd <= 0:
            return
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.IsWindow.argtypes = [ctypes.c_void_p]
        user32.IsIconic.argtypes = [ctypes.c_void_p]
        user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        user32.BringWindowToTop.argtypes = [ctypes.c_void_p]
        user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        if not user32.IsWindow(hwnd):
            return
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, _SW_RESTORE)
        else:
            user32.ShowWindow(hwnd, _SW_SHOW)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    except Exception:
        pass


def _record_window_hwnd(hwnd: int) -> None:
    try:
        with open(_HWND_FILE, "w", encoding="utf-8") as f:
            f.write(str(int(hwnd)))
    except Exception:
        pass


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
    mutex_handle = None
    if sys.platform == "win32" and os.environ.get("OPENWEBRX_ALLOW_MULTI") != "1":
        mutex_handle = _acquire_single_instance_win32()
        if mutex_handle is None:
            _bring_existing_window_to_front()
            return 0

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from openwebrx_gui.main_window import MainWindow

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
    if sys.platform == "win32":
        _record_window_hwnd(int(win.winId()))

    try:
        return app.exec()
    finally:
        if mutex_handle and sys.platform == "win32" and mutex_handle is not True:
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                kernel32.CloseHandle(mutex_handle)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
