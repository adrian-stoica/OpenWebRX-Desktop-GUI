"""Main Window for OpenWebRX+ Desktop GUI with Local PC Audio DSP."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import re
import sys
import time
import webbrowser
from typing import Optional

from PySide6.QtCore import QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QKeySequence, QPainter, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStatusBar,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .digimodes_panel import DigiModesPanel
from .dsp import AudioDSPEngine
from .waterfall_widget import COLORMAPS, WaterfallWidget
from .ws_client import OpenWebRXClient

MODE_DEFAULTS: dict[str, tuple[int, int]] = {
    "sam": (-4500, 4500),  # ±4.5 kHz audio (9 kHz RF) — sweet spot for SW
    "am": (-4000, 4000),
    "lsb": (-2700, -300),
    "usb": (300, 2700),
    "cw": (650, 950),
    "nfm": (-4000, 4000),
    "wfm": (-75000, 75000),
    "iq": (-4500, 4500),  # True Binaural ISB (L: LSB, R: USB) via 48 kHz complex I/Q
}

TUNING_STEPS = [10, 50, 100, 500, 1000, 2500, 3125, 5000, 6250, 9000, 10000, 12500, 25000, 100000]

WSJT_MODES: dict[str, tuple[int, int, float]] = {
    # mode_key: (low_cut, high_cut, cycle_seconds)
    "ft8": (100, 3000, 15.0),
    "ft4": (100, 3000, 7.5),
    "wspr": (1350, 1650, 120.0),
    "jt65": (100, 3000, 60.0),
    "jt9": (100, 3000, 60.0),
    "fst4": (100, 3000, 60.0),
    "fst4w": (1350, 1650, 120.0),
    "q65": (100, 3000, 60.0),
}

CORE_ANALOG_MODES: frozenset[str] = frozenset(
    {"sam", "am", "lsb", "usb", "cw", "nfm", "wfm", "bcfm", "iq", "empty"}
)

# Modes already decoded 100% locally on the PC (omitted from Server Decoders to keep server load low)
LOCAL_COVERED_MODES: frozenset[str] = frozenset(
    {
        "cwdecoder",
        "sstv",
        "fax",
        "rtty170",
        "rtty450",
        "rtty85",
        "sitorb",
        "navtex",
        "bpsk31",
        "bpsk63",
        "dsc",
        "audio",
    }
)

FT8_BAND_PRESETS: list[tuple[str, int, str]] = [
    ("80m", 3573000, "80m"),
    ("40m", 7074000, "40m"),
    ("30m", 10136000, "30m"),
    ("20m", 14074000, "20m"),
    ("15m", 21074000, "15m"),
    ("10m", 28074000, "10m"),
]


def _grid_to_latlon(grid: str) -> Optional[tuple[float, float]]:
    g = grid.strip().upper()
    if len(g) < 4:
        return None
    if not ("A" <= g[0] <= "R" and "A" <= g[1] <= "R" and g[2].isdigit() and g[3].isdigit()):
        return None
    lon = (ord(g[0]) - ord("A")) * 20.0 - 180.0 + int(g[2]) * 2.0 + 1.0
    lat = (ord(g[1]) - ord("A")) * 10.0 - 90.0 + int(g[3]) * 1.0 + 0.5
    return lat, lon


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return int(round(2.0 * r * math.asin(min(1.0, math.sqrt(a)))))

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0f131a;
    color: #e2e8f0;
    font-family: "Segoe UI", sans-serif;
    font-size: 9pt;
}
QGroupBox {
    border: 1px solid #263042;
    border-radius: 6px;
    margin-top: 10px;
    padding: 8px 8px 6px 8px;
    font-weight: 600;
    color: #93c5fd;
    background-color: #151b26;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 8px;
    color: #e2e8f0;
}
QPushButton:hover {
    background-color: #2c3b52;
    border-color: #475569;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:checked {
    background-color: #eab308;
    color: #0f172a;
    border-color: #facc15;
    font-weight: 700;
}
QPushButton#recBtn:checked {
    background-color: #dc2626;
    color: #ffffff;
    border-color: #f87171;
}
QPushButton#connectBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    font-weight: 600;
}
QPushButton#connectBtn:hover {
    background-color: #0369a1;
}
QLineEdit, QComboBox {
    background-color: #0b0f16;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 6px;
    color: #f1f5f9;
}
QLineEdit:focus, QComboBox:focus {
    border-color: #38bdf8;
}
QComboBox::drop-down {
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #111827;
    border: 1px solid #38bdf8;
    outline: 0;
    padding: 4px;
    color: #e2e8f0;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #0b0f16;
    border: 1px solid #263042;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #e2e8f0;
    border: 1px solid #475569;
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QProgressBar {
    background-color: #0b0f16;
    border: 1px solid #263042;
    border-radius: 3px;
    text-align: center;
    color: #e2e8f0;
    font-size: 8pt;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #22c55e;
    border-radius: 2px;
}
QPlainTextEdit {
    background-color: #0b0f16;
    border: 1px solid #263042;
    color: #cbd5e1;
    font-family: Consolas, monospace;
    font-size: 8.5pt;
}
QCheckBox {
    spacing: 7px;
    color: #e2e8f0;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 2px solid #94a3b8;
    background-color: #1e293b;
}
QCheckBox::indicator:hover {
    border-color: #38bdf8;
    background-color: #28374f;
}
QCheckBox::indicator:checked {
    border: 2px solid #38bdf8;
    background-color: #0284c7;
    __CHECK_IMG__
}
QCheckBox::indicator:checked:hover {
    border-color: #7dd3fc;
    background-color: #0ea5e9;
}
QCheckBox::indicator:disabled {
    border-color: #475569;
    background-color: #0f172a;
}
QStatusBar {
    background-color: #111622;
    border-top: 1px solid #263042;
}
QScrollArea {
    border: none;
}
QFrame#sectionCard {
    background-color: #141923;
    border: 1px solid #263042;
    border-radius: 6px;
}
QPushButton#sectionHeader {
    background-color: transparent;
    border: none;
    border-bottom: 1px solid #263042;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    border-bottom-left-radius: 0px;
    border-bottom-right-radius: 0px;
    padding: 6px 10px;
    text-align: left;
    color: #7dd3fc;
    font-weight: 600;
    font-size: 9pt;
}
QPushButton#sectionHeader:hover {
    background-color: #1a2333;
    color: #bae6fd;
}
QPushButton#sectionHeader[collapsed="true"] {
    border-bottom: none;
    border-radius: 5px;
}
"""


class _CollapsibleSection(QFrame):
    """Expandable / collapsible card replacing QGroupBox in the right sidebar."""

    def __init__(self, title: str, expanded: bool = True, spacing: int = 6, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("sectionCard")
        self._title = title
        self._expanded = bool(expanded)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._header_btn = QPushButton()
        self._header_btn.setObjectName("sectionHeader")
        self._header_btn.setCursor(Qt.PointingHandCursor)
        self._header_btn.clicked.connect(self.toggle)
        outer.addWidget(self._header_btn)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 8, 10, 10)
        self.body_layout.setSpacing(spacing)
        outer.addWidget(self.body)

        self._sync_ui()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        val = bool(expanded)
        if val != self._expanded:
            self._expanded = val
            self._sync_ui()

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def _sync_ui(self) -> None:
        arrow = "▾" if self._expanded else "▸"
        escaped = self._title.replace("&", "&&")
        self._header_btn.setText(f"{arrow}  {escaped}")
        self._header_btn.setProperty("collapsed", not self._expanded)
        self._header_btn.style().unpolish(self._header_btn)
        self._header_btn.style().polish(self._header_btn)
        self.body.setVisible(self._expanded)


class _HighlightComboDelegate(QStyledItemDelegate):
    """Paints a light-blue rounded pill + blue vertical bar for the active/hovered item."""

    def __init__(self, combo: QComboBox) -> None:
        super().__init__(combo)
        self._combo = combo

    def sizeHint(self, option, index) -> QSize:
        sz = super().sizeHint(option, index)
        return QSize(sz.width(), max(sz.height(), 28))

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)

        rect = option.rect.adjusted(2, 1, -2, -1)
        is_current = index.row() == self._combo.currentIndex()
        is_hovered = bool(option.state & (QStyle.State_Selected | QStyle.State_MouseOver))

        if is_current:
            # Light-blue background rectangle + bright blue vertical bar on the left
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(56, 189, 248, 72))
            painter.drawRoundedRect(rect, 4, 4)
            bar_rect = QRect(rect.left(), rect.top() + 2, 4, rect.height() - 4)
            painter.setBrush(QColor(56, 189, 248))
            painter.drawRoundedRect(bar_rect, 2, 2)
        elif is_hovered:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(56, 189, 248, 36))
            painter.drawRoundedRect(rect, 4, 4)
            bar_rect = QRect(rect.left(), rect.top() + 4, 3, rect.height() - 8)
            painter.setBrush(QColor(125, 211, 252, 180))
            painter.drawRoundedRect(bar_rect, 1, 1)

        text_rect = rect.adjusted(12, 0, -6, 0)
        font = QFont(option.font)
        if is_current:
            font.setWeight(QFont.DemiBold)
            painter.setPen(QColor(248, 250, 252))
        else:
            painter.setPen(QColor(226, 232, 240))
        painter.setFont(font)
        text = str(index.data(Qt.DisplayRole) or "")
        elided = painter.fontMetrics().elidedText(text, Qt.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, elided)
        painter.restore()


class MainWindow(QMainWindow):
    """OpenWebRX+ Desktop GUI Client."""

    cw_text_signal = Signal(str)

    def __init__(self, config_path: str) -> None:
        super().__init__()
        self._config_path = config_path
        self._cfg = self._load_config()

        self.setWindowTitle("OpenWebRX+ Desktop — Local PC Audio DSP")
        self.resize(1380, 840)
        self.setStyleSheet(self._build_stylesheet())

        # Receiver state
        self._connected = False
        self._dsp_started = False
        self._center_freq = 7350000
        self._bandwidth = 2048000
        self._offset_freq = 0
        self._low_cut = -4500
        self._high_cut = 4500
        self._mod = "sam"
        self._secondary_mod: str | bool = False
        self._rx_gps: Optional[tuple[float, float]] = None
        self._pending_ft8_freq: Optional[int] = None
        self._pending_digi_tune: Optional[tuple[int, str, int, int]] = None
        self._squelch = -150
        self._tuning_step = 1000
        self._current_sdr_id = ""
        self._current_profile_id = ""
        self._updating_profiles = False
        self._server_modes: dict[str, dict] = {}
        self._updating_modes = False
        self._allow_center_freq_changes = True

        # SNR Auto-Scanner state (triggered by 5 rapid scrolls or Scan buttons)
        self._scan_active = False
        self._scan_dir = 0
        self._scan_phase = "idle"  # 'idle' | 'sweeping' | 'waiting_fft'
        self._scan_cursor_freq = 0
        self._scan_hit_target: Optional[tuple[int, float]] = None
        self._scan_hops = 0
        self._scan_fft_frames = 0
        self._scan_cf_confirmed = False
        self._scan_wait_deadline = 0.0
        self._scan_max_freq = 30_000_000
        self._scan_ticks = 0
        self._scan_speeds = (10, 15, 18)  # gear-shift steps/sec: 10 -> 15 -> 18
        self._scan_speed_idx = 0
        self._scan_timer = QTimer(self)
        self._scan_timer.setInterval(100)  # 10 frequency steps per second (Gear 1)
        self._scan_timer.timeout.connect(self._on_scan_tick)
        self._rds_data: dict = {}
        self._rds_last_freq: int = 0
        self._rds_clear_timer = QTimer(self)
        self._rds_clear_timer.setSingleShot(True)
        self._rds_clear_timer.setInterval(12000)
        self._rds_clear_timer.timeout.connect(self._clear_rds)
        self._server_cpu = 0.0
        self._server_temp = 0.0
        self._server_clients = 0
        self._net_kbps = 0.0

        # Backend engines
        self.dsp = AudioDSPEngine()
        self.dsp.cw.set_callback(self.cw_text_signal.emit)
        self.client = OpenWebRXClient(self.dsp, self)

        self._build_ui()
        self._wire_signals()
        self._apply_saved_settings()
        self._setup_shortcuts()

        # Start local audio engine
        dev_idx = self._current_audio_device()
        try:
            self.dsp.start(device=dev_idx)
        except Exception as exc:
            self._append_log(f"Audio init error: {exc}", True)

        # Periodic telemetry timer (60 ms for crisp CW key-down LED & buffer meter)
        self._telem_timer = QTimer(self)
        self._telem_timer.timeout.connect(self._refresh_telemetry)
        self._telem_timer.start(60)

        # Auto-connect on startup
        if self._cfg.get("auto_connect", True):
            QTimer.singleShot(250, self._on_connect_clicked)

    @staticmethod
    def _build_stylesheet() -> str:
        """Build DARK_QSS with resolved path to bundled white checkmark icon."""
        roots = []
        if getattr(sys, "frozen", False):
            meipass = getattr(sys, "_MEIPASS", "")
            if meipass:
                roots.append(meipass)
            roots.append(os.path.dirname(sys.executable))
        roots.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        check_rule = ""
        for root in roots:
            cand = os.path.join(root, "assets", "check.png")
            if os.path.exists(cand):
                url = cand.replace("\\", "/")
                check_rule = f'image: url("{url}");'
                break
        return DARK_QSS.replace("__CHECK_IMG__", check_rule)

    # ------------------------------------------------------------------
    # Config persistence
    # ------------------------------------------------------------------
    def _load_config(self) -> dict:
        if os.path.exists(self._config_path):
            try:
                with open(self._config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_config(self) -> None:
        p = self.dsp.get_params()
        data = {
            "server_url": self.url_edit.text().strip(),
            "magic_key": self.key_edit.text(),
            "auto_connect": True,
            "colormap": self.cmap_combo.currentText(),
            "show_spectrum": self.spec_chk.isChecked(),
            "show_peak_hold": self.peak_chk.isChecked(),
            "show_bookmarks": self.bm_chk.isChecked(),
            "wf_min": self.wf_min_slider.value(),
            "wf_max": self.wf_max_slider.value(),
            "wf_gamma": self.wf_gamma_slider.value(),
            "wf_smooth": self.wf_smooth_slider.value(),
            "dsp": p.__dict__,
            "audio_device_name": self.dev_combo.currentText(),
            "cw_auto_pitch": self.cw_auto_pitch_chk.isChecked(),
            "cw_pitch_hz": self.cw_pitch_slider.value(),
            "cw_squelch_db": self.cw_sq_slider.value(),
            "scan_snr_db": self.scan_snr_slider.value(),
            "sidebar_width": (
                int(self.main_split.sizes()[1])
                if hasattr(self, "main_split") and len(self.main_split.sizes()) >= 2 and self.main_split.sizes()[1] >= 350
                else 390
            ),
            "sections_expanded": {
                "rx": self.rx_sec.is_expanded(),
                "dsp": self.dsp_sec.is_expanded(),
                "wf": self.wf_sec.is_expanded(),
            },
        }
        try:
            with open(self._config_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 4)
        root.setSpacing(6)

        # === Top Connection Bar ===
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        lbl_srv = QLabel("Server:")
        self.url_edit = QLineEdit(self._cfg.get("server_url", "http://192.168.1.100:8073"))
        self.url_edit.setFixedWidth(220)
        self.url_edit.setPlaceholderText("http://192.168.1.100:8073")

        lbl_key = QLabel("Key:")
        self.key_edit = QLineEdit(self._cfg.get("magic_key", ""))
        self.key_edit.setFixedWidth(85)
        self.key_edit.setPlaceholderText("optional")

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setObjectName("connectBtn")
        self.connect_btn.setFixedWidth(92)

        self.rx_info_lbl = QLabel("Disconnected")
        self.rx_info_lbl.setStyleSheet("color: #94a3b8; font-weight: 600;")

        self.web_settings_btn = QPushButton("Web Settings")
        self.web_settings_btn.setToolTip("Open OpenWebRX+ Settings in your web browser")
        self.ft8_toggle_btn = QPushButton("Server Dec")
        self.ft8_toggle_btn.setCheckable(True)
        self.ft8_toggle_btn.setToolTip("Show/Hide Server-Side Decoders (only modes available on the connected server)")
        self.map_btn = QPushButton("Map")
        self.map_btn.setToolTip("Open OpenWebRX+ Receiver Map (<server>/map) in your web browser")
        self.cw_toggle_btn = QPushButton("CW Dec")
        self.cw_toggle_btn.setCheckable(True)
        self.cw_toggle_btn.setToolTip("Show/Hide Local CW Morse Decoder panel")
        self.digi_toggle_btn = QPushButton("Digi Local")
        self.digi_toggle_btn.setCheckable(True)
        self.digi_toggle_btn.setToolTip("Show/Hide Local PC Digital Decoders (WEFAX, SSTV, RTTY, NAVTEX, PSK31/63)")
        self.log_toggle_btn = QPushButton("Log")
        self.log_toggle_btn.setCheckable(True)

        top_bar.addWidget(lbl_srv)
        top_bar.addWidget(self.url_edit)
        top_bar.addWidget(lbl_key)
        top_bar.addWidget(self.key_edit)
        top_bar.addWidget(self.connect_btn)
        top_bar.addSpacing(8)
        top_bar.addWidget(self.rx_info_lbl, 1)
        top_bar.addWidget(self.web_settings_btn)
        top_bar.addWidget(self.ft8_toggle_btn)
        top_bar.addWidget(self.map_btn)
        top_bar.addWidget(self.cw_toggle_btn)
        top_bar.addWidget(self.digi_toggle_btn)
        top_bar.addWidget(self.log_toggle_btn)
        root.addLayout(top_bar)

        # === Main Splitter: Left (Waterfall + CW Decoder + Log) | Right (Controls Dock) ===
        self.main_split = QSplitter(Qt.Horizontal)
        main_split = self.main_split

        # Left side: Waterfall + Collapsible CW Decoder + Collapsible Log
        left_split = QSplitter(Qt.Vertical)
        self.waterfall = WaterfallWidget()
        left_split.addWidget(self.waterfall)

        # --- Collapsible fldigi-style CW Decoder Panel ---
        self.cw_panel = QFrame()
        self.cw_panel.setStyleSheet(
            "QFrame { background-color: #111622; border: 1px solid #263042; border-radius: 5px; }"
        )
        cw_layout = QVBoxLayout(self.cw_panel)
        cw_layout.setContentsMargins(8, 6, 8, 6)
        cw_layout.setSpacing(5)

        cw_bar = QHBoxLayout()
        cw_bar.setSpacing(8)
        self.cw_enable_chk = QCheckBox("CW Decoder")
        self.cw_enable_chk.setStyleSheet("font-weight: 600; color: #4ade80; border: none;")

        self.cw_led = QLabel("●")
        self.cw_led.setFixedWidth(16)
        self.cw_led.setAlignment(Qt.AlignCenter)
        self.cw_led.setStyleSheet("color: #334155; font-size: 13pt; border: none;")
        self.cw_led.setToolTip("CW tone key-down indicator")

        self.cw_wpm_lbl = QLabel("20 WPM")
        self.cw_wpm_lbl.setFixedWidth(64)
        self.cw_wpm_lbl.setStyleSheet("color: #fde047; font-family: Consolas; font-weight: 700; border: none;")

        self.cw_reset_wpm_btn = QPushButton("Reset WPM")
        self.cw_reset_wpm_btn.setStyleSheet("padding: 2px 6px; font-size: 8pt;")

        self.cw_auto_pitch_chk = QCheckBox("Auto Pitch")
        self.cw_auto_pitch_chk.setChecked(True)
        self.cw_auto_pitch_chk.setStyleSheet("border: none;")

        self.cw_pitch_slider = QSlider(Qt.Horizontal)
        self.cw_pitch_slider.setRange(400, 1200)
        self.cw_pitch_slider.setValue(780)
        self.cw_pitch_slider.setFixedWidth(95)
        self.cw_pitch_slider.setEnabled(False)

        self.cw_pitch_lbl = QLabel("780 Hz")
        self.cw_pitch_lbl.setFixedWidth(52)
        self.cw_pitch_lbl.setStyleSheet("color: #7dd3fc; font-family: Consolas; border: none;")

        lbl_cw_sq = QLabel("SNR:")
        lbl_cw_sq.setStyleSheet("border: none;")
        self.cw_sq_slider = QSlider(Qt.Horizontal)
        self.cw_sq_slider.setRange(15, 120)  # 1.5 .. 12.0 dB
        self.cw_sq_slider.setValue(45)
        self.cw_sq_slider.setFixedWidth(75)
        self.cw_sq_lbl = QLabel("4.5 dB")
        self.cw_sq_lbl.setFixedWidth(44)
        self.cw_sq_lbl.setStyleSheet("font-family: Consolas; border: none;")

        self.cw_sym_lbl = QLabel("")
        self.cw_sym_lbl.setFixedWidth(60)
        self.cw_sym_lbl.setStyleSheet("color: #facc15; font-family: Consolas; font-weight: 700; border: none;")

        self.cw_copy_btn = QPushButton("Copy")
        self.cw_copy_btn.setStyleSheet("padding: 2px 7px; font-size: 8pt;")
        self.cw_clear_btn = QPushButton("Clear")
        self.cw_clear_btn.setStyleSheet("padding: 2px 7px; font-size: 8pt;")

        for w in (
            self.cw_enable_chk,
            self.cw_led,
            self.cw_wpm_lbl,
            self.cw_reset_wpm_btn,
            self.cw_auto_pitch_chk,
            self.cw_pitch_slider,
            self.cw_pitch_lbl,
            lbl_cw_sq,
            self.cw_sq_slider,
            self.cw_sq_lbl,
            self.cw_sym_lbl,
        ):
            cw_bar.addWidget(w)
        cw_bar.addStretch()
        cw_bar.addWidget(self.cw_copy_btn)
        cw_bar.addWidget(self.cw_clear_btn)
        cw_layout.addLayout(cw_bar)

        self.cw_text = QPlainTextEdit()
        self.cw_text.setReadOnly(True)
        self.cw_text.setPlaceholderText("Decoded CW text will appear here (tune a CW signal in CW / USB / LSB mode)...")
        self.cw_text.setStyleSheet(
            "QPlainTextEdit { background-color: #070b11; color: #4ade80; font-family: Consolas; font-size: 11pt; border: 1px solid #1e293b; padding: 4px; }"
        )
        self.cw_text.setMinimumHeight(95)
        self.cw_text.setMaximumHeight(200)
        cw_layout.addWidget(self.cw_text)

        self.cw_panel.setVisible(False)
        left_split.addWidget(self.cw_panel)

        # --- Collapsible WSJT-X style FT8 / FT4 / WSPR Decoder Panel ---
        self.ft8_panel = QFrame()
        self.ft8_panel.setStyleSheet(
            "QFrame { background-color: #111622; border: 1px solid #263042; border-radius: 5px; }"
        )
        ft8_layout = QVBoxLayout(self.ft8_panel)
        ft8_layout.setContentsMargins(8, 6, 8, 6)
        ft8_layout.setSpacing(5)

        ft8_bar = QHBoxLayout()
        ft8_bar.setSpacing(6)

        self.ft8_enable_chk = QCheckBox("Server Decode:")
        self.ft8_enable_chk.setStyleSheet("font-weight: 600; color: #38bdf8; border: none;")

        self.ft8_mode_combo = QComboBox()
        self.ft8_mode_combo.setMinimumWidth(120)
        self.ft8_mode_combo.setItemDelegate(_HighlightComboDelegate(self.ft8_mode_combo))
        for mk in ("ft8", "ft4", "wspr", "jt65", "jt9"):
            self.ft8_mode_combo.addItem(mk.upper(), mk)

        self.ft8_cycle_bar = QProgressBar()
        self.ft8_cycle_bar.setRange(0, 150)
        self.ft8_cycle_bar.setValue(0)
        self.ft8_cycle_bar.setFixedWidth(125)
        self.ft8_cycle_bar.setFormat("UTC 0.0 / 15s")

        lbl_jump = QLabel("FT8:")
        lbl_jump.setStyleSheet("color: #94a3b8; border: none;")

        ft8_bar.addWidget(self.ft8_enable_chk)
        ft8_bar.addWidget(self.ft8_mode_combo)
        ft8_bar.addWidget(self.ft8_cycle_bar)
        ft8_bar.addWidget(lbl_jump)

        for b_lbl, b_freq, prof_hint in FT8_BAND_PRESETS:
            jb = QPushButton(b_lbl)
            jb.setFixedWidth(36)
            jb.setStyleSheet("padding: 2px 3px; font-size: 8pt;")
            jb.setToolTip(f"Jump to {b_lbl} FT8 ({b_freq / 1e6:.3f} MHz USB)")
            jb.clicked.connect(lambda _=False, f=b_freq, ph=prof_hint: self._jump_ft8_band(f, ph))
            ft8_bar.addWidget(jb)

        self.ft8_cq_only_chk = QCheckBox("CQ only")
        self.ft8_cq_only_chk.setStyleSheet("border: none;")
        self.ft8_count_lbl = QLabel("0 decodes")
        self.ft8_count_lbl.setStyleSheet("color: #94a3b8; font-family: Consolas; font-size: 8pt; border: none;")
        self.ft8_clear_btn = QPushButton("Clear")
        self.ft8_clear_btn.setStyleSheet("padding: 2px 7px; font-size: 8pt;")

        ft8_bar.addStretch()
        ft8_bar.addWidget(self.ft8_cq_only_chk)
        ft8_bar.addWidget(self.ft8_count_lbl)
        ft8_bar.addWidget(self.ft8_clear_btn)
        ft8_layout.addLayout(ft8_bar)

        self.ft8_table = QTableWidget(0, 8)
        self.ft8_table.setHorizontalHeaderLabels(["UTC", "Mode", "dB", "DT", "Freq (MHz)", "Message", "Grid / Dist", "Country"])
        self.ft8_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.ft8_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.ft8_table.verticalHeader().setVisible(False)
        self.ft8_table.verticalHeader().setDefaultSectionSize(22)
        self.ft8_table.setAlternatingRowColors(True)
        self.ft8_table.setStyleSheet(
            "QTableWidget { background-color: #070b11; alternate-background-color: #0d1320; color: #e2e8f0; "
            "gridline-color: #1e293b; font-family: Consolas; font-size: 9pt; border: 1px solid #1e293b; }"
            "QTableWidget::item { padding: 0px 5px; }"
            "QHeaderView::section { background-color: #151b26; color: #93c5fd; border: 1px solid #263042; padding: 3px 5px; font-weight: 600; }"
        )
        hdr = self.ft8_table.horizontalHeader()
        hdr.setMinimumSectionSize(44)
        col_widths = {0: 82, 1: 60, 2: 50, 3: 56, 4: 100, 6: 152, 7: 135}
        for col, width in col_widths.items():
            hdr.setSectionResizeMode(col, QHeaderView.Interactive)
            self.ft8_table.setColumnWidth(col, width)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        self.ft8_table.setMinimumHeight(130)
        self.ft8_table.setMaximumHeight(280)
        ft8_layout.addWidget(self.ft8_table)

        self.ft8_panel.setVisible(False)
        left_split.addWidget(self.ft8_panel)

        # --- Collapsible Local Digital Modes Panel (WEFAX, SSTV, RTTY/NAVTEX, PSK31/63) ---
        rec_dir = os.path.join(os.path.dirname(self._config_path), "recordings")
        self.digi_panel = DigiModesPanel(self.dsp, rec_dir)
        self.digi_panel.setVisible(False)
        left_split.addWidget(self.digi_panel)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(150)
        self.log_box.setVisible(False)
        left_split.addWidget(self.log_box)
        left_split.setStretchFactor(0, 5)
        left_split.setStretchFactor(1, 1)
        left_split.setStretchFactor(2, 2)
        left_split.setStretchFactor(3, 3)
        left_split.setStretchFactor(4, 1)
        main_split.addWidget(left_split)

        # Right side: Scrollable Control Panel
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(365)
        scroll.setMaximumWidth(480)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._sidebar_scroll = scroll

        panel = QWidget()
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(4, 0, 10, 6)
        pv.setSpacing(6)

        # --- 1. Receiver Tuning & Profile ---
        self.rx_sec = _CollapsibleSection("Receiver & Tuning", expanded=True, spacing=6)
        rxl = self.rx_sec.body_layout

        # Large Frequency Input + Step Buttons
        freq_row = QHBoxLayout()
        self.step_dn_btn = QPushButton("◀")
        self.step_dn_btn.setFixedWidth(30)
        self.step_dn_btn.setToolTip("Left-click: step down | Right-click: side-step center freq")
        self.step_dn_btn.setContextMenuPolicy(Qt.CustomContextMenu)

        self.freq_edit = QLineEdit("7.350000")
        self.freq_edit.setAlignment(Qt.AlignCenter)
        f_font = QFont("Consolas", 16, QFont.Bold)
        self.freq_edit.setFont(f_font)
        self.freq_edit.setStyleSheet("color: #fde047; background: #090d14; padding: 4px;")
        self.freq_edit.setToolTip("Type frequency in MHz (e.g. 7.320) or kHz (e.g. 4625) and press Enter")

        self.step_up_btn = QPushButton("▶")
        self.step_up_btn.setFixedWidth(30)
        self.step_up_btn.setToolTip("Left-click: step up | Right-click: side-step center freq")
        self.step_up_btn.setContextMenuPolicy(Qt.CustomContextMenu)

        freq_row.addWidget(self.step_dn_btn)
        freq_row.addWidget(self.freq_edit, 1)
        freq_row.addWidget(self.step_up_btn)
        rxl.addLayout(freq_row)

        # S-Meter
        s_row = QHBoxLayout()
        self.smeter_lbl = QLabel("S0 (-120 dBm)")
        self.smeter_lbl.setFixedWidth(105)
        self.smeter_lbl.setStyleSheet("font-family: Consolas; font-size: 8.5pt; color: #94a3b8;")
        self.smeter_bar = QProgressBar()
        self.smeter_bar.setRange(-130, -30)
        self.smeter_bar.setValue(-120)
        self.smeter_bar.setTextVisible(False)
        self.smeter_bar.setFixedHeight(10)
        s_row.addWidget(self.smeter_lbl)
        s_row.addWidget(self.smeter_bar, 1)
        rxl.addLayout(s_row)

        # SNR Auto-Scanner controls (right under S-Meter; also triggered by 2 rapid scroll bursts)
        scan_row = QHBoxLayout()
        scan_row.setSpacing(4)
        self.scan_dn_btn = QPushButton("◀ Scan")
        self.scan_dn_btn.setCheckable(True)
        self.scan_dn_btn.setFixedWidth(62)
        self.scan_dn_btn.setToolTip("SNR Auto-Scan DOWN (10 steps/s; or 2 rapid scroll flicks DOWN; opposite scroll/Esc/click to stop)")
        self.scan_up_btn = QPushButton("Scan ▶")
        self.scan_up_btn.setCheckable(True)
        self.scan_up_btn.setFixedWidth(62)
        self.scan_up_btn.setToolTip("SNR Auto-Scan UP (10 steps/s; or 2 rapid scroll flicks UP; opposite scroll/Esc/click to stop)")
        scan_row.addWidget(self.scan_dn_btn)
        scan_row.addWidget(self.scan_up_btn)
        scan_row.addWidget(QLabel("SNR:"))
        self.scan_snr_slider = QSlider(Qt.Horizontal)
        self.scan_snr_slider.setRange(6, 26)
        self.scan_snr_slider.setValue(12)
        self.scan_snr_slider.setToolTip("Minimum local SNR (dB above noise floor) required to stop scanner on a signal")
        self.scan_snr_lbl = QLabel("12 dB")
        self.scan_snr_lbl.setFixedWidth(38)
        scan_row.addWidget(self.scan_snr_slider, 1)
        scan_row.addWidget(self.scan_snr_lbl)
        rxl.addLayout(scan_row)

        # Profile Selector
        prof_row = QHBoxLayout()
        prof_row.addWidget(QLabel("Profile:"))
        self.profile_combo = QComboBox()
        self.profile_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.profile_combo.setMinimumContentsLength(18)
        self.profile_combo.setItemDelegate(_HighlightComboDelegate(self.profile_combo))
        prof_row.addWidget(self.profile_combo, 1)
        rxl.addLayout(prof_row)

        # Demodulation Modes Grid
        mode_grid = QGridLayout()
        mode_grid.setSpacing(4)
        self.mode_buttons: dict[str, QPushButton] = {}
        modes_list = [
            ("sam", "SAM"), ("am", "AM"), ("lsb", "LSB"), ("usb", "USB"),
            ("cw", "CW"), ("ft8", "FT8"), ("nfm", "FM"), ("wfm", "WFM"),
        ]
        for idx, (m_key, m_lbl) in enumerate(modes_list):
            btn = QPushButton(m_lbl)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, mk=m_key: self._select_mode(mk))
            self.mode_buttons[m_key] = btn
            mode_grid.addWidget(btn, idx // 4, idx % 4)
        rxl.addLayout(mode_grid)

        # True Binaural ISB / Stereo Synchronous AM Toggle (L = LSB, R = USB via server I/Q stream)
        self.binaural_btn = QPushButton("Binaural ISB (L: LSB | R: USB)")
        self.binaural_btn.setCheckable(True)
        self.binaural_btn.setToolTip(
            "True Stereo Binaural reception (SDR#-style) from server 48 kHz I/Q stream:\n"
            "• Routes Lower Sideband (LSB) to Left ear and Upper Sideband (USB) to Right ear\n"
            "• Auto-locks AM carriers (Stereo Synchronous AM) to beat selective fading (QSB)\n"
            "• On CW/SSB without a carrier, signals below center go Left and above center go Right"
        )
        self.binaural_btn.clicked.connect(self._on_binaural_clicked)
        rxl.addWidget(self.binaural_btn)

        # Dynamic Server Digital Voice & Broadcast Selector (DMR, D-STAR, YSF, NXDN, P25, M17, FreeDV, DRM, DAB...)
        self.dv_row_widget = QWidget()
        dv_lay = QVBoxLayout(self.dv_row_widget)
        dv_lay.setContentsMargins(0, 2, 0, 0)
        dv_lay.setSpacing(4)
        dv_top = QHBoxLayout()
        dv_top.setContentsMargins(0, 0, 0, 0)
        dv_top.setSpacing(6)
        dv_top.addWidget(QLabel("Digital Voice:"))
        self.dv_combo = QComboBox()
        self.dv_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.dv_combo.setMinimumContentsLength(14)
        self.dv_combo.setItemDelegate(_HighlightComboDelegate(self.dv_combo))
        self.dv_combo.addItem("— Analog —", "")
        dv_top.addWidget(self.dv_combo, 1)
        dv_lay.addLayout(dv_top)

        self.meta_lbl = QLabel("")
        self.meta_lbl.setWordWrap(True)
        self.meta_lbl.setVisible(False)
        self.meta_lbl.setStyleSheet(
            "background-color: #0b1220; color: #7dd3fc; border: 1px solid #1e3a5f; "
            "border-radius: 4px; padding: 4px 6px; font-family: Consolas; font-size: 8.5pt;"
        )
        dv_lay.addWidget(self.meta_lbl)
        self.dv_row_widget.setVisible(False)
        rxl.addWidget(self.dv_row_widget)

        # Passband Presets & Readout
        pb_row = QHBoxLayout()
        self.pb_lbl = QLabel("Filter: ±4.5 kHz")
        self.pb_lbl.setStyleSheet("color: #cbd5e1; font-family: Consolas; font-size: 8pt;")
        pb_row.addWidget(self.pb_lbl)
        pb_row.addStretch()
        self.pb_preset_btns: list[QPushButton] = []
        for lbl, bw_hz in (("2.4k", 2400), ("3.2k", 3200), ("4.5k", 4500), ("5.5k", 5500), ("6k", 6000)):
            b = QPushButton(lbl)
            b.setFixedWidth(36)
            b.setStyleSheet("padding: 2px 3px; font-size: 8pt;")
            b.clicked.connect(lambda _=False, bw=bw_hz: self._apply_bw_preset(bw))
            self.pb_preset_btns.append(b)
            pb_row.addWidget(b)
        rxl.addLayout(pb_row)

        # Step + Squelch + Volume + REC
        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Step:"))
        self.step_combo = QComboBox()
        self.step_combo.setItemDelegate(_HighlightComboDelegate(self.step_combo))
        for st in TUNING_STEPS:
            lbl = f"{st} Hz" if st < 1000 else f"{st / 1000:g} kHz"
            self.step_combo.addItem(lbl, st)
        self.step_combo.setCurrentIndex(TUNING_STEPS.index(1000))
        step_row.addWidget(self.step_combo, 1)

        self.rec_btn = QPushButton("● REC WAV")
        self.rec_btn.setObjectName("recBtn")
        self.rec_btn.setCheckable(True)
        step_row.addWidget(self.rec_btn)
        rxl.addLayout(step_row)

        # Volume
        vol_row = QHBoxLayout()
        self.mute_btn = QPushButton("🔊")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedWidth(32)
        self.vol_slider = QSlider(Qt.Horizontal)
        self.vol_slider.setRange(0, 150)
        self.vol_slider.setValue(85)
        self.vol_lbl = QLabel("85%")
        self.vol_lbl.setFixedWidth(36)
        vol_row.addWidget(self.mute_btn)
        vol_row.addWidget(self.vol_slider, 1)
        vol_row.addWidget(self.vol_lbl)
        rxl.addLayout(vol_row)

        # Squelch
        sq_row = QHBoxLayout()
        sq_row.addWidget(QLabel("SQ:"))
        self.sq_slider = QSlider(Qt.Horizontal)
        self.sq_slider.setRange(-150, -10)
        self.sq_slider.setValue(-150)
        self.sq_lbl = QLabel("OFF")
        self.sq_lbl.setFixedWidth(44)
        sq_row.addWidget(self.sq_slider, 1)
        sq_row.addWidget(self.sq_lbl)
        rxl.addLayout(sq_row)

        # Server NR (off by default — let PC DSP handle NR!)
        self.srv_nr_chk = QCheckBox("Server-side NR")
        self.srv_nr_chk.setToolTip("Keep OFF when using PC Spectral NR for cleaner audio")
        self.srv_nr_chk.setChecked(False)
        rxl.addWidget(self.srv_nr_chk)

        pv.addWidget(self.rx_sec)

        # --- 2. PC Local Audio DSP & Jitter Buffer ---
        self.dsp_sec = _CollapsibleSection("PC Local Audio DSP & Buffer", expanded=True, spacing=6)
        dspl = self.dsp_sec.body_layout

        # Output Device
        dev_row = QHBoxLayout()
        dev_row.addWidget(QLabel("Audio:"))
        self.dev_combo = QComboBox()
        self.dev_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.dev_combo.setMinimumContentsLength(16)
        self.dev_combo.setItemDelegate(_HighlightComboDelegate(self.dev_combo))
        for idx, name in AudioDSPEngine.list_output_devices():
            self.dev_combo.addItem(name, idx)
        dev_row.addWidget(self.dev_combo, 1)
        dspl.addLayout(dev_row)

        # Target Jitter Buffer (150 .. 3000 ms)
        buf_row = QHBoxLayout()
        buf_row.addWidget(QLabel("Buffer:"))
        self.buf_slider = QSlider(Qt.Horizontal)
        self.buf_slider.setRange(150, 3000)
        self.buf_slider.setSingleStep(50)
        self.buf_slider.setValue(650)
        self.buf_lbl = QLabel("650 ms")
        self.buf_lbl.setFixedWidth(54)
        buf_row.addWidget(self.buf_slider, 1)
        buf_row.addWidget(self.buf_lbl)
        dspl.addLayout(buf_row)

        self.buf_fill_bar = QProgressBar()
        self.buf_fill_bar.setRange(0, 100)
        self.buf_fill_bar.setValue(0)
        self.buf_fill_bar.setFormat("Buffer: 0 ms (waiting)")
        dspl.addWidget(self.buf_fill_bar)

        # Spectral MMSE-STSA Noise Reduction
        nr_hdr = QHBoxLayout()
        self.pc_nr_chk = QCheckBox("PC Spectral NR (MMSE-STSA)")
        self.pc_nr_chk.setChecked(True)
        self.nr_freeze_btn = QPushButton("Freeze Noise")
        self.nr_freeze_btn.setCheckable(True)
        self.nr_freeze_btn.setStyleSheet("padding: 2px 6px; font-size: 8pt;")
        self.nr_reset_btn = QPushButton("Reset")
        self.nr_reset_btn.setStyleSheet("padding: 2px 6px; font-size: 8pt;")
        nr_hdr.addWidget(self.pc_nr_chk, 1)
        nr_hdr.addWidget(self.nr_freeze_btn)
        nr_hdr.addWidget(self.nr_reset_btn)
        dspl.addLayout(nr_hdr)

        nr_str_row = QHBoxLayout()
        nr_str_row.addWidget(QLabel("NR Strength:"))
        self.nr_str_slider = QSlider(Qt.Horizontal)
        self.nr_str_slider.setRange(0, 100)
        self.nr_str_slider.setValue(65)
        self.nr_str_lbl = QLabel("65%")
        self.nr_str_lbl.setFixedWidth(42)
        nr_str_row.addWidget(self.nr_str_slider, 1)
        nr_str_row.addWidget(self.nr_str_lbl)
        dspl.addLayout(nr_str_row)

        nr_fl_row = QHBoxLayout()
        nr_fl_row.addWidget(QLabel("Noise Floor:"))
        self.nr_floor_slider = QSlider(Qt.Horizontal)
        self.nr_floor_slider.setRange(-36, -6)
        self.nr_floor_slider.setValue(-18)
        self.nr_floor_lbl = QLabel("-18 dB")
        self.nr_floor_lbl.setFixedWidth(42)
        nr_fl_row.addWidget(self.nr_floor_slider, 1)
        nr_fl_row.addWidget(self.nr_floor_lbl)
        dspl.addLayout(nr_fl_row)

        # Auto-Notch + Noise Blanker
        an_row = QHBoxLayout()
        self.autonotch_chk = QCheckBox("Auto-Notch (Anti-Whistle)")
        self.autonotch_chk.setChecked(True)
        self.notch_badge = QLabel("0 tones")
        self.notch_badge.setStyleSheet("color: #94a3b8; font-size: 8pt;")
        an_row.addWidget(self.autonotch_chk, 1)
        an_row.addWidget(self.notch_badge)
        dspl.addLayout(an_row)

        nb_row = QHBoxLayout()
        self.nb_chk = QCheckBox("Noise Blanker (QRN)")
        self.nb_chk.setChecked(False)
        self.nb_slider = QSlider(Qt.Horizontal)
        self.nb_slider.setRange(25, 100)  # 2.5 .. 10.0 MAD
        self.nb_slider.setValue(50)
        self.nb_lbl = QLabel("5.0")
        self.nb_lbl.setFixedWidth(30)
        nb_row.addWidget(self.nb_chk)
        nb_row.addWidget(self.nb_slider, 1)
        nb_row.addWidget(self.nb_lbl)
        dspl.addLayout(nb_row)

        # Local Audio Filter (HP / LP / Warmth)
        self.bp_chk = QCheckBox("Local Audio Filter (Butterworth)")
        self.bp_chk.setChecked(True)
        dspl.addWidget(self.bp_chk)

        hp_row = QHBoxLayout()
        hp_row.addWidget(QLabel("High-Pass:"))
        self.hp_slider = QSlider(Qt.Horizontal)
        self.hp_slider.setRange(50, 600)
        self.hp_slider.setValue(180)
        self.hp_lbl = QLabel("180 Hz")
        self.hp_lbl.setFixedWidth(50)
        hp_row.addWidget(self.hp_slider, 1)
        hp_row.addWidget(self.hp_lbl)
        dspl.addLayout(hp_row)

        lp_row = QHBoxLayout()
        lp_row.addWidget(QLabel("Low-Pass:"))
        self.lp_slider = QSlider(Qt.Horizontal)
        self.lp_slider.setRange(1200, 5500)
        self.lp_slider.setValue(3600)
        self.lp_lbl = QLabel("3600 Hz")
        self.lp_lbl.setFixedWidth(50)
        lp_row.addWidget(self.lp_slider, 1)
        lp_row.addWidget(self.lp_lbl)
        dspl.addLayout(lp_row)

        tone_row = QHBoxLayout()
        self.warmth_chk = QCheckBox("Warmth / De-emph")
        self.warmth_chk.setChecked(True)
        self.agc_chk = QCheckBox("Local AGC")
        self.agc_chk.setChecked(True)
        tone_row.addWidget(self.warmth_chk)
        tone_row.addWidget(self.agc_chk)
        dspl.addLayout(tone_row)

        pv.addWidget(self.dsp_sec)

        # --- 3. Waterfall Controls ---
        self.wf_sec = _CollapsibleSection("Waterfall & Display", expanded=True, spacing=5)
        wfl = self.wf_sec.body_layout

        min_row = QHBoxLayout()
        min_row.addWidget(QLabel("Min dB:"))
        self.wf_min_slider = QSlider(Qt.Horizontal)
        self.wf_min_slider.setRange(-130, 0)
        self.wf_min_slider.setValue(-88)
        self.wf_min_lbl = QLabel("-88")
        self.wf_min_lbl.setFixedWidth(34)
        min_row.addWidget(self.wf_min_slider, 1)
        min_row.addWidget(self.wf_min_lbl)
        wfl.addLayout(min_row)

        max_row = QHBoxLayout()
        max_row.addWidget(QLabel("Max dB:"))
        self.wf_max_slider = QSlider(Qt.Horizontal)
        self.wf_max_slider.setRange(-110, 20)
        self.wf_max_slider.setValue(-20)
        self.wf_max_lbl = QLabel("-20")
        self.wf_max_lbl.setFixedWidth(34)
        max_row.addWidget(self.wf_max_slider, 1)
        max_row.addWidget(self.wf_max_lbl)
        wfl.addLayout(max_row)

        gamma_row = QHBoxLayout()
        gamma_row.addWidget(QLabel("Contrast:"))
        self.wf_gamma_slider = QSlider(Qt.Horizontal)
        self.wf_gamma_slider.setRange(50, 250)  # 0.50 .. 2.50 gamma
        self.wf_gamma_slider.setValue(135)
        self.wf_gamma_lbl = QLabel("1.35")
        self.wf_gamma_lbl.setFixedWidth(34)
        gamma_row.addWidget(self.wf_gamma_slider, 1)
        gamma_row.addWidget(self.wf_gamma_lbl)
        wfl.addLayout(gamma_row)

        smooth_row = QHBoxLayout()
        smooth_row.addWidget(QLabel("Smooth:"))
        self.wf_smooth_slider = QSlider(Qt.Horizontal)
        self.wf_smooth_slider.setRange(0, 85)  # 0% .. 85% asymmetric attack/decay
        self.wf_smooth_slider.setValue(35)
        self.wf_smooth_lbl = QLabel("35%")
        self.wf_smooth_lbl.setFixedWidth(34)
        smooth_row.addWidget(self.wf_smooth_slider, 1)
        smooth_row.addWidget(self.wf_smooth_lbl)
        wfl.addLayout(smooth_row)

        wf_btns = QHBoxLayout()
        self.wf_auto_btn = QPushButton("Auto Levels")
        self.zoom_reset_btn = QPushButton("Reset Zoom")
        wf_btns.addWidget(self.wf_auto_btn)
        wf_btns.addWidget(self.zoom_reset_btn)
        wfl.addLayout(wf_btns)

        cmap_row = QHBoxLayout()
        cmap_row.addWidget(QLabel("Theme:"))
        self.cmap_combo = QComboBox()
        self.cmap_combo.setItemDelegate(_HighlightComboDelegate(self.cmap_combo))
        for name in COLORMAPS:
            self.cmap_combo.addItem(name)
        cmap_row.addWidget(self.cmap_combo, 1)
        wfl.addLayout(cmap_row)

        disp_row = QHBoxLayout()
        self.spec_chk = QCheckBox("Spectrum")
        self.spec_chk.setChecked(True)
        self.peak_chk = QCheckBox("Peak Hold")
        self.peak_chk.setChecked(True)
        self.bm_chk = QCheckBox("Bookmarks")
        self.bm_chk.setChecked(True)
        disp_row.addWidget(self.spec_chk)
        disp_row.addWidget(self.peak_chk)
        disp_row.addWidget(self.bm_chk)
        wfl.addLayout(disp_row)

        pv.addWidget(self.wf_sec)
        pv.addStretch()

        scroll.setWidget(panel)
        main_split.addWidget(scroll)
        main_split.setStretchFactor(0, 1)
        main_split.setStretchFactor(1, 0)
        main_split.setCollapsible(1, False)
        sidebar_w = max(365, min(480, int(self._cfg.get("sidebar_width", 390))))
        main_split.setSizes([max(600, self.width() - sidebar_w), sidebar_w])
        root.addWidget(main_split, 1)
        QTimer.singleShot(0, self._apply_sidebar_width)

        # === Bottom Status Bar ===
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.st_cursor = QLabel("Cursor: —")
        self.st_audio = QLabel("Audio: 0 ms | Underruns: 0")
        self.st_net = QLabel("Net: 0 kbps")
        self.st_srv = QLabel("Server CPU: —")
        for lbl in (self.st_cursor, self.st_audio, self.st_net, self.st_srv):
            lbl.setStyleSheet("padding: 0 10px; font-family: Consolas; font-size: 8.5pt; color: #cbd5e1;")
            sb.addPermanentWidget(lbl)

    def _apply_sidebar_width(self) -> None:
        if not hasattr(self, "main_split"):
            return
        sidebar_w = max(365, min(480, int(self._cfg.get("sidebar_width", 390))))
        total_w = max(900, self.main_split.width())
        self.main_split.setSizes([max(400, total_w - sidebar_w), sidebar_w])

    def _wire_signals(self) -> None:
        # Connection bar
        self.connect_btn.clicked.connect(self._on_connect_clicked)
        self.url_edit.returnPressed.connect(self._on_connect_clicked)
        self.key_edit.textChanged.connect(self.client.set_magic_key)
        self.web_settings_btn.clicked.connect(self._open_web_settings)
        self.ft8_toggle_btn.toggled.connect(self._on_ft8_panel_toggled)
        self.map_btn.clicked.connect(self._open_web_map)
        self.cw_toggle_btn.toggled.connect(self._on_cw_panel_toggled)
        self.digi_toggle_btn.toggled.connect(self._on_digi_panel_toggled)
        self.log_toggle_btn.toggled.connect(self.log_box.setVisible)

        # Local Digital Modes controls
        self.digi_panel.tune_requested.connect(self._on_digi_tune_requested)
        self.digi_panel.active_changed.connect(self._on_digi_active_changed)
        self.digi_panel.log_message.connect(lambda m: self._append_log(m, False))

        # FT8 / WSJT-X controls
        self.client.secondary_demod_received.connect(self._on_secondary_demod)
        self.ft8_enable_chk.toggled.connect(self._on_ft8_enabled_toggled)
        self.ft8_mode_combo.currentIndexChanged.connect(self._on_ft8_mode_changed)
        self.ft8_clear_btn.clicked.connect(self._clear_ft8_table)
        self.ft8_cq_only_chk.toggled.connect(self._filter_ft8_rows)

        # CW Decoder controls
        self.cw_text_signal.connect(self._on_cw_text_received)
        self.cw_enable_chk.toggled.connect(self._on_cw_enabled_toggled)
        self.cw_reset_wpm_btn.clicked.connect(lambda: self.dsp.cw.reset_wpm(20.0))
        self.cw_auto_pitch_chk.toggled.connect(self._on_cw_auto_pitch_toggled)
        self.cw_pitch_slider.valueChanged.connect(self._on_cw_pitch_changed)
        self.cw_sq_slider.valueChanged.connect(self._on_cw_sq_changed)
        self.cw_clear_btn.clicked.connect(self.cw_text.clear)
        self.cw_copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.cw_text.toPlainText()))

        # WebSocket client signals
        self.client.connected_changed.connect(self._on_connected_changed)
        self.client.receiver_details.connect(self._on_receiver_details)
        self.client.config_received.connect(self._on_config_received)
        self.client.profiles_received.connect(self._on_profiles_received)
        self.client.modes_received.connect(self._on_modes_received)
        self.client.metadata_received.connect(self._on_metadata_received)
        self.client.bookmarks_received.connect(self.waterfall.set_bookmarks)
        self.client.smeter_received.connect(self._on_smeter)
        self.client.cpu_received.connect(self._on_cpu)
        self.client.temp_received.connect(self._on_temp)
        self.client.clients_received.connect(self._on_clients)
        self.client.fft_received.connect(self._on_fft_received)
        self.client.log_message.connect(self._append_log)
        self.client.anti_ban_notice.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.client.net_kbps.connect(self._on_net_kbps)

        # Waterfall signals
        self.waterfall.frequency_selected.connect(self._tune_to_frequency)
        self.waterfall.passband_changed.connect(self._on_passband_dragged)
        self.waterfall.bookmark_clicked.connect(self._on_bookmark_clicked)
        self.waterfall.step_requested.connect(self._step_frequency)
        self.waterfall.sidestep_requested.connect(self._sidestep_center)
        self.waterfall.scan_requested.connect(self._start_snr_scan)
        self.waterfall.scan_speed_boost_requested.connect(self._boost_snr_scan_speed)
        self.waterfall.scan_cancel_requested.connect(lambda: self._stop_snr_scan("Scan stopped"))
        self.waterfall.cursor_freq_changed.connect(
            lambda f: self.st_cursor.setText(f"Cursor: {f / 1e6:.4f} MHz")
        )

        # Receiver controls
        self.freq_edit.returnPressed.connect(self._on_freq_entered)
        self.step_dn_btn.clicked.connect(lambda: self._step_frequency(-1))
        self.step_up_btn.clicked.connect(lambda: self._step_frequency(1))
        self.step_dn_btn.customContextMenuRequested.connect(lambda _: self._sidestep_center(-1))
        self.step_up_btn.customContextMenuRequested.connect(lambda _: self._sidestep_center(1))
        self.scan_dn_btn.clicked.connect(lambda checked: self._on_scan_btn_clicked(-1, checked))
        self.scan_up_btn.clicked.connect(lambda checked: self._on_scan_btn_clicked(1, checked))
        self.scan_snr_slider.valueChanged.connect(lambda v: self.scan_snr_lbl.setText(f"{v} dB"))

        self.profile_combo.currentIndexChanged.connect(self._on_profile_selected)
        self.dv_combo.currentIndexChanged.connect(self._on_dv_mode_selected)
        self.step_combo.currentIndexChanged.connect(self._on_step_changed)
        self.rec_btn.toggled.connect(self._on_rec_toggled)

        self.mute_btn.toggled.connect(self._on_mute_toggled)
        self.vol_slider.valueChanged.connect(self._on_volume_changed)
        self.sq_slider.valueChanged.connect(self._on_squelch_changed)
        self.srv_nr_chk.toggled.connect(self._on_server_nr_toggled)

        # PC Audio DSP controls
        self.dev_combo.currentIndexChanged.connect(self._on_audio_device_changed)
        self.buf_slider.valueChanged.connect(self._on_buffer_changed)
        self.pc_nr_chk.toggled.connect(lambda v: self.dsp.update_params(nr_enabled=v))
        self.nr_freeze_btn.toggled.connect(lambda v: self.dsp.update_params(nr_freeze=v))
        self.nr_reset_btn.clicked.connect(self.dsp.reset_noise_profile)
        self.nr_str_slider.valueChanged.connect(self._on_nr_str_changed)
        self.nr_floor_slider.valueChanged.connect(self._on_nr_floor_changed)
        self.autonotch_chk.toggled.connect(lambda v: self.dsp.update_params(autonotch_enabled=v))
        self.nb_chk.toggled.connect(lambda v: self.dsp.update_params(nb_enabled=v))
        self.nb_slider.valueChanged.connect(self._on_nb_changed)
        self.bp_chk.toggled.connect(lambda v: self.dsp.update_params(bp_enabled=v))
        self.hp_slider.valueChanged.connect(self._on_hp_changed)
        self.lp_slider.valueChanged.connect(self._on_lp_changed)
        self.warmth_chk.toggled.connect(lambda v: self.dsp.update_params(warmth_enabled=v))
        self.agc_chk.toggled.connect(lambda v: self.dsp.update_params(agc_enabled=v))

        # Waterfall display controls
        self.wf_min_slider.valueChanged.connect(self._on_wf_levels_changed)
        self.wf_max_slider.valueChanged.connect(self._on_wf_levels_changed)
        self.wf_gamma_slider.valueChanged.connect(self._on_wf_gamma_changed)
        self.wf_smooth_slider.valueChanged.connect(self._on_wf_smooth_changed)
        self.wf_auto_btn.clicked.connect(self._on_wf_auto)
        self.zoom_reset_btn.clicked.connect(self.waterfall.reset_zoom)
        self.cmap_combo.currentTextChanged.connect(self.waterfall.set_colormap)
        self.spec_chk.toggled.connect(self.waterfall.set_show_spectrum)
        self.peak_chk.toggled.connect(self.waterfall.set_show_peak_hold)
        self.bm_chk.toggled.connect(self.waterfall.set_show_bookmarks)

    def _apply_saved_settings(self) -> None:
        cmap = self._cfg.get("colormap", "SDR# Classic")
        idx = self.cmap_combo.findText(cmap)
        if idx >= 0:
            self.cmap_combo.setCurrentIndex(idx)
        self.spec_chk.setChecked(self._cfg.get("show_spectrum", True))
        self.peak_chk.setChecked(self._cfg.get("show_peak_hold", True))
        self.bm_chk.setChecked(self._cfg.get("show_bookmarks", True))
        self.wf_min_slider.setValue(int(self._cfg.get("wf_min", -88)))
        self.wf_max_slider.setValue(int(self._cfg.get("wf_max", -20)))
        self.wf_gamma_slider.setValue(int(self._cfg.get("wf_gamma", 135)))
        self.wf_smooth_slider.setValue(int(self._cfg.get("wf_smooth", 35)))

        sec_cfg = self._cfg.get("sections_expanded", {})
        if isinstance(sec_cfg, dict):
            self.rx_sec.set_expanded(bool(sec_cfg.get("rx", True)))
            self.dsp_sec.set_expanded(bool(sec_cfg.get("dsp", True)))
            self.wf_sec.set_expanded(bool(sec_cfg.get("wf", True)))

        dev_name = self._cfg.get("audio_device_name", "")
        if dev_name:
            didx = self.dev_combo.findText(dev_name)
            if didx >= 0:
                self.dev_combo.setCurrentIndex(didx)

        dsp_cfg = self._cfg.get("dsp", {})
        if dsp_cfg:
            self.vol_slider.setValue(int(round(dsp_cfg.get("volume", 0.85) * 100)))
            self.buf_slider.setValue(int(dsp_cfg.get("target_buffer_ms", 650)))
            self.pc_nr_chk.setChecked(bool(dsp_cfg.get("nr_enabled", True)))
            self.nr_str_slider.setValue(int(round(dsp_cfg.get("nr_strength", 0.65) * 100)))
            self.nr_floor_slider.setValue(int(round(dsp_cfg.get("nr_floor_db", -18.0))))
            self.autonotch_chk.setChecked(bool(dsp_cfg.get("autonotch_enabled", True)))
            self.nb_chk.setChecked(bool(dsp_cfg.get("nb_enabled", False)))
            self.nb_slider.setValue(int(round(dsp_cfg.get("nb_threshold", 5.0) * 10)))
            self.bp_chk.setChecked(bool(dsp_cfg.get("bp_enabled", True)))
            self.hp_slider.setValue(int(round(dsp_cfg.get("hp_hz", 180.0))))
            self.lp_slider.setValue(int(round(dsp_cfg.get("lp_hz", 3600.0))))
            self.warmth_chk.setChecked(bool(dsp_cfg.get("warmth_enabled", True)))
            self.agc_chk.setChecked(bool(dsp_cfg.get("agc_enabled", True)))

        self.cw_auto_pitch_chk.setChecked(bool(self._cfg.get("cw_auto_pitch", True)))
        self.cw_pitch_slider.setValue(int(self._cfg.get("cw_pitch_hz", 780)))
        self.cw_sq_slider.setValue(int(self._cfg.get("cw_squelch_db", 45)))
        self.scan_snr_slider.setValue(int(self._cfg.get("scan_snr_db", 12)))

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Left), self, lambda: self._step_frequency(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, lambda: self._step_frequency(1))
        QShortcut(QKeySequence("Shift+Left"), self, lambda: self._sidestep_center(-1))
        QShortcut(QKeySequence("Shift+Right"), self, lambda: self._sidestep_center(1))
        QShortcut(QKeySequence("M"), self, lambda: self.mute_btn.toggle())
        QShortcut(QKeySequence("A"), self, self._on_wf_auto)
        QShortcut(QKeySequence(Qt.Key_Escape), self, lambda: self._stop_snr_scan("Scan stopped"))

    # ------------------------------------------------------------------
    # Connection & Server Handlers
    # ------------------------------------------------------------------
    def _on_connect_clicked(self) -> None:
        self.url_edit.clearFocus()
        self.key_edit.clearFocus()
        if self._connected:
            self.client.disconnect_from()
        else:
            self._dsp_started = False
            self._current_sdr_id = ""
            self._current_profile_id = ""
            self.dsp.clear_buffer()
            self.waterfall.clear_waterfall()
            self.client.connect_to(self.url_edit.text(), self.key_edit.text())

    def _on_connected_changed(self, connected: bool, url: str) -> None:
        self._connected = connected
        if connected:
            self.connect_btn.setText("Disconnect")
            self.rx_info_lbl.setText(f"Connected to {url}")
            self.rx_info_lbl.setStyleSheet("color: #4ade80; font-weight: 600;")
        else:
            self._stop_snr_scan()
            self._clear_rds()
            self._dsp_started = False
            self._current_sdr_id = ""
            self._current_profile_id = ""
            self.connect_btn.setText("Connect")
            self.rx_info_lbl.setText("Disconnected")
            self.rx_info_lbl.setStyleSheet("color: #f87171; font-weight: 600;")

    def _server_http_base(self) -> str:
        raw = self.url_edit.text().strip() or "http://192.168.1.100:8073"
        if raw.startswith("ws://"):
            raw = "http://" + raw[5:]
        elif raw.startswith("wss://"):
            raw = "https://" + raw[6:]
        elif not raw.startswith(("http://", "https://")):
            raw = "http://" + raw
        return raw.rstrip("/")

    def _open_web_settings(self) -> None:
        webbrowser.open(self._server_http_base() + "/settings")

    def _open_web_map(self) -> None:
        webbrowser.open(self._server_http_base() + "/map")

    def _on_receiver_details(self, details: dict) -> None:
        name = details.get("receiver_name", "OpenWebRX+")
        loc = details.get("receiver_location", "")
        locator = details.get("locator", "")
        text = f"{name} — {loc}" + (f" ({locator})" if locator else "")
        self.rx_info_lbl.setText(text)
        self.setWindowTitle(f"OpenWebRX+ Desktop | {name}")

    def _on_config_received(self, cfg: dict) -> None:
        profile_changed = False
        sdr_changed = False
        if "sdr_id" in cfg or "profile_id" in cfg:
            sdr_id = str(cfg.get("sdr_id") or "")
            prof_id = str(cfg.get("profile_id") or "")
            if sdr_id and prof_id:
                new_pid = f"{sdr_id}|{prof_id}"
                if sdr_id != self._current_sdr_id:
                    self._current_sdr_id = sdr_id
                    sdr_changed = True
                if new_pid != self._current_profile_id:
                    self._current_profile_id = new_pid
                    profile_changed = True
                    self._sync_profile_combo()

        # Ignore intermediate teardown config packets sent by OpenWebRX+ while switching SDRs
        if "profile_id" in cfg and cfg.get("profile_id") is None:
            return
        if "center_freq" in cfg and cfg.get("center_freq") is None and cfg.get("samp_rate") is None:
            return

        if "allow_center_freq_changes" in cfg and cfg["allow_center_freq_changes"] is not None:
            self._allow_center_freq_changes = bool(cfg["allow_center_freq_changes"])

        if cfg.get("center_freq") is not None:
            new_cf = int(cfg["center_freq"])
            if self._scan_active and self._scan_phase == "waiting_fft" and new_cf != self._center_freq:
                self._scan_cf_confirmed = True
                self._scan_fft_frames = 0
            self._center_freq = new_cf
        if cfg.get("samp_rate") is not None:
            self._bandwidth = int(cfg["samp_rate"])

        self.waterfall.set_rf_params(self._center_freq, self._bandwidth)
        if profile_changed:
            self._stop_snr_scan()
            self.waterfall.clear_waterfall()
            self.waterfall.reset_zoom()

        if "waterfall_levels" in cfg and isinstance(cfg["waterfall_levels"], dict):
            wl = cfg["waterfall_levels"]
            if wl.get("min") is not None and wl.get("max") is not None and not self._dsp_started:
                self.wf_min_slider.setValue(int(wl["min"]))
                self.wf_max_slider.setValue(int(wl["max"]))

        if cfg.get("tuning_step") is not None:
            st = int(cfg["tuning_step"])
            self._tuning_step = st
            idx = self.step_combo.findData(st)
            if idx >= 0:
                self.step_combo.setCurrentIndex(idx)

        if "receiver_gps" in cfg and isinstance(cfg["receiver_gps"], dict):
            lat = cfg["receiver_gps"].get("lat")
            lon = cfg["receiver_gps"].get("lon")
            if lat is not None and lon is not None:
                self._rx_gps = (float(lat), float(lon))

        if cfg.get("start_mod") is not None and (profile_changed or not self._dsp_started):
            m = str(cfg["start_mod"]).lower()
            if m in MODE_DEFAULTS and self._pending_ft8_freq is None and self._pending_digi_tune is None:
                self._mod = m
                self._low_cut, self._high_cut = MODE_DEFAULTS[m]

        if self._pending_ft8_freq is not None:
            target_f = self._pending_ft8_freq
            self._pending_ft8_freq = None
            half = self._bandwidth // 2
            off = target_f - self._center_freq
            if abs(off) <= half:
                self._offset_freq = off
            else:
                self._offset_freq = 0
                self.client.set_center_frequency(target_f)
            self._activate_wsjt_mode(self.ft8_mode_combo.currentData() or "ft8")
            return

        if self._pending_digi_tune is not None:
            target_f, d_mod, d_lo, d_hi = self._pending_digi_tune
            self._pending_digi_tune = None
            self._apply_digi_tune(target_f, d_mod, d_lo, d_hi)
            return

        if cfg.get("start_offset_freq") is not None and (profile_changed or not self._dsp_started):
            self._offset_freq = int(cfg["start_offset_freq"])
        else:
            # Clamp offset inside new bandwidth
            half = self._bandwidth // 2
            self._offset_freq = max(-half, min(half, self._offset_freq))

        self._update_tuning_ui()
        self._push_demod_to_server()

        # Always (re)start server DSP on initial connect or after switching SDR / profile
        if not self._dsp_started or sdr_changed or profile_changed:
            self._dsp_started = True
            self.client.start_dsp()

    def _on_profiles_received(self, profiles: list) -> None:
        self._updating_profiles = True
        try:
            self.profile_combo.clear()
            for p in profiles:
                self.profile_combo.addItem(p.get("name", ""), p.get("id", ""))
            self._sync_profile_combo()
        finally:
            self._updating_profiles = False

    def _sync_profile_combo(self) -> None:
        if not self._current_profile_id:
            return
        self._updating_profiles = True
        try:
            idx = self.profile_combo.findData(self._current_profile_id)
            if idx >= 0:
                self.profile_combo.setCurrentIndex(idx)
        finally:
            self._updating_profiles = False

    def _on_profile_selected(self, idx: int) -> None:
        if self._updating_profiles or idx < 0:
            return
        pid = self.profile_combo.itemData(idx)
        if pid and pid != self._current_profile_id:
            self.client.select_profile(pid)

    def _on_modes_received(self, modes: list) -> None:
        """Dynamically populate Digital Voice & Server Decoders from connected server's available modes."""
        self._server_modes.clear()
        dv_modes: list[tuple[str, str]] = []
        srv_digimodes: list[tuple[str, str]] = []

        for m in modes:
            if not isinstance(m, dict):
                continue
            mod_key = str(m.get("modulation", "")).strip().lower()
            name = str(m.get("name", mod_key.upper())).strip()
            mtype = str(m.get("type", "analog")).lower()
            if not mod_key:
                continue
            self._server_modes[mod_key] = m
            if mtype == "analog":
                if mod_key not in CORE_ANALOG_MODES:
                    dv_modes.append((mod_key, name))
            elif mtype == "digimode":
                if mod_key not in LOCAL_COVERED_MODES:
                    srv_digimodes.append((mod_key, name))

        self._updating_modes = True
        try:
            # Enable Binaural ISB button only if connected server supports raw I/Q streaming
            has_iq = "iq" in self._server_modes
            self.binaural_btn.setEnabled(has_iq)
            if not has_iq:
                self.binaural_btn.setToolTip("Binaural ISB requires an OpenWebRX+ server with 'iq' streaming support")
            else:
                self.binaural_btn.setToolTip(
                    "True Stereo Binaural reception (SDR#-style) from server 48 kHz I/Q stream:\n"
                    "• Routes Lower Sideband (LSB) to Left ear and Upper Sideband (USB) to Right ear\n"
                    "• Auto-locks AM carriers (Stereo Synchronous AM) to beat selective fading (QSB)\n"
                    "• On CW/SSB without a carrier, signals below center go Left and above center go Right"
                )

            # 1. Digital Voice & Broadcast dropdown (only modes available on this server)
            prev_dv = self.dv_combo.currentData()
            self.dv_combo.clear()
            self.dv_combo.addItem("— Analog —", "")
            for mk, name in dv_modes:
                self.dv_combo.addItem(name, mk)
            if prev_dv:
                idx = self.dv_combo.findData(prev_dv)
                if idx >= 0:
                    self.dv_combo.setCurrentIndex(idx)
            self.dv_row_widget.setVisible(len(dv_modes) > 0)

            # 2. Server Decoders dropdown (only available server-side decoders, WSJT-X first)
            prev_srv = self.ft8_mode_combo.currentData()
            self.ft8_mode_combo.clear()
            wsjt_order = ["ft8", "ft4", "wspr", "jt65", "jt9", "fst4", "fst4w", "q65", "js8", "msk144"]
            srv_digimodes.sort(
                key=lambda item: (0, wsjt_order.index(item[0])) if item[0] in wsjt_order else (1, item[1].lower())
            )
            for mk, name in srv_digimodes:
                self.ft8_mode_combo.addItem(name, mk)
            if prev_srv:
                idx = self.ft8_mode_combo.findData(prev_srv)
                if idx >= 0:
                    self.ft8_mode_combo.setCurrentIndex(idx)
            self.ft8_toggle_btn.setEnabled(len(srv_digimodes) > 0)
            self.mode_buttons["ft8"].setEnabled("ft8" in self._server_modes or len(srv_digimodes) > 0)
        finally:
            self._updating_modes = False

        self._append_log(
            f"Server modes: {len(dv_modes)} digital voice/broadcast, {len(srv_digimodes)} server decoders",
            False,
        )

    def _on_dv_mode_selected(self, idx: int) -> None:
        if self._updating_modes or idx < 0:
            return
        dv_key = str(self.dv_combo.itemData(idx) or "")
        if not dv_key:
            # Back to analog if user picks "— Analog —"
            if self._mod not in CORE_ANALOG_MODES:
                self._select_mode("nfm")
            return

        # Close mutually exclusive decoder panels
        if self.cw_toggle_btn.isChecked():
            self.cw_toggle_btn.setChecked(False)
        if self.digi_toggle_btn.isChecked():
            self.digi_toggle_btn.setChecked(False)
        if self.ft8_toggle_btn.isChecked():
            self.ft8_toggle_btn.setChecked(False)

        self._secondary_mod = False
        self._mod = dv_key
        info = self._server_modes.get(dv_key, {})
        bp = info.get("bandpass")
        if isinstance(bp, dict) and "low_cut" in bp and "high_cut" in bp:
            self._low_cut = int(bp["low_cut"])
            self._high_cut = int(bp["high_cut"])
        else:
            self._low_cut, self._high_cut = (-6250, 6250)

        if info.get("squelch") is False:
            self._squelch = -150
            self.sq_slider.blockSignals(True)
            self.sq_slider.setValue(-150)
            self.sq_lbl.setText("OFF")
            self.sq_slider.blockSignals(False)

        self.meta_lbl.setText(f"{info.get('name', dv_key.upper())}: waiting for signal...")
        self.meta_lbl.setVisible(True)
        self._update_tuning_ui()
        self._push_demod_to_server()

    def _clear_rds(self) -> None:
        self._rds_clear_timer.stop()
        self._rds_data.clear()
        self._rds_last_freq = 0
        self.waterfall.set_rds_info("", "", "")

    def _handle_rds_metadata(self, meta: dict) -> None:
        """Accumulate OpenWebRX+ redsea RDS metadata and display it in the waterfall top ribbon."""
        if "pi" in meta and meta.get("pi") != self._rds_data.get("pi"):
            self._rds_data.clear()
        self._rds_data.update(meta)
        self._rds_last_freq = self._center_freq + self._offset_freq
        self._rds_clear_timer.start(12000)

        d = self._rds_data
        rt_plus = d.get("radiotext_plus") if isinstance(d.get("radiotext_plus"), dict) else None
        tags: dict[str, str] = {}
        if rt_plus and isinstance(rt_plus.get("tags"), list):
            for t in rt_plus["tags"]:
                if isinstance(t, dict) and t.get("content-type") and t.get("data"):
                    tags[str(t["content-type"])] = str(t["data"]).strip()

        station = (
            tags.get("stationname.long")
            or str(d.get("ps") or "").strip()
            or str(d.get("partial_ps") or "").strip()
            or tags.get("stationname.short")
            or str(d.get("callsign") or d.get("callsign_uncertain") or "").strip()
        )

        # Prefer structured RT+ artist/title or programme info, fall back cleanly to RadioText
        rt_parts: list[str] = []
        if "item.artist" in tags and "item.title" in tags:
            rt_parts.append(f"{tags['item.artist']} - {tags['item.title']}")
        else:
            for k, v in tags.items():
                if k.startswith("item.") and v:
                    rt_parts.append(v)
        if tags.get("programme.now"):
            rt_parts.append(tags["programme.now"])
        if tags.get("info.news"):
            rt_parts.append(tags["info.news"])
        raw_rt = str(d.get("radiotext") or d.get("partial_radiotext") or "").strip()
        if raw_rt and raw_rt not in rt_parts:
            if not rt_parts:
                rt_parts.append(raw_rt)
        radiotext = "  |  ".join(p for p in rt_parts if p)

        extra_parts: list[str] = []
        pty = str(d.get("prog_type") or "").strip()
        if pty and pty.lower() not in ("none", "no pty", "undefined"):
            extra_parts.append(pty)
        if d.get("ta"):
            extra_parts.append("TA")
        elif d.get("tp"):
            extra_parts.append("TP")
        pi = str(d.get("pi") or "").strip()
        if pi:
            pi_clean = pi[2:] if pi.lower().startswith("0x") else pi
            extra_parts.append(f"PI:{pi_clean.upper()}")
        clk = str(d.get("clock_time") or "").strip()
        if len(clk) >= 16 and "T" in clk:
            extra_parts.append(clk[11:16])

        self.waterfall.set_rds_info(station, radiotext, "  •  ".join(extra_parts))

    def _on_metadata_received(self, meta: dict) -> None:
        """Render live RDS (WFM top ribbon) or Digital Voice / DRM / DAB metadata from OpenWebRX+."""
        if not meta:
            return
        mode_str = str(meta.get("mode", "")).upper()
        if mode_str == "RDS" or (
            self._mod in ("wfm", "bcfm")
            and any(k in meta for k in ("ps", "partial_ps", "pi", "radiotext", "radiotext_plus", "prog_type"))
        ):
            self._handle_rds_metadata(meta)
            return

        proto = str(meta.get("protocol", self._mod)).upper()
        parts: list[str] = [proto]

        if meta.get("sync"):
            parts.append(f"[{meta['sync']}]")
        if meta.get("slot") is not None:
            parts.append(f"TS{meta['slot']}")
        if meta.get("cc") is not None:
            parts.append(f"CC{meta['cc']}")

        src = meta.get("callsign") or meta.get("ourcall") or meta.get("source")
        dst = meta.get("target") or meta.get("yourcall")
        if src and dst:
            parts.append(f"{src} → {dst}")
        elif src:
            parts.append(str(src))
        if meta.get("name"):
            parts.append(f"({meta['name']})")
        if meta.get("service"):
            parts.append(str(meta["service"]))
        if meta.get("text"):
            parts.append(str(meta["text"])[:60])
        if meta.get("snr") is not None:
            try:
                parts.append(f"SNR {float(meta['snr']):.1f} dB")
            except (TypeError, ValueError):
                pass
        if meta.get("lat") is not None and meta.get("lon") is not None:
            try:
                parts.append(f"GPS {float(meta['lat']):.3f},{float(meta['lon']):.3f}")
            except (TypeError, ValueError):
                pass

        self.meta_lbl.setText(" | ".join(parts))
        self.meta_lbl.setVisible(True)

    # ------------------------------------------------------------------
    # Tuning & Demodulation
    # ------------------------------------------------------------------
    def _format_pb_label(self, low_cut: int, high_cut: int) -> str:
        if self._mod in ("wfm", "bcfm"):
            return "BW: WFM"
        if self._mod in ("am", "sam", "nfm", "iq"):
            if abs(low_cut + high_cut) <= 50:
                return f"Filter: ±{abs(high_cut) / 1000.0:.1f} kHz"
            return f"Filter: {low_cut / 1000.0:+.1f}/{high_cut / 1000.0:+.1f}k"
        bw_khz = abs(high_cut - low_cut) / 1000.0
        return f"BW: {bw_khz:.1f} kHz"

    def _update_tuning_ui(self) -> None:
        tuned = self._center_freq + self._offset_freq
        if not self.freq_edit.hasFocus():
            self.freq_edit.setText(f"{tuned / 1e6:.6f}")

        for mk, btn in self.mode_buttons.items():
            btn.blockSignals(True)
            if mk == "ft8":
                btn.setChecked(bool(self._secondary_mod))
            else:
                btn.setChecked(mk == self._mod and not self._secondary_mod)
            btn.blockSignals(False)

        is_binaural = (self._mod == "iq") and not self._secondary_mod
        self.binaural_btn.blockSignals(True)
        self.binaural_btn.setChecked(is_binaural)
        self.binaural_btn.blockSignals(False)

        is_dv = self._mod not in CORE_ANALOG_MODES
        if hasattr(self, "dv_combo"):
            self._updating_modes = True
            try:
                if is_dv:
                    idx = self.dv_combo.findData(self._mod)
                    if idx >= 0:
                        self.dv_combo.setCurrentIndex(idx)
                else:
                    self.dv_combo.setCurrentIndex(0)
            finally:
                self._updating_modes = False
            self.meta_lbl.setVisible(is_dv)
            if is_dv and not self.meta_lbl.text():
                self.meta_lbl.setText(f"{self._mod.upper()}: waiting for signal...")

        is_wfm = self._mod in ("wfm", "bcfm")
        for btn in self.pb_preset_btns:
            btn.setVisible(not is_wfm)
        self.pb_lbl.setText(self._format_pb_label(self._low_cut, self._high_cut))
        self.waterfall.set_passband_locked(is_wfm)
        self.waterfall.set_rds_mode(is_wfm)
        if not is_wfm and self._rds_data:
            self._clear_rds()
        self.waterfall.set_demod(self._offset_freq, self._low_cut, self._high_cut)
        self.dsp.update_params(
            binaural_iq=is_binaural,
            cw_mode_active=(
                self._mod == "cw"
                or is_dv
                or self.cw_enable_chk.isChecked()
                or bool(self._secondary_mod)
                or self.digi_panel.is_any_enabled()
            ),
        )

    def _push_demod_to_server(self) -> None:
        self.client.set_dsp_params(
            low_cut=self._low_cut,
            high_cut=self._high_cut,
            offset_freq=self._offset_freq,
            mod=self._mod,
            secondary_mod=self._secondary_mod,
            squelch_level=self._squelch,
            nr_enabled=self.srv_nr_chk.isChecked(),
        )

    def _tune_to_frequency(self, freq_hz: int) -> None:
        if self._rds_data and abs(int(freq_hz) - self._rds_last_freq) >= 35_000:
            self._clear_rds()
        if self._mod == "iq":
            self.dsp.reset_binaural()
        half = self._bandwidth // 2
        offset = int(freq_hz - self._center_freq)
        if abs(offset) <= half:
            self._offset_freq = offset
            self._update_tuning_ui()
            self.client.set_dsp_params(offset_freq=self._offset_freq)
        else:
            # Outside current window -> move center frequency (requires allow_center_freq_changes)
            self._center_freq = int(freq_hz)
            self._offset_freq = 0
            self.client.set_center_frequency(self._center_freq)
            self._update_tuning_ui()
            self.client.set_dsp_params(offset_freq=0)

    def _on_freq_entered(self) -> None:
        self._stop_snr_scan()
        raw = self.freq_edit.text().strip().replace(",", ".").lower()
        try:
            if raw.endswith("mhz"):
                freq = int(round(float(raw[:-3]) * 1e6))
            elif raw.endswith("khz"):
                freq = int(round(float(raw[:-3]) * 1e3))
            elif raw.endswith("hz"):
                freq = int(round(float(raw[:-2])))
            else:
                val = float(raw)
                if val < 3000.0:
                    freq = int(round(val * 1e6))  # MHz
                elif val < 100000.0:
                    freq = int(round(val * 1e3))  # kHz
                else:
                    freq = int(round(val))  # Hz
        except ValueError:
            self._update_tuning_ui()
            return
        self.freq_edit.clearFocus()
        self._tune_to_frequency(max(0, freq))

    def _step_frequency(self, direction: int) -> None:
        d = 1 if direction > 0 else -1
        tuned = self._center_freq + self._offset_freq
        step = max(1, self._tuning_step)
        # Preserve the 6.25 kHz PMR446 channel raster when stepping by 12.5 kHz (CH1..CH16)
        if step == 12500 and 446000000 <= tuned <= 446200000 and (tuned % 12500) == 6250:
            nxt = tuned + d * 12500
        elif d > 0:
            nxt = (math.floor(tuned / step) + 1) * step
        else:
            nxt = (math.ceil(tuned / step) - 1) * step
        nxt = max(0, int(nxt))

        bw = max(10_000, self._bandwidth)
        edge_lo = self._center_freq - int(bw * 0.492)
        edge_hi = self._center_freq + int(bw * 0.492)

        # Page-turn only when fine tuning actually crosses the very RF band edge (~0.8% margin).
        # Shift by 85% of bandwidth (15% overlap) so edge signals land comfortably inside the
        # new page with room to fine-tune both ways without ping-ponging.
        if (d > 0 and nxt > edge_hi) or (d < 0 and nxt < edge_lo):
            if self._allow_center_freq_changes:
                new_cf = int(round((self._center_freq + d * int(bw * 0.85)) / 1000.0) * 1000)
                new_cf = max(100_000, new_cf)
                half = bw // 2
                new_off = max(-half, min(half, int(nxt - new_cf)))
                if self._mod == "iq":
                    self.dsp.reset_binaural()
                self._center_freq = new_cf
                self._offset_freq = new_off
                self.waterfall.set_rf_params(self._center_freq, self._bandwidth)
                self._update_tuning_ui()
                self.waterfall.ensure_freq_visible(self._center_freq + self._offset_freq, scan_dir=d)
                self.client.set_center_frequency(self._center_freq)
                self.client.set_dsp_params(offset_freq=self._offset_freq)
                return
            half = bw // 2
            nxt = max(self._center_freq - half, min(self._center_freq + half, nxt))

        self._tune_to_frequency(nxt)
        self.waterfall.ensure_freq_visible(nxt, scan_dir=d)

    def _sidestep_center(self, direction: int) -> None:
        self._stop_snr_scan()
        new_cf = max(0, int(self._center_freq + direction * (self._bandwidth // 4)))
        self.client.set_center_frequency(new_cf)

    # ------------------------------------------------------------------
    # SNR Auto-Scanner (5 rapid scrolls or Scan buttons)
    # ------------------------------------------------------------------
    def _on_fft_received(self, fft_db) -> None:
        self.waterfall.push_fft(fft_db)
        if self._scan_active and self._scan_phase == "waiting_fft" and self._scan_cf_confirmed:
            self._scan_fft_frames += 1

    def _on_scan_btn_clicked(self, direction: int, checked: bool) -> None:
        if checked:
            self._start_snr_scan(direction)
        else:
            self._stop_snr_scan("Scan stopped")

    def _sync_scan_buttons(self) -> None:
        self.scan_dn_btn.blockSignals(True)
        self.scan_up_btn.blockSignals(True)
        self.scan_dn_btn.setChecked(self._scan_active and self._scan_dir < 0)
        self.scan_up_btn.setChecked(self._scan_active and self._scan_dir > 0)
        self.scan_dn_btn.blockSignals(False)
        self.scan_up_btn.blockSignals(False)

    def _start_snr_scan(self, direction: int) -> None:
        if not self._connected or direction == 0:
            self._sync_scan_buttons()
            return
        d = 1 if direction > 0 else -1
        tuned = self._center_freq + self._offset_freq
        self._scan_active = True
        self._scan_dir = d
        self._scan_phase = "sweeping"
        self._scan_cursor_freq = tuned
        self._scan_hops = 0
        self._scan_ticks = 0
        self._scan_fft_frames = 0
        self._scan_cf_confirmed = False
        self._scan_max_freq = 30_000_000 if tuned <= 30_000_000 else 1_750_000_000
        self._scan_speed_idx = 0
        sps = self._scan_speeds[0]
        self._scan_timer.setInterval(max(40, int(round(1000.0 / sps))))

        # Evaluate next signal above SNR threshold in the current FFT window
        skip_hz = max(abs(self._low_cut), abs(self._high_cut), 5500)
        snap_1k = self._mod in ("am", "sam", "iq")
        self._scan_hit_target = self.waterfall.find_next_snr_signal(
            from_freq=tuned,
            direction=d,
            snr_threshold_db=float(self.scan_snr_slider.value()),
            skip_hz=skip_hz,
            snap_1khz=snap_1k,
        )
        self._sync_scan_buttons()
        self.waterfall.set_scan_state(True, d, self._scan_cursor_freq, speed_sps=sps)
        arrow = "▲ UP" if d > 0 else "▼ DOWN"
        self.statusBar().showMessage(
            f"SNR Scan {arrow} ({sps} steps/s | SNR ≥ {self.scan_snr_slider.value()} dB) — opposite scroll / click / Esc to stop"
        )
        self._scan_timer.start()

    def _boost_snr_scan_speed(self) -> None:
        if not self._scan_active:
            return
        if self._scan_speed_idx + 1 >= len(self._scan_speeds):
            return
        self._scan_speed_idx += 1
        sps = self._scan_speeds[self._scan_speed_idx]
        self._scan_timer.setInterval(max(40, int(round(1000.0 / sps))))
        self.waterfall.set_scan_state(True, self._scan_dir, self._scan_cursor_freq, speed_sps=sps)
        arrow = "▲ UP" if self._scan_dir > 0 else "▼ DOWN"
        self.statusBar().showMessage(
            f"SNR Scan {arrow} BOOST → {sps} steps/s (SNR ≥ {self.scan_snr_slider.value()} dB)"
        )

    def _stop_snr_scan(self, status_msg: str = "") -> None:
        was_active = self._scan_active
        self._scan_active = False
        self._scan_dir = 0
        self._scan_phase = "idle"
        self._scan_hit_target = None
        self._scan_timer.stop()
        self._sync_scan_buttons()
        self.waterfall.set_scan_state(False)
        if was_active:
            self._update_tuning_ui()
            if status_msg:
                self.statusBar().showMessage(status_msg, 5000)

    def _lock_scan_hit(self, hit_freq: int, peak_snr: float) -> None:
        """Stop scanner and tune directly to hit_freq without shifting center_freq."""
        self._stop_snr_scan()
        self._tune_to_frequency(hit_freq)
        self.waterfall.ensure_freq_visible(hit_freq)

        msg = f"SNR Scan locked: {hit_freq / 1e6:.4f} MHz (SNR +{peak_snr:.1f} dB)"
        self.statusBar().showMessage(msg, 6000)
        self._append_log(msg, False)

    def _on_scan_tick(self) -> None:
        if not self._scan_active or not self._connected:
            self._stop_snr_scan()
            return

        d = self._scan_dir
        bw = max(10_000, self._bandwidth)
        step_hz = max(100, int(self._tuning_step))
        edge_lo = self._center_freq - int(bw * 0.49)
        edge_hi = self._center_freq + int(bw * 0.49)
        entry_lo = self._center_freq - int(bw * 0.48)
        entry_hi = self._center_freq + int(bw * 0.48)

        if self._scan_phase == "waiting_fft":
            now = time.monotonic()
            # Wait for confirmed center_freq + 4 fresh FFT frames (or timeout fallback)
            if (self._scan_cf_confirmed and self._scan_fft_frames >= 4) or now >= self._scan_wait_deadline:
                if d > 0:
                    start_edge = int(math.ceil(entry_lo / step_hz) * step_hz)
                else:
                    start_edge = int(math.floor(entry_hi / step_hz) * step_hz)
                self._scan_cursor_freq = start_edge
                self._offset_freq = int(start_edge - self._center_freq)
                self._scan_phase = "sweeping"
                snap_1k = self._mod in ("am", "sam", "iq")
                self._scan_hit_target = self.waterfall.find_next_snr_signal(
                    from_freq=start_edge - d * 2500,
                    direction=d,
                    snr_threshold_db=float(self.scan_snr_slider.value()),
                    skip_hz=2000,
                    snap_1khz=snap_1k,
                )
                self.waterfall.set_demod(self._offset_freq, self._low_cut, self._high_cut)
                self.client.set_dsp_params(offset_freq=self._offset_freq)
                if not self.freq_edit.hasFocus():
                    self.freq_edit.setText(f"{start_edge / 1e6:.6f}")
                self.waterfall.ensure_freq_visible(start_edge, scan_dir=d)
                self.waterfall.set_scan_state(True, d, self._scan_cursor_freq)
            return

        # Phase: sweeping smoothly at 10 frequency steps per second (readable by human eye!)
        self._scan_ticks += 1
        next_freq = self._scan_cursor_freq + d * step_hz

        # Periodically refresh FFT peak search while sweeping (catches newly appearing SSB/CW transmissions)
        if self._scan_hit_target is None and (self._scan_ticks % 5) == 0:
            snap_1k = self._mod in ("am", "sam", "iq")
            self._scan_hit_target = self.waterfall.find_next_snr_signal(
                from_freq=self._scan_cursor_freq,
                direction=d,
                snr_threshold_db=float(self.scan_snr_slider.value()),
                skip_hz=max(1500, step_hz),
                snap_1khz=snap_1k,
            )

        if self._scan_hit_target is not None:
            hit_freq, peak_snr = self._scan_hit_target
            if (d > 0 and next_freq >= hit_freq) or (d < 0 and next_freq <= hit_freq):
                self._lock_scan_hit(hit_freq, peak_snr)
                return

        # Reached edge of current page -> advance to next frequency page and resume from opposite side!
        if (d > 0 and next_freq >= edge_hi) or (d < 0 and next_freq <= edge_lo):
            if not self._allow_center_freq_changes:
                self._stop_snr_scan("SNR Scan reached band edge (server disallows center frequency changes)")
                return
            if self._scan_hops >= 30:
                self._stop_snr_scan("SNR Scan stopped after 30 empty pages")
                return

            # Advance by ~90% of bandwidth (small ~2% edge overlap so no station on the border is missed)
            new_cf = int(round((self._center_freq + d * int(bw * 0.90)) / 1000.0) * 1000)
            if new_cf < 100_000:
                self._stop_snr_scan("SNR Scan reached lower frequency limit (100 kHz)")
                return
            if new_cf > self._scan_max_freq:
                self._stop_snr_scan(f"SNR Scan reached upper frequency limit ({self._scan_max_freq / 1e6:.0f} MHz)")
                return

            self._scan_hops += 1
            self._scan_phase = "waiting_fft"
            self._scan_cf_confirmed = False
            self._scan_fft_frames = 0
            self._scan_hit_target = None
            self._scan_wait_deadline = time.monotonic() + 2.2
            # Position cursor & demod directly at the entry edge of the new page (left for UP, right for DOWN)
            entry_off = -int(bw * 0.48) if d > 0 else int(bw * 0.48)
            entry_freq = new_cf + entry_off
            self._offset_freq = entry_off
            self._scan_cursor_freq = entry_freq
            self.client.set_center_frequency(new_cf)
            self.client.set_dsp_params(offset_freq=entry_off)
            arrow = "▲" if d > 0 else "▼"
            self.statusBar().showMessage(
                f"SNR Scan {arrow} next page: {new_cf / 1e6:.3f} MHz (SNR ≥ {self.scan_snr_slider.value()} dB)..."
            )
            self.waterfall.set_scan_state(True, d, entry_freq)
            return

        self._scan_cursor_freq = next_freq
        self._offset_freq = int(next_freq - self._center_freq)
        self.waterfall.set_demod(self._offset_freq, self._low_cut, self._high_cut)
        self.client.set_dsp_params(offset_freq=self._offset_freq)
        if not self.freq_edit.hasFocus():
            self.freq_edit.setText(f"{next_freq / 1e6:.6f}")
        self.waterfall.ensure_freq_visible(next_freq, scan_dir=d)
        self.waterfall.set_scan_state(True, d, self._scan_cursor_freq)

    def _on_binaural_clicked(self, checked: bool) -> None:
        if checked:
            self._select_mode("iq")
        else:
            self._select_mode("sam")

    def _select_mode(self, mode_key: str) -> None:
        prev_mod = self._mod
        if mode_key == "ft8":
            if self.cw_toggle_btn.isChecked():
                self.cw_toggle_btn.setChecked(False)
                self.cw_enable_chk.setChecked(False)
            self.ft8_toggle_btn.setChecked(True)
            self._activate_wsjt_mode(self.ft8_mode_combo.currentData() or "ft8")
            return
        self._secondary_mod = False
        self.ft8_enable_chk.blockSignals(True)
        self.ft8_enable_chk.setChecked(False)
        self.ft8_enable_chk.blockSignals(False)
        if self.ft8_toggle_btn.isChecked():
            self.ft8_toggle_btn.setChecked(False)
        self._mod = mode_key
        if mode_key in MODE_DEFAULTS:
            self._low_cut, self._high_cut = MODE_DEFAULTS[mode_key]
        if mode_key == "cw":
            self.cw_toggle_btn.setChecked(True)
            self.cw_enable_chk.setChecked(True)
        elif mode_key in ("sam", "am", "nfm", "wfm", "iq"):
            if self.cw_toggle_btn.isChecked():
                self.cw_toggle_btn.setChecked(False)
            if self.cw_enable_chk.isChecked():
                self.cw_enable_chk.setChecked(False)
            if self.digi_toggle_btn.isChecked():
                self.digi_toggle_btn.setChecked(False)
        if (prev_mod == "iq") != (mode_key == "iq"):
            self.dsp.clear_buffer()
        self._update_tuning_ui()
        self._push_demod_to_server()

    def _apply_bw_preset(self, bw_hz: int) -> None:
        if self._mod == "usb":
            self._low_cut = 250
            self._high_cut = min(6000, 250 + bw_hz)
        elif self._mod == "lsb":
            self._high_cut = -250
            self._low_cut = max(-6000, -(250 + bw_hz))
        else:
            # Double-sideband (AM/SAM/FM): bw_hz is audio cutoff (±bw_hz)
            cut = min(6000, bw_hz)
            self._low_cut = -cut
            self._high_cut = cut
        self._update_tuning_ui()
        self.client.set_dsp_params(low_cut=self._low_cut, high_cut=self._high_cut)

    def _on_passband_dragged(self, low_cut: int, high_cut: int) -> None:
        self._low_cut = low_cut
        self._high_cut = high_cut
        self.pb_lbl.setText(self._format_pb_label(low_cut, high_cut))
        self.client.set_dsp_params(low_cut=low_cut, high_cut=high_cut)

    def _on_bookmark_clicked(self, bm: dict) -> None:
        freq = int(bm.get("frequency", 0))
        mod = str(bm.get("modulation", "")).lower()
        srv_info = self._server_modes.get(mod)
        if mod in WSJT_MODES or (srv_info and srv_info.get("type") == "digimode" and mod not in LOCAL_COVERED_MODES):
            self.ft8_toggle_btn.setChecked(True)
            idx = self.ft8_mode_combo.findData(mod)
            if idx >= 0:
                self.ft8_mode_combo.setCurrentIndex(idx)
            if freq > 0:
                self._tune_to_frequency(freq)
            self._activate_wsjt_mode(mod)
            self._append_log(f"Tuned {mod.upper()} bookmark: {bm.get('name', '')} ({freq / 1e3:.1f} kHz)", False)
            return

        if srv_info and srv_info.get("type") == "analog" and mod not in CORE_ANALOG_MODES:
            idx = self.dv_combo.findData(mod)
            if idx >= 0:
                self.dv_combo.setCurrentIndex(idx)
                if freq > 0:
                    self._tune_to_frequency(freq)
                self._append_log(f"Tuned {mod.upper()} bookmark: {bm.get('name', '')} ({freq / 1e3:.1f} kHz)", False)
                return

        if mod in MODE_DEFAULTS:
            self._secondary_mod = False
            self.ft8_enable_chk.blockSignals(True)
            self.ft8_enable_chk.setChecked(False)
            self.ft8_enable_chk.blockSignals(False)
            if self.ft8_toggle_btn.isChecked():
                self.ft8_toggle_btn.setChecked(False)
            # Prefer SAM or Binaural when clicking AM shortwave bookmarks if already active
            if mod == "am" and self._mod in ("sam", "iq"):
                pass
            else:
                self._mod = mod
                self._low_cut, self._high_cut = MODE_DEFAULTS[mod]
        if freq > 0:
            self._tune_to_frequency(freq)
        self._push_demod_to_server()
        self._append_log(f"Tuned bookmark: {bm.get('name', '')} ({freq / 1e3:.1f} kHz, {self._mod.upper()})", False)

    def _on_step_changed(self, idx: int) -> None:
        val = self.step_combo.itemData(idx)
        if val:
            self._tuning_step = int(val)

    # ------------------------------------------------------------------
    # Audio / DSP / Waterfall Controls
    # ------------------------------------------------------------------
    def _current_audio_device(self) -> Optional[int]:
        return self.dev_combo.currentData()

    def _on_audio_device_changed(self, idx: int) -> None:
        try:
            self.dsp.set_device(self.dev_combo.itemData(idx))
        except Exception as exc:
            self._append_log(f"Audio device error: {exc}", True)

    def _on_mute_toggled(self, muted: bool) -> None:
        self.mute_btn.setText("🔇" if muted else "🔊")
        self.dsp.update_params(muted=muted)

    def _on_volume_changed(self, val: int) -> None:
        self.vol_lbl.setText(f"{val}%")
        self.dsp.update_params(volume=val / 100.0)

    def _on_squelch_changed(self, val: int) -> None:
        self._squelch = val
        self.sq_lbl.setText("OFF" if val <= -150 else f"{val} dB")
        self.client.set_dsp_params(squelch_level=val)

    def _on_server_nr_toggled(self, enabled: bool) -> None:
        self.client.set_dsp_params(nr_enabled=enabled)

    def _on_buffer_changed(self, ms: int) -> None:
        self.buf_lbl.setText(f"{ms} ms")
        self.dsp.update_params(target_buffer_ms=ms)

    def _on_nr_str_changed(self, val: int) -> None:
        self.nr_str_lbl.setText(f"{val}%")
        self.dsp.update_params(nr_strength=val / 100.0)

    def _on_nr_floor_changed(self, val: int) -> None:
        self.nr_floor_lbl.setText(f"{val} dB")
        self.dsp.update_params(nr_floor_db=float(val))

    def _on_nb_changed(self, val: int) -> None:
        t = val / 10.0
        self.nb_lbl.setText(f"{t:.1f}")
        self.dsp.update_params(nb_threshold=t)

    def _on_hp_changed(self, val: int) -> None:
        self.hp_lbl.setText(f"{val} Hz")
        self.dsp.update_params(hp_hz=float(val))

    def _on_lp_changed(self, val: int) -> None:
        self.lp_lbl.setText(f"{val} Hz")
        self.dsp.update_params(lp_hz=float(val))

    def _on_wf_levels_changed(self) -> None:
        lo = self.wf_min_slider.value()
        hi = max(lo + 5, self.wf_max_slider.value())
        self.wf_min_lbl.setText(str(lo))
        self.wf_max_lbl.setText(str(hi))
        self.waterfall.set_levels(lo, hi)

    def _on_wf_gamma_changed(self, val: int) -> None:
        gamma = val / 100.0
        self.wf_gamma_lbl.setText(f"{gamma:.2f}")
        self.waterfall.set_gamma(gamma)

    def _on_wf_smooth_changed(self, val: int) -> None:
        self.wf_smooth_lbl.setText(f"{val}%")
        self.waterfall.set_smoothing(val / 100.0)

    def _on_wf_auto(self) -> None:
        lo, hi = self.waterfall.auto_level()
        self.wf_min_slider.blockSignals(True)
        self.wf_max_slider.blockSignals(True)
        self.wf_min_slider.setValue(int(round(lo)))
        self.wf_max_slider.setValue(int(round(hi)))
        self.wf_min_lbl.setText(str(int(round(lo))))
        self.wf_max_lbl.setText(str(int(round(hi))))
        self.wf_min_slider.blockSignals(False)
        self.wf_max_slider.blockSignals(False)

    def _on_rec_toggled(self, checked: bool) -> None:
        if checked:
            rec_dir = os.path.join(os.path.dirname(self._config_path), "recordings")
            tuned = self._center_freq + self._offset_freq
            path = self.dsp.start_recording(rec_dir, tuned, self._mod)
            self.rec_btn.setText("■ STOP REC")
            self._append_log(f"Recording started: {path}", False)
        else:
            path = self.dsp.stop_recording()
            self.rec_btn.setText("● REC WAV")
            if path:
                self._append_log(f"Recording saved: {path}", False)

    # ------------------------------------------------------------------
    # Telemetry & Logging
    # ------------------------------------------------------------------
    def _on_smeter(self, level: float) -> None:
        if level <= 0:
            dbm = -130.0
        else:
            dbm = 10.0 * math.log10(level) - 30.0  # OpenWebRX approximate calibration
        dbm = max(-130.0, min(-20.0, dbm))
        # Classic S-unit table (S9 = -73 dBm, 6 dB per S-unit)
        if dbm >= -73.0:
            over = int(round(dbm + 73.0))
            s_txt = f"S9+{over}" if over > 0 else "S9"
        else:
            s_val = max(0, min(9, int(round(9 + (dbm + 73.0) / 6.0))))
            s_txt = f"S{s_val}"
        self.smeter_lbl.setText(f"{s_txt} ({dbm:.0f} dB)")
        self.smeter_bar.setValue(int(dbm))

    def _on_cpu(self, val: float) -> None:
        self._server_cpu = val * 100.0 if val <= 1.0 else val
        self._update_srv_status()

    def _on_temp(self, val: float) -> None:
        self._server_temp = val
        self._update_srv_status()

    def _on_clients(self, val: int) -> None:
        self._server_clients = val
        self._update_srv_status()

    def _on_net_kbps(self, kbps: float) -> None:
        self._net_kbps = kbps
        self.st_net.setText(f"Net: {kbps:.1f} kbps")

    def _update_srv_status(self) -> None:
        self.st_srv.setText(
            f"Server CPU: {self._server_cpu:.0f}% / {self._server_temp:.0f}°C | Clients: {self._server_clients}"
        )

    def _refresh_telemetry(self) -> None:
        t = self.dsp.get_telemetry()
        pct = int(min(100, (t.buffer_ms / max(1.0, t.target_ms)) * 100.0))
        self.buf_fill_bar.setValue(pct)
        state = "buffering..." if t.rebuffering else f"AGC {t.agc_gain_db:+.1f} dB"
        self.buf_fill_bar.setFormat(f"Buffer: {t.buffer_ms:.0f} / {t.target_ms:.0f} ms ({state})")

        cwt = self.dsp.cw.get_telemetry()
        if self.digi_panel.is_any_enabled():
            self.notch_badge.setText("Digi bypass")
            self.notch_badge.setStyleSheet("color: #38bdf8; font-size: 8pt;")
        elif self._mod == "cw" or cwt.enabled:
            self.notch_badge.setText("CW bypass")
            self.notch_badge.setStyleSheet("color: #4ade80; font-size: 8pt;")
        elif t.notch_count > 0:
            self.notch_badge.setText(f"{t.notch_count} notched")
            self.notch_badge.setStyleSheet("color: #facc15; font-size: 8pt; font-weight: 600;")
        else:
            self.notch_badge.setText("0 tones")
            self.notch_badge.setStyleSheet("color: #94a3b8; font-size: 8pt;")

        self.st_audio.setText(
            f"Buf: {t.buffer_ms:.0f} ms | Underruns: {t.underruns} | In: {t.input_rate // 1000}k→48k"
        )

        # Refresh CW decoder live status
        if cwt.enabled:
            self.cw_wpm_lbl.setText(f"{cwt.wpm:.0f} WPM")
            self.cw_pitch_lbl.setText(f"{cwt.pitch_hz:.0f} Hz")
            self.cw_sym_lbl.setText(cwt.pending_symbols)
            if cwt.key_down:
                self.cw_led.setStyleSheet("color: #22c55e; font-size: 13pt; border: none;")
            else:
                self.cw_led.setStyleSheet("color: #334155; font-size: 13pt; border: none;")
        else:
            self.cw_led.setStyleSheet("color: #334155; font-size: 13pt; border: none;")
            self.cw_sym_lbl.setText("")

        # Refresh FT8/WSJT UTC cycle progress bar (hidden for non-timed server decoders)
        if self.ft8_panel.isVisible():
            srv_key = str(self._secondary_mod or self.ft8_mode_combo.currentData() or "ft8").lower()
            if srv_key in WSJT_MODES:
                self.ft8_cycle_bar.setVisible(True)
                cycle_s = WSJT_MODES[srv_key][2]
                now_s = datetime.now(timezone.utc).timestamp()
                pos = now_s % cycle_s
                self.ft8_cycle_bar.setRange(0, int(cycle_s * 10))
                self.ft8_cycle_bar.setValue(int(pos * 10))
                self.ft8_cycle_bar.setFormat(f"UTC {pos:.1f} / {cycle_s:g}s")
            else:
                self.ft8_cycle_bar.setVisible(False)

        if self.digi_panel.isVisible():
            self.digi_panel.refresh_telemetry()

    def _on_ft8_panel_toggled(self, visible: bool) -> None:
        if visible:
            if self.cw_toggle_btn.isChecked():
                self.cw_toggle_btn.setChecked(False)
            elif self.cw_enable_chk.isChecked():
                self.cw_enable_chk.setChecked(False)
            if self.digi_toggle_btn.isChecked():
                self.digi_toggle_btn.setChecked(False)
        self.ft8_panel.setVisible(visible)
        if not visible and self._secondary_mod:
            # Stop server decoder when closing panel to save server CPU
            self.ft8_enable_chk.setChecked(False)

    def _on_ft8_enabled_toggled(self, enabled: bool) -> None:
        if enabled:
            mode = self.ft8_mode_combo.currentData() or "ft8"
            self._activate_wsjt_mode(mode)
        else:
            self._secondary_mod = False
            self._update_tuning_ui()
            self._push_demod_to_server()

    def _on_ft8_mode_changed(self, _idx: int) -> None:
        if self.ft8_enable_chk.isChecked():
            mode = self.ft8_mode_combo.currentData() or "ft8"
            self._activate_wsjt_mode(mode)

    def _activate_wsjt_mode(self, mode_key: str) -> None:
        mode_key = str(mode_key).lower()
        info = self._server_modes.get(mode_key, {})

        # Pick underlying demodulator from server mode definition (usb / nfm / am / empty)
        underlying = info.get("underlying")
        if isinstance(underlying, list) and underlying:
            u_mod = str(underlying[0]).lower()
            self._mod = u_mod if u_mod else "usb"
        else:
            self._mod = "usb"

        # Pick optimal passband from server mode definition or WSJT defaults
        bp = info.get("bandpass")
        if isinstance(bp, dict) and "low_cut" in bp and "high_cut" in bp:
            lo, hi = int(bp["low_cut"]), int(bp["high_cut"])
        elif mode_key in WSJT_MODES:
            lo, hi, _ = WSJT_MODES[mode_key]
        elif self._mod in MODE_DEFAULTS:
            lo, hi = MODE_DEFAULTS[self._mod]
        else:
            lo, hi = (-4000, 4000)

        self._secondary_mod = mode_key
        self._low_cut = lo
        self._high_cut = hi
        self._squelch = -150
        self.sq_slider.blockSignals(True)
        self.sq_slider.setValue(-150)
        self.sq_lbl.setText("OFF")
        self.sq_slider.blockSignals(False)
        self.ft8_enable_chk.blockSignals(True)
        self.ft8_enable_chk.setChecked(True)
        self.ft8_enable_chk.blockSignals(False)
        self._update_tuning_ui()
        self._push_demod_to_server()
        if not self._dsp_started:
            self._dsp_started = True
            self.client.start_dsp()

    def _jump_ft8_band(self, freq_hz: int, profile_hint: str) -> None:
        """Select matching HAM profile if present and tune directly to FT8 dial frequency."""
        self.ft8_toggle_btn.setChecked(True)
        idx_ft8 = self.ft8_mode_combo.findData("ft8")
        if idx_ft8 >= 0:
            self.ft8_mode_combo.setCurrentIndex(idx_ft8)

        # Look for matching band profile in profile_combo (works with both "HAM 40m" and unified "5.8-7.8 MHz (49m / 40m / 41m)")
        target_pid = None
        hint = profile_hint.lower()
        for i in range(self.profile_combo.count()):
            name = self.profile_combo.itemText(i).lower()
            if hint in name and f"{hint} sw" not in name:
                target_pid = self.profile_combo.itemData(i)
                break

        if target_pid and target_pid != self._current_profile_id:
            self._pending_ft8_freq = freq_hz
            self.client.select_profile(target_pid)
        else:
            self._tune_to_frequency(freq_hz)
            self._activate_wsjt_mode("ft8")

    def _on_secondary_demod(self, data: dict) -> None:
        mode = str(data.get("mode") or self._secondary_mod or "SERVER").upper()
        if not mode:
            return

        ts_ms = data.get("timestamp")
        if ts_ms:
            try:
                ts_val = float(ts_ms)
                if ts_val > 1e11:
                    ts_val /= 1000.0
                utc_str = datetime.fromtimestamp(ts_val, tz=timezone.utc).strftime("%H:%M:%S")
            except (TypeError, ValueError, OSError):
                utc_str = datetime.now(timezone.utc).strftime("%H:%M:%S")
        else:
            utc_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

        db_val = data.get("db") if data.get("db") is not None else data.get("snr")
        dt_val = data.get("dt")
        freq_hz = data.get("freq")

        # Build concise message string for both WSJT-X and general server decoders (HFDL, ACARS, AIS, ADS-B, APRS, POCSAG, Sonde, ISM...)
        msg = str(data.get("msg") or data.get("text") or data.get("message") or "").strip()
        if not msg:
            parts: list[str] = []
            for key in ("callsign", "source", "from", "flight", "mmsi", "icao", "address", "model", "id", "dst", "to", "comment"):
                v = data.get(key)
                if v not in (None, ""):
                    parts.append(f"{key}={v}")
            msg = " | ".join(parts) if parts else json.dumps(data, ensure_ascii=False)[:140]

        grid = str(data.get("locator", "")).strip()
        country = str(data.get("country", "")).strip()

        dist_str = grid
        if grid and self._rx_gps is not None:
            ll = _grid_to_latlon(grid)
            if ll is not None:
                km = _haversine_km(self._rx_gps[0], self._rx_gps[1], ll[0], ll[1])
                dist_str = f"{grid} ({km} km)"
        elif not dist_str and data.get("lat") is not None and data.get("lon") is not None:
            try:
                lat_f, lon_f = float(data["lat"]), float(data["lon"])
                if self._rx_gps is not None:
                    km = _haversine_km(self._rx_gps[0], self._rx_gps[1], lat_f, lon_f)
                    dist_str = f"{lat_f:.2f},{lon_f:.2f} ({km} km)"
                else:
                    dist_str = f"{lat_f:.3f},{lon_f:.3f}"
            except (TypeError, ValueError):
                pass

        db_str = f"{float(db_val):+.0f}" if db_val is not None else ""
        dt_str = f"{float(dt_val):+.1f}" if dt_val is not None else ""
        freq_str = f"{float(freq_hz) / 1e6:.6f}" if freq_hz else ""

        row = self.ft8_table.rowCount()
        # Keep table snappy (cap at 500 newest decodes)
        if row >= 500:
            self.ft8_table.removeRow(0)
            row = self.ft8_table.rowCount()
        self.ft8_table.insertRow(row)

        is_cq = msg.startswith("CQ ")
        vals = [utc_str, mode, db_str, dt_str, freq_str, msg, dist_str, country]
        for col, txt in enumerate(vals):
            item = QTableWidgetItem(txt)
            if col in (0, 1, 2, 3, 4):
                item.setTextAlignment(Qt.AlignCenter)
            if is_cq:
                item.setBackground(QBrush(QColor(22, 83, 45, 190)))
                item.setForeground(QBrush(QColor(240, 253, 244)))
            elif col == 2 and db_val is not None:
                item.setForeground(QBrush(QColor(74, 222, 128) if float(db_val) >= -10 else QColor(250, 204, 21)))
            self.ft8_table.setItem(row, col, item)

        if self.ft8_cq_only_chk.isChecked() and not is_cq:
            self.ft8_table.setRowHidden(row, True)

        self.ft8_count_lbl.setText(f"{self.ft8_table.rowCount()} decodes")
        self.ft8_table.scrollToBottom()

    def _filter_ft8_rows(self, cq_only: bool) -> None:
        for r in range(self.ft8_table.rowCount()):
            item = self.ft8_table.item(r, 5)
            is_cq = bool(item and item.text().startswith("CQ "))
            self.ft8_table.setRowHidden(r, cq_only and not is_cq)

    def _clear_ft8_table(self) -> None:
        self.ft8_table.setRowCount(0)
        self.ft8_count_lbl.setText("0 decodes")

    def _on_cw_panel_toggled(self, visible: bool) -> None:
        if visible:
            if self.ft8_toggle_btn.isChecked():
                self.ft8_toggle_btn.setChecked(False)
            if self.digi_toggle_btn.isChecked():
                self.digi_toggle_btn.setChecked(False)
        self.cw_panel.setVisible(visible)
        if visible:
            if not self.cw_enable_chk.isChecked():
                self.cw_enable_chk.setChecked(True)
        else:
            if self.cw_enable_chk.isChecked():
                self.cw_enable_chk.setChecked(False)

    def _on_cw_enabled_toggled(self, enabled: bool) -> None:
        self.dsp.cw.set_enabled(enabled)
        self.dsp.update_params(
            cw_mode_active=(
                self._mod == "cw"
                or enabled
                or bool(self._secondary_mod)
                or self.digi_panel.is_any_enabled()
            )
        )
        if enabled:
            self.notch_badge.setText("CW bypass")
            self.notch_badge.setStyleSheet("color: #4ade80; font-size: 8pt;")

    def _on_digi_panel_toggled(self, visible: bool) -> None:
        if visible:
            if self.cw_toggle_btn.isChecked():
                self.cw_toggle_btn.setChecked(False)
            elif self.cw_enable_chk.isChecked():
                self.cw_enable_chk.setChecked(False)
            if self.ft8_toggle_btn.isChecked():
                self.ft8_toggle_btn.setChecked(False)
        self.digi_panel.setVisible(visible)
        if not visible:
            self.digi_panel.stop_all()

    def _on_digi_active_changed(self, active: bool) -> None:
        self.dsp.update_params(
            cw_mode_active=(
                self._mod == "cw"
                or self.cw_enable_chk.isChecked()
                or bool(self._secondary_mod)
                or active
            )
        )

    def _find_profile_for_freq(self, freq_hz: int) -> Optional[str]:
        """Match a frequency against unified profile names like '3.8-5.8 MHz (...)'."""
        f_mhz = freq_hz / 1e6
        best_pid: Optional[str] = None
        best_margin = -1.0
        for i in range(self.profile_combo.count()):
            name = self.profile_combo.itemText(i)
            m = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*mhz", name, re.IGNORECASE)
            if m:
                lo = float(m.group(1))
                hi = float(m.group(2))
                if lo <= f_mhz <= hi:
                    # Prefer profile where frequency is closest to center (best margin from edges)
                    margin = min(f_mhz - lo, hi - f_mhz)
                    if margin > best_margin:
                        best_margin = margin
                        best_pid = self.profile_combo.itemData(i)
        return best_pid

    def _on_digi_tune_requested(self, freq_hz: int, mod: str, low_cut: int, high_cut: int) -> None:
        half = self._bandwidth // 2
        if abs(freq_hz - self._center_freq) <= half - 20000:
            self._apply_digi_tune(freq_hz, mod, low_cut, high_cut)
            return
        target_pid = self._find_profile_for_freq(freq_hz)
        if target_pid and target_pid != self._current_profile_id:
            self._pending_digi_tune = (freq_hz, mod, low_cut, high_cut)
            self.client.select_profile(target_pid)
        else:
            self._apply_digi_tune(freq_hz, mod, low_cut, high_cut)

    def _apply_digi_tune(self, freq_hz: int, mod: str, low_cut: int, high_cut: int) -> None:
        self._secondary_mod = False
        self.ft8_enable_chk.blockSignals(True)
        self.ft8_enable_chk.setChecked(False)
        self.ft8_enable_chk.blockSignals(False)
        if self.ft8_toggle_btn.isChecked():
            self.ft8_toggle_btn.setChecked(False)

        self._mod = mod
        self._low_cut = low_cut
        self._high_cut = high_cut
        self._squelch = -150
        self.sq_slider.blockSignals(True)
        self.sq_slider.setValue(-150)
        self.sq_lbl.setText("OFF")
        self.sq_slider.blockSignals(False)

        half = self._bandwidth // 2
        off = int(freq_hz - self._center_freq)
        if abs(off) <= half:
            self._offset_freq = off
        else:
            self._center_freq = int(freq_hz)
            self._offset_freq = 0
            self.client.set_center_frequency(self._center_freq)

        self._update_tuning_ui()
        self._push_demod_to_server()
        if not self._dsp_started:
            self._dsp_started = True
            self.client.start_dsp()
        self._append_log(
            f"Digi preset tuned: {freq_hz / 1e3:.1f} kHz {mod.upper()} ({low_cut}..{high_cut} Hz)",
            False,
        )

    def _on_cw_auto_pitch_toggled(self, auto: bool) -> None:
        self.cw_pitch_slider.setEnabled(not auto)
        self.dsp.cw.set_auto_pitch(auto)

    def _on_cw_pitch_changed(self, hz: int) -> None:
        self.cw_pitch_lbl.setText(f"{hz} Hz")
        self.dsp.cw.set_pitch(float(hz))

    def _on_cw_sq_changed(self, val: int) -> None:
        db = val / 10.0
        self.cw_sq_lbl.setText(f"{db:.1f} dB")
        self.dsp.cw.set_squelch_db(db)

    def _on_cw_text_received(self, text: str) -> None:
        self.cw_text.moveCursor(QTextCursor.End)
        self.cw_text.insertPlainText(text)
        self.cw_text.moveCursor(QTextCursor.End)

    def _append_log(self, msg: str, is_error: bool) -> None:
        prefix = "[ERR] " if is_error else "[INFO] "
        self.log_box.appendPlainText(prefix + msg)
        if is_error:
            self.log_toggle_btn.setChecked(True)

    def closeEvent(self, event) -> None:
        self._save_config()
        self.digi_panel.stop_all()
        self._telem_timer.stop()
        self.client.disconnect_from()
        self.dsp.stop()
        super().closeEvent(event)
