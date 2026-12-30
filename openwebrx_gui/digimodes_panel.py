"""Tabbed Local PC Digital Mode Decoders Panel (WEFAX, SSTV, RTTY/NAVTEX, PSK31/63).

All DSP decoding runs off the Qt UI thread inside AudioDSPEngine._worker_loop;
decoded lines, RGB rows, and text arrive here via thread-safe Qt signals.
"""

from __future__ import annotations

from datetime import datetime
import os
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .decoders.sstv import SSTV_MODES_BY_NAME
from .dsp import AudioDSPEngine


class _WefaxCanvasLabel(QLabel):
    """WEFAX chart label supporting left-click to align the clicked point to the left edge."""

    clicked_x_ratio = Signal(float)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            pm = self.pixmap()
            if pm is not None and not pm.isNull() and pm.width() > 0:
                x0 = (self.width() - pm.width()) * 0.5
                rel_x = event.position().x() - x0
                if 0.0 <= rel_x <= float(pm.width()):
                    self.clicked_x_ratio.emit(rel_x / float(pm.width()))
                    event.accept()
                    return
        super().mousePressEvent(event)


class DigiModesPanel(QFrame):
    """Collapsible tabbed panel hosting all local PC digital mode decoders."""

    # (dial_freq_hz, demod_mod, low_cut_hz, high_cut_hz)
    tune_requested = Signal(int, str, int, int)
    active_changed = Signal(bool)
    log_message = Signal(str)

    # Internal thread-safe bridge signals (DSP worker -> Qt GUI thread)
    _wefax_line_sig = Signal(object)
    _wefax_phase_locked_sig = Signal(int)
    _sstv_start_sig = Signal(str, int, int)
    _sstv_row_sig = Signal(int, object)
    _sstv_status_sig = Signal(str)
    _rtty_text_sig = Signal(str)
    _navtex_text_sig = Signal(str)
    _navtex_status_sig = Signal(str)
    _psk_text_sig = Signal(str)
    _aprs_pkt_sig = Signal(str)
    _dsc_msg_sig = Signal(str)
    _dsc_status_sig = Signal(str)

    WEFAX_MAX_LINES = 2400

    def __init__(
        self,
        dsp: AudioDSPEngine,
        save_dir: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.dsp = dsp
        self._save_dir = save_dir

        self.setStyleSheet(
            "QFrame { background-color: #111622; border: 1px solid #263042; border-radius: 5px; }"
            "QTabWidget::pane { border: 1px solid #263042; background-color: #0d121d; border-radius: 4px; }"
            "QTabBar::tab { background-color: #151b26; color: #94a3b8; padding: 5px 12px; "
            "border: 1px solid #263042; border-bottom: none; border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }"
            "QTabBar::tab:selected { background-color: #1e293b; color: #38bdf8; font-weight: 700; }"
            "QTabBar::tab:hover { color: #e2e8f0; }"
        )

        # WEFAX grayscale image state (stored raw/unshifted; _wefax_phase rolls live on render/save)
        self._wefax_w = self.dsp.wefax.LINE_WIDTH
        self._wefax_buf = np.zeros((256, self._wefax_w), dtype=np.uint8)
        self._wefax_rows = 0
        self._wefax_phase = 0
        self._wefax_dirty_count = 0

        # SSTV RGB image state
        self._sstv_w = 320
        self._sstv_h = 256
        self._sstv_rgb = np.zeros((self._sstv_h, self._sstv_w, 3), dtype=np.uint8)
        self._sstv_mode_name = "SSTV"
        self._sstv_dirty_count = 0

        self._build_ui()
        self._wire_signals()

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 5, 6, 6)
        root.setSpacing(4)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_wefax_tab(), "WEFAX (HF Fax)")
        self.tabs.addTab(self._build_sstv_tab(), "SSTV")
        self.tabs.addTab(self._build_rtty_navtex_tab(), "RTTY / NAVTEX")
        self.tabs.addTab(self._build_psk_tab(), "PSK31 / PSK63")
        self.tabs.addTab(self._build_aprs_dsc_tab(), "APRS / DSC")
        root.addWidget(self.tabs)

    @staticmethod
    def _small_btn(text: str, tooltip: str = "") -> QPushButton:
        btn = QPushButton(text)
        btn.setStyleSheet("padding: 2px 7px; font-size: 8pt;")
        if tooltip:
            btn.setToolTip(tooltip)
        return btn

    def _build_wefax_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        # Row 1: Controls
        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.wefax_enable_chk = QCheckBox("WEFAX")
        self.wefax_enable_chk.setStyleSheet("font-weight: 700; color: #4ade80; border: none;")

        lbl_lpm = QLabel("LPM:")
        lbl_lpm.setStyleSheet("border: none;")
        self.wefax_lpm_combo = QComboBox()
        self.wefax_lpm_combo.addItem("120", 120.0)
        self.wefax_lpm_combo.addItem("60", 60.0)
        self.wefax_lpm_combo.setFixedWidth(58)

        lbl_sl = QLabel("Slant:")
        lbl_sl.setStyleSheet("border: none;")
        self.wefax_slant_slider = QSlider(Qt.Horizontal)
        self.wefax_slant_slider.setRange(-300, 300)
        self.wefax_slant_slider.setValue(0)
        self.wefax_slant_slider.setFixedWidth(95)
        self.wefax_slant_lbl = QLabel("0 ppm")
        self.wefax_slant_lbl.setFixedWidth(54)
        self.wefax_slant_lbl.setStyleSheet("font-family: Consolas; border: none;")

        lbl_ph = QLabel("Phase:")
        lbl_ph.setStyleSheet("border: none;")
        self.wefax_phase_slider = QSlider(Qt.Horizontal)
        self.wefax_phase_slider.setRange(0, self._wefax_w - 1)
        self.wefax_phase_slider.setValue(0)
        self.wefax_phase_slider.setFixedWidth(105)
        self.wefax_phase_slider.setToolTip("Shift entire WEFAX chart horizontally in real time (or click chart left border)")
        self.wefax_phase_lbl = QLabel("0%")
        self.wefax_phase_lbl.setFixedWidth(34)
        self.wefax_phase_lbl.setStyleSheet("font-family: Consolas; border: none;")
        self.wefax_autophase_btn = self._small_btn(
            "Auto Phase",
            "Re-arm automatic WMO/DWD phasing bar lock (95% black + 5% white pulse)",
        )

        self.wefax_lines_lbl = QLabel("0 lines")
        self.wefax_lines_lbl.setStyleSheet("color: #94a3b8; font-family: Consolas; font-size: 8pt; border: none;")

        self.wefax_save_btn = self._small_btn("Save PNG", "Save decoded WEFAX weather chart to recordings/")
        self.wefax_clear_btn = self._small_btn("Clear")

        for item in (
            self.wefax_enable_chk,
            lbl_lpm,
            self.wefax_lpm_combo,
            lbl_sl,
            self.wefax_slant_slider,
            self.wefax_slant_lbl,
            lbl_ph,
            self.wefax_phase_slider,
            self.wefax_phase_lbl,
            self.wefax_autophase_btn,
            self.wefax_lines_lbl,
        ):
            r1.addWidget(item)
        r1.addStretch()
        r1.addWidget(self.wefax_save_btn)
        r1.addWidget(self.wefax_clear_btn)
        lay.addLayout(r1)

        # Row 2: DDH47 Hamburg Quick Presets (USB dial = RF center - 1900 Hz)
        r2 = QHBoxLayout()
        r2.setSpacing(5)
        lbl_pre = QLabel("Presets (USB -1.9 kHz):")
        lbl_pre.setStyleSheet("color: #94a3b8; font-size: 8pt; border: none;")
        r2.addWidget(lbl_pre)
        for lbl, rf_hz in (
            ("DDH47 3855 kHz", 3855000),
            ("DDH47 7880 kHz", 7880000),
            ("DDH47 13882.5 kHz", 13882500),
        ):
            dial = rf_hz - 1900
            btn = self._small_btn(lbl, f"Tune {dial / 1e3:.1f} kHz USB (RF center {rf_hz / 1e3:.1f} kHz)")
            btn.clicked.connect(lambda _=False, f=dial: self._preset_wefax(f))
            r2.addWidget(btn)
        r2.addStretch()
        lay.addLayout(r2)

        # Scrollable grayscale canvas
        self.wefax_scroll = QScrollArea()
        self.wefax_scroll.setWidgetResizable(True)
        self.wefax_scroll.setMinimumHeight(145)
        self.wefax_scroll.setMaximumHeight(320)
        self.wefax_scroll.setStyleSheet("background-color: #070b11; border: 1px solid #1e293b;")
        self.wefax_img_lbl = _WefaxCanvasLabel(
            "Enable WEFAX & tune a HF Weather FAX station (e.g. DDH47 3855 / 7880 / 13882.5 kHz)..."
        )
        self.wefax_img_lbl.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        self.wefax_img_lbl.setStyleSheet("color: #64748b; border: none; padding: 6px;")
        self.wefax_img_lbl.setToolTip("Click anywhere on the chart to move that point to the left edge")
        self.wefax_scroll.setWidget(self.wefax_img_lbl)
        lay.addWidget(self.wefax_scroll)
        return w

    def _build_sstv_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.sstv_enable_chk = QCheckBox("SSTV")
        self.sstv_enable_chk.setStyleSheet("font-weight: 700; color: #4ade80; border: none;")

        lbl_m = QLabel("Mode:")
        lbl_m.setStyleSheet("border: none;")
        self.sstv_mode_combo = QComboBox()
        self.sstv_mode_combo.addItem("Auto (VIS)", "")
        for name in SSTV_MODES_BY_NAME:
            self.sstv_mode_combo.addItem(name, name)
        self.sstv_mode_combo.setFixedWidth(105)

        self.sstv_manual_btn = self._small_btn("Start Manual", "Immediately start decoding selected SSTV mode without waiting for VIS")
        self.sstv_status_lbl = QLabel("Waiting for VIS header...")
        self.sstv_status_lbl.setStyleSheet("color: #7dd3fc; font-family: Consolas; font-size: 8.5pt; border: none;")

        self.sstv_save_btn = self._small_btn("Save PNG", "Save decoded SSTV image to recordings/")
        self.sstv_clear_btn = self._small_btn("Clear")

        for item in (
            self.sstv_enable_chk,
            lbl_m,
            self.sstv_mode_combo,
            self.sstv_manual_btn,
            self.sstv_status_lbl,
        ):
            r1.addWidget(item)
        r1.addStretch()
        r1.addWidget(self.sstv_save_btn)
        r1.addWidget(self.sstv_clear_btn)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(5)
        lbl_pre = QLabel("Presets:")
        lbl_pre.setStyleSheet("color: #94a3b8; font-size: 8pt; border: none;")
        r2.addWidget(lbl_pre)
        for lbl, f_hz, mod, lo, hi in (
            ("20m 14.230 USB", 14230000, "usb", 200, 2700),
            ("40m 7.171 LSB", 7171000, "lsb", -2700, -200),
            ("80m 3.730 LSB", 3730000, "lsb", -2700, -200),
        ):
            btn = self._small_btn(lbl)
            btn.clicked.connect(
                lambda _=False, f=f_hz, m=mod, l=lo, h=hi: self._preset_sstv(f, m, l, h)
            )
            r2.addWidget(btn)
        r2.addStretch()
        lay.addLayout(r2)

        self.sstv_img_lbl = QLabel("Enable SSTV — auto-detects VIS for Martin M1/M2, Scottie S1/S2, Robot 36, PD120")
        self.sstv_img_lbl.setAlignment(Qt.AlignCenter)
        self.sstv_img_lbl.setMinimumHeight(155)
        self.sstv_img_lbl.setMaximumHeight(320)
        self.sstv_img_lbl.setStyleSheet("background-color: #070b11; color: #64748b; border: 1px solid #1e293b;")
        lay.addWidget(self.sstv_img_lbl)
        return w

    def _build_rtty_navtex_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.fsk_enable_chk = QCheckBox("Enable")
        self.fsk_enable_chk.setStyleSheet("font-weight: 700; color: #4ade80; border: none;")

        self.fsk_mode_combo = QComboBox()
        self.fsk_mode_combo.addItem("RTTY 45.45 / 170 (HAM)", ("rtty", 45.45, 170.0))
        self.fsk_mode_combo.addItem("RTTY 50 / 450 (DDH47)", ("rtty", 50.0, 450.0))
        self.fsk_mode_combo.addItem("RTTY 50 / 85 (DDH47 LW)", ("rtty", 50.0, 85.0))
        self.fsk_mode_combo.addItem("RTTY 50 / 850", ("rtty", 50.0, 850.0))
        self.fsk_mode_combo.addItem("NAVTEX 100 / 170 (FEC)", ("navtex", 100.0, 170.0))
        self.fsk_mode_combo.setFixedWidth(174)

        lbl_t = QLabel("Tone:")
        lbl_t.setStyleSheet("border: none;")
        self.fsk_tone_slider = QSlider(Qt.Horizontal)
        self.fsk_tone_slider.setRange(700, 2200)
        self.fsk_tone_slider.setValue(1500)
        self.fsk_tone_slider.setFixedWidth(90)
        self.fsk_tone_lbl = QLabel("1500 Hz")
        self.fsk_tone_lbl.setFixedWidth(54)
        self.fsk_tone_lbl.setStyleSheet("color: #7dd3fc; font-family: Consolas; border: none;")

        self.fsk_rev_chk = QCheckBox("REV")
        self.fsk_rev_chk.setToolTip("Invert Mark/Space polarity (useful on LSB or inverted transmitters)")
        self.fsk_rev_chk.setStyleSheet("border: none;")

        self.fsk_status_lbl = QLabel("")
        self.fsk_status_lbl.setStyleSheet("color: #fde047; font-family: Consolas; font-size: 8pt; border: none;")

        self.fsk_copy_btn = self._small_btn("Copy")
        self.fsk_clear_btn = self._small_btn("Clear")

        for item in (
            self.fsk_enable_chk,
            self.fsk_mode_combo,
            lbl_t,
            self.fsk_tone_slider,
            self.fsk_tone_lbl,
            self.fsk_rev_chk,
            self.fsk_status_lbl,
        ):
            r1.addWidget(item)
        r1.addStretch()
        r1.addWidget(self.fsk_copy_btn)
        r1.addWidget(self.fsk_clear_btn)
        lay.addLayout(r1)

        # Quick presets for NAVTEX & DDH47 RTTY Weather
        r2 = QHBoxLayout()
        r2.setSpacing(5)
        lbl_pre = QLabel("Presets:")
        lbl_pre.setStyleSheet("color: #94a3b8; font-size: 8pt; border: none;")
        r2.addWidget(lbl_pre)
        for lbl, mode_idx, tone_hz, rf_hz, bw, rev_flag in (
            ("NAVTEX 518", 4, 1000, 518000, 450, False),
            ("NAVTEX 490", 4, 1000, 490000, 450, False),
            ("DDH47 147.3", 2, 1500, 147300, 350, True),
            ("DDH47 4583", 1, 1500, 4583000, 600, True),
            ("DDH47 7646", 1, 1500, 7646000, 600, True),
            ("DDH47 10100.8", 1, 1500, 10100800, 600, True),
            ("20m RTTY 14.080", 0, 1500, 14081500, 500, False),
        ):
            dial = rf_hz - tone_hz
            btn = self._small_btn(lbl, f"Tune {dial / 1e3:.1f} kHz USB (center tone {tone_hz} Hz)")
            btn.clicked.connect(
                lambda _=False, mi=mode_idx, th=tone_hz, df=dial, hw=bw, rv=rev_flag: self._preset_fsk(
                    mi, th, df, hw, rv
                )
            )
            r2.addWidget(btn)
        r2.addStretch()
        lay.addLayout(r2)

        self.fsk_text = QPlainTextEdit()
        self.fsk_text.setReadOnly(True)
        self.fsk_text.setMinimumHeight(115)
        self.fsk_text.setMaximumHeight(240)
        self.fsk_text.setPlaceholderText("Decoded RTTY (Baudot ITA2) / NAVTEX (CCIR-476 FEC) text will appear here...")
        self.fsk_text.setStyleSheet(
            "QPlainTextEdit { background-color: #070b11; color: #4ade80; font-family: Consolas; font-size: 10.5pt; border: 1px solid #1e293b; padding: 4px; }"
        )
        lay.addWidget(self.fsk_text)
        return w

    def _build_psk_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.psk_enable_chk = QCheckBox("PSK")
        self.psk_enable_chk.setStyleSheet("font-weight: 700; color: #4ade80; border: none;")

        self.psk_speed_combo = QComboBox()
        self.psk_speed_combo.addItem("PSK31 (31.25)", 31.25)
        self.psk_speed_combo.addItem("PSK63 (62.5)", 62.5)
        self.psk_speed_combo.setFixedWidth(112)

        self.psk_auto_chk = QCheckBox("Auto Pitch")
        self.psk_auto_chk.setChecked(True)
        self.psk_auto_chk.setStyleSheet("border: none;")

        self.psk_pitch_slider = QSlider(Qt.Horizontal)
        self.psk_pitch_slider.setRange(400, 2500)
        self.psk_pitch_slider.setValue(1000)
        self.psk_pitch_slider.setFixedWidth(105)
        self.psk_pitch_slider.setEnabled(False)

        self.psk_pitch_lbl = QLabel("1000 Hz")
        self.psk_pitch_lbl.setFixedWidth(56)
        self.psk_pitch_lbl.setStyleSheet("color: #7dd3fc; font-family: Consolas; border: none;")

        self.psk_snr_lbl = QLabel("SNR: --")
        self.psk_snr_lbl.setStyleSheet("color: #fde047; font-family: Consolas; font-size: 8.5pt; border: none;")

        self.psk_copy_btn = self._small_btn("Copy")
        self.psk_clear_btn = self._small_btn("Clear")

        for item in (
            self.psk_enable_chk,
            self.psk_speed_combo,
            self.psk_auto_chk,
            self.psk_pitch_slider,
            self.psk_pitch_lbl,
            self.psk_snr_lbl,
        ):
            r1.addWidget(item)
        r1.addStretch()
        r1.addWidget(self.psk_copy_btn)
        r1.addWidget(self.psk_clear_btn)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(5)
        lbl_pre = QLabel("Presets (USB):")
        lbl_pre.setStyleSheet("color: #94a3b8; font-size: 8pt; border: none;")
        r2.addWidget(lbl_pre)
        for lbl, f_hz in (
            ("80m 3.580 MHz", 3580000),
            ("40m 7.070 MHz", 7070000),
            ("20m 14.070 MHz", 14070000),
            ("15m 21.070 MHz", 21070000),
        ):
            btn = self._small_btn(lbl)
            btn.clicked.connect(lambda _=False, f=f_hz: self._preset_psk(f))
            r2.addWidget(btn)
        r2.addStretch()
        lay.addLayout(r2)

        self.psk_text = QPlainTextEdit()
        self.psk_text.setReadOnly(True)
        self.psk_text.setMinimumHeight(115)
        self.psk_text.setMaximumHeight(240)
        self.psk_text.setPlaceholderText("Decoded PSK31 / PSK63 Varicode text will appear here (tune USB)...")
        self.psk_text.setStyleSheet(
            "QPlainTextEdit { background-color: #070b11; color: #4ade80; font-family: Consolas; font-size: 10.5pt; border: 1px solid #1e293b; padding: 4px; }"
        )
        lay.addWidget(self.psk_text)
        return w

    def _build_aprs_dsc_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.pkt_enable_chk = QCheckBox("Enable")
        self.pkt_enable_chk.setStyleSheet("font-weight: 700; color: #4ade80; border: none;")

        self.pkt_mode_combo = QComboBox()
        self.pkt_mode_combo.addItem("APRS / Packet 1200 (Bell 202)", "aprs")
        self.pkt_mode_combo.addItem("Maritime DSC (100/170 FEC)", "dsc")
        self.pkt_mode_combo.setFixedWidth(195)

        lbl_dt = QLabel("DSC Tone:")
        lbl_dt.setStyleSheet("border: none;")
        self.dsc_tone_slider = QSlider(Qt.Horizontal)
        self.dsc_tone_slider.setRange(800, 2200)
        self.dsc_tone_slider.setValue(1700)
        self.dsc_tone_slider.setFixedWidth(85)
        self.dsc_tone_lbl = QLabel("1700 Hz")
        self.dsc_tone_lbl.setFixedWidth(54)
        self.dsc_tone_lbl.setStyleSheet("color: #7dd3fc; font-family: Consolas; border: none;")

        self.dsc_rev_chk = QCheckBox("REV")
        self.dsc_rev_chk.setStyleSheet("border: none;")

        self.pkt_status_lbl = QLabel("")
        self.pkt_status_lbl.setStyleSheet("color: #fde047; font-family: Consolas; font-size: 8pt; border: none;")

        self.pkt_copy_btn = self._small_btn("Copy")
        self.pkt_clear_btn = self._small_btn("Clear")

        for item in (
            self.pkt_enable_chk,
            self.pkt_mode_combo,
            lbl_dt,
            self.dsc_tone_slider,
            self.dsc_tone_lbl,
            self.dsc_rev_chk,
            self.pkt_status_lbl,
        ):
            r1.addWidget(item)
        r1.addStretch()
        r1.addWidget(self.pkt_copy_btn)
        r1.addWidget(self.pkt_clear_btn)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(5)
        lbl_pre = QLabel("Presets:")
        lbl_pre.setStyleSheet("color: #94a3b8; font-size: 8pt; border: none;")
        r2.addWidget(lbl_pre)
        for lbl, kind, dial_hz, mod, lo, hi in (
            ("APRS EU 144.800", "aprs", 144800000, "nfm", -5000, 5000),
            ("ISS 145.825", "aprs", 145825000, "nfm", -5000, 5000),
            ("DSC 2187.5", "dsc", 2187500 - 1700, "usb", 1200, 2200),
            ("DSC 4207.5", "dsc", 4207500 - 1700, "usb", 1200, 2200),
            ("DSC 8414.5", "dsc", 8414500 - 1700, "usb", 1200, 2200),
            ("DSC 12577", "dsc", 12577000 - 1700, "usb", 1200, 2200),
        ):
            btn = self._small_btn(lbl)
            btn.clicked.connect(
                lambda _=False, k=kind, df=dial_hz, m=mod, l=lo, h=hi: self._preset_aprs_dsc(k, df, m, l, h)
            )
            r2.addWidget(btn)
        r2.addStretch()
        lay.addLayout(r2)

        self.pkt_text = QPlainTextEdit()
        self.pkt_text.setReadOnly(True)
        self.pkt_text.setMinimumHeight(115)
        self.pkt_text.setMaximumHeight(240)
        self.pkt_text.setPlaceholderText("Decoded APRS / AX.25 (CRC-16 verified) or Maritime DSC messages appear here...")
        self.pkt_text.setStyleSheet(
            "QPlainTextEdit { background-color: #070b11; color: #4ade80; font-family: Consolas; font-size: 10pt; border: 1px solid #1e293b; padding: 4px; }"
        )
        lay.addWidget(self.pkt_text)
        return w

    # ------------------------------------------------------------------
    # Signal Wiring
    # ------------------------------------------------------------------
    def _wire_signals(self) -> None:
        # DSP callbacks -> Qt signals
        self.dsp.wefax.set_output_raw_phase(True)
        self.dsp.wefax.set_callback(
            self._wefax_line_sig.emit,
            self._wefax_phase_locked_sig.emit,
        )
        self.dsp.sstv.set_callbacks(
            self._sstv_start_sig.emit,
            self._sstv_row_sig.emit,
            self._sstv_status_sig.emit,
        )
        self.dsp.rtty.set_callback(self._rtty_text_sig.emit)
        self.dsp.navtex.set_callbacks(self._navtex_text_sig.emit, self._navtex_status_sig.emit)
        self.dsp.psk.set_callback(self._psk_text_sig.emit)
        self.dsp.aprs.set_callback(self._aprs_pkt_sig.emit)
        self.dsp.dsc.set_callbacks(self._dsc_msg_sig.emit, self._dsc_status_sig.emit)

        self._wefax_line_sig.connect(self._on_wefax_line)
        self._wefax_phase_locked_sig.connect(self._on_wefax_phase_locked)
        self._sstv_start_sig.connect(self._on_sstv_start)
        self._sstv_row_sig.connect(self._on_sstv_row)
        self._sstv_status_sig.connect(self.sstv_status_lbl.setText)
        self._rtty_text_sig.connect(self._append_fsk_text)
        self._navtex_text_sig.connect(self._append_fsk_text)
        self._navtex_status_sig.connect(self.fsk_status_lbl.setText)
        self._psk_text_sig.connect(self._append_psk_text)
        self._aprs_pkt_sig.connect(self._append_pkt_line)
        self._dsc_msg_sig.connect(self._append_pkt_line)
        self._dsc_status_sig.connect(self.pkt_status_lbl.setText)

        # Tab change stops previous tab's decoder to keep CPU minimal
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # WEFAX controls
        self.wefax_enable_chk.toggled.connect(self._on_wefax_toggled)
        self.wefax_lpm_combo.currentIndexChanged.connect(
            lambda _: self.dsp.wefax.set_lpm(float(self.wefax_lpm_combo.currentData()))
        )
        self.wefax_slant_slider.valueChanged.connect(self._on_wefax_slant)
        self.wefax_phase_slider.valueChanged.connect(self._on_wefax_phase_slider)
        self.wefax_img_lbl.clicked_x_ratio.connect(self._on_wefax_canvas_click)
        self.wefax_autophase_btn.clicked.connect(self._on_wefax_arm_autophase)
        self.wefax_clear_btn.clicked.connect(self._clear_wefax)
        self.wefax_save_btn.clicked.connect(self._save_wefax_png)

        # SSTV controls
        self.sstv_enable_chk.toggled.connect(self._on_sstv_toggled)
        self.sstv_manual_btn.clicked.connect(self._on_sstv_manual_start)
        self.sstv_clear_btn.clicked.connect(self._clear_sstv)
        self.sstv_save_btn.clicked.connect(self._save_sstv_png)

        # RTTY / NAVTEX controls
        self.fsk_enable_chk.toggled.connect(self._sync_fsk_state)
        self.fsk_mode_combo.currentIndexChanged.connect(self._sync_fsk_state)
        self.fsk_tone_slider.valueChanged.connect(self._on_fsk_tone_changed)
        self.fsk_rev_chk.toggled.connect(self._sync_fsk_state)
        self.fsk_clear_btn.clicked.connect(self.fsk_text.clear)
        self.fsk_copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.fsk_text.toPlainText()))

        # PSK controls
        self.psk_enable_chk.toggled.connect(self._on_psk_toggled)
        self.psk_speed_combo.currentIndexChanged.connect(
            lambda _: self.dsp.psk.configure(baud=float(self.psk_speed_combo.currentData()))
        )
        self.psk_auto_chk.toggled.connect(self._on_psk_auto_toggled)
        self.psk_pitch_slider.valueChanged.connect(self._on_psk_pitch_changed)
        self.psk_clear_btn.clicked.connect(self.psk_text.clear)
        self.psk_copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.psk_text.toPlainText()))

        # APRS / DSC controls
        self.pkt_enable_chk.toggled.connect(self._sync_pkt_state)
        self.pkt_mode_combo.currentIndexChanged.connect(self._sync_pkt_state)
        self.dsc_tone_slider.valueChanged.connect(self._on_dsc_tone_changed)
        self.dsc_rev_chk.toggled.connect(self._sync_pkt_state)
        self.pkt_clear_btn.clicked.connect(self.pkt_text.clear)
        self.pkt_copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.pkt_text.toPlainText()))

    # ------------------------------------------------------------------
    # Public Helpers for MainWindow
    # ------------------------------------------------------------------
    def is_any_enabled(self) -> bool:
        return (
            self.wefax_enable_chk.isChecked()
            or self.sstv_enable_chk.isChecked()
            or self.fsk_enable_chk.isChecked()
            or self.psk_enable_chk.isChecked()
            or self.pkt_enable_chk.isChecked()
        )

    def stop_all(self) -> None:
        """Disable all local digital decoders (called when panel is closed)."""
        for chk in (
            self.wefax_enable_chk,
            self.sstv_enable_chk,
            self.fsk_enable_chk,
            self.psk_enable_chk,
            self.pkt_enable_chk,
        ):
            if chk.isChecked():
                chk.setChecked(False)
        self.dsp.wefax.set_enabled(False)
        self.dsp.sstv.set_enabled(False)
        self.dsp.rtty.set_enabled(False)
        self.dsp.navtex.set_enabled(False)
        self.dsp.psk.set_enabled(False)
        self.dsp.aprs.set_enabled(False)
        self.dsp.dsc.set_enabled(False)
        self.active_changed.emit(False)

    def refresh_telemetry(self) -> None:
        """Called periodically (~60 ms) by MainWindow when panel is visible."""
        if self.psk_enable_chk.isChecked():
            t = self.dsp.psk.get_telemetry()
            self.psk_pitch_lbl.setText(f"{t.pitch_hz:.0f} Hz")
            lock_txt = "LOCK" if t.locked else "scan"
            self.psk_snr_lbl.setText(f"SNR: {t.snr_db:.1f} dB ({lock_txt})")

    def _on_tab_changed(self, idx: int) -> None:
        # Turn off decoders on non-active tabs to avoid wasted CPU
        checks = [
            self.wefax_enable_chk,
            self.sstv_enable_chk,
            self.fsk_enable_chk,
            self.psk_enable_chk,
            self.pkt_enable_chk,
        ]
        for i, chk in enumerate(checks):
            if i != idx and chk.isChecked():
                chk.setChecked(False)

    # ------------------------------------------------------------------
    # WEFAX Handlers
    # ------------------------------------------------------------------
    def _on_wefax_toggled(self, enabled: bool) -> None:
        self.dsp.wefax.set_enabled(enabled)
        self.active_changed.emit(self.is_any_enabled())

    def _on_wefax_slant(self, ppm: int) -> None:
        self.wefax_slant_lbl.setText(f"{ppm:+d} ppm")
        self.dsp.wefax.set_slant_ppm(float(ppm))

    def _set_wefax_phase_ui(self, phase_px: int, update_slider: bool = True) -> None:
        phase_px = int(phase_px) % self._wefax_w
        self._wefax_phase = phase_px
        pct = int(round(100.0 * phase_px / float(self._wefax_w)))
        self.wefax_phase_lbl.setText(f"{pct}%")
        if update_slider:
            self.wefax_phase_slider.blockSignals(True)
            self.wefax_phase_slider.setValue(phase_px)
            self.wefax_phase_slider.blockSignals(False)
        self._render_wefax(auto_scroll=False)

    def _on_wefax_phase_slider(self, phase_px: int) -> None:
        self.dsp.wefax.disarm_auto_phase()
        self.dsp.wefax.set_phase_shift(phase_px)
        self._set_wefax_phase_ui(phase_px, update_slider=False)

    def _on_wefax_canvas_click(self, x_ratio: float) -> None:
        if self._wefax_rows <= 0:
            return
        click_px = int(round(x_ratio * self._wefax_w))
        new_phase = (self._wefax_phase + click_px) % self._wefax_w
        self.dsp.wefax.disarm_auto_phase()
        self.dsp.wefax.set_phase_shift(new_phase)
        self._set_wefax_phase_ui(new_phase, update_slider=True)

    def _on_wefax_phase_locked(self, phase_px: int) -> None:
        self._set_wefax_phase_ui(phase_px, update_slider=True)
        self.log_message.emit(f"WEFAX Auto-Phase locked at {phase_px} px ({round(100.0 * phase_px / self._wefax_w)}%)")

    def _on_wefax_arm_autophase(self) -> None:
        self.dsp.wefax.arm_auto_phase()
        self.log_message.emit("WEFAX Auto-Phase armed (waiting for WMO phasing header)")

    def _preset_wefax(self, dial_hz: int) -> None:
        self.tabs.setCurrentIndex(0)
        self.wefax_enable_chk.setChecked(True)
        self.tune_requested.emit(dial_hz, "usb", 1100, 2700)

    def _clear_wefax(self) -> None:
        self._wefax_rows = 0
        self._wefax_phase = 0
        self._wefax_buf = np.zeros((256, self._wefax_w), dtype=np.uint8)
        self.wefax_phase_slider.blockSignals(True)
        self.wefax_phase_slider.setValue(0)
        self.wefax_phase_slider.blockSignals(False)
        self.wefax_phase_lbl.setText("0%")
        self.wefax_lines_lbl.setText("0 lines")
        self.wefax_img_lbl.setCursor(Qt.ArrowCursor)
        self.wefax_img_lbl.setPixmap(QPixmap())
        self.wefax_img_lbl.setText("WEFAX buffer cleared — waiting for scanlines...")
        self.dsp.wefax.reset()

    def _on_wefax_line(self, line: np.ndarray) -> None:
        if self._wefax_rows >= self.WEFAX_MAX_LINES:
            # Scroll upward if max height reached
            self._wefax_buf[:-1] = self._wefax_buf[1:]
            self._wefax_buf[-1] = line
        else:
            if self._wefax_rows >= self._wefax_buf.shape[0]:
                new_h = min(self.WEFAX_MAX_LINES, self._wefax_buf.shape[0] + 256)
                grown = np.zeros((new_h, self._wefax_w), dtype=np.uint8)
                grown[: self._wefax_rows] = self._wefax_buf[: self._wefax_rows]
                self._wefax_buf = grown
            self._wefax_buf[self._wefax_rows] = line
            self._wefax_rows += 1

        self.wefax_lines_lbl.setText(f"{self._wefax_rows} lines")
        self._wefax_dirty_count += 1
        # Update QPixmap every 2 lines (~1 Hz at 120 LPM) to keep Qt ultra-snappy
        if self._wefax_dirty_count >= 2 or self._wefax_rows <= 4:
            self._wefax_dirty_count = 0
            self._render_wefax(auto_scroll=True)

    def _render_wefax(self, auto_scroll: bool = True) -> None:
        if self._wefax_rows <= 0:
            return
        vbar = self.wefax_scroll.verticalScrollBar()
        was_at_bottom = (vbar.maximum() == 0) or (vbar.value() >= vbar.maximum() - 28)
        raw_view = self._wefax_buf[: self._wefax_rows]
        if self._wefax_phase:
            view = np.ascontiguousarray(np.roll(raw_view, -self._wefax_phase, axis=1))
        else:
            view = np.ascontiguousarray(raw_view)
        h, w = view.shape
        qimg = QImage(view.data, w, h, w, QImage.Format_Grayscale8).copy()
        target_w = max(480, self.wefax_scroll.viewport().width() - 18)
        pix = QPixmap.fromImage(qimg).scaledToWidth(target_w, Qt.SmoothTransformation)
        self.wefax_img_lbl.setText("")
        self.wefax_img_lbl.setCursor(Qt.SplitHCursor)
        self.wefax_img_lbl.setPixmap(pix)
        if auto_scroll and was_at_bottom:
            vbar.setValue(vbar.maximum())

    def _save_wefax_png(self) -> None:
        if self._wefax_rows <= 0:
            return
        os.makedirs(self._save_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self._save_dir, f"wefax_{stamp}.png")
        raw_view = self._wefax_buf[: self._wefax_rows]
        if self._wefax_phase:
            view = np.ascontiguousarray(np.roll(raw_view, -self._wefax_phase, axis=1))
        else:
            view = np.ascontiguousarray(raw_view)
        h, w = view.shape
        qimg = QImage(view.data, w, h, w, QImage.Format_Grayscale8).copy()
        if qimg.save(path, "PNG"):
            self.log_message.emit(f"Saved WEFAX PNG: {path}")

    # ------------------------------------------------------------------
    # SSTV Handlers
    # ------------------------------------------------------------------
    def _on_sstv_toggled(self, enabled: bool) -> None:
        self.dsp.sstv.set_enabled(enabled)
        self.active_changed.emit(self.is_any_enabled())

    def _on_sstv_manual_start(self) -> None:
        mode_name = self.sstv_mode_combo.currentData() or "Martin M1"
        if not self.sstv_enable_chk.isChecked():
            self.sstv_enable_chk.setChecked(True)
        self.dsp.sstv.force_mode(mode_name)

    def _preset_sstv(self, freq_hz: int, mod: str, low_cut: int, high_cut: int) -> None:
        self.tabs.setCurrentIndex(1)
        self.sstv_enable_chk.setChecked(True)
        self.tune_requested.emit(freq_hz, mod, low_cut, high_cut)

    def _on_sstv_start(self, mode_name: str, w: int, h: int) -> None:
        self._sstv_mode_name = mode_name
        self._sstv_w = w
        self._sstv_h = h
        self._sstv_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        self._sstv_dirty_count = 0
        self._render_sstv()

    def _on_sstv_row(self, row_idx: int, rgb: np.ndarray) -> None:
        if 0 <= row_idx < self._sstv_h and rgb.shape[0] == self._sstv_w:
            self._sstv_rgb[row_idx] = rgb
            self._sstv_dirty_count += 1
            if self._sstv_dirty_count >= 2 or row_idx == self._sstv_h - 1:
                self._sstv_dirty_count = 0
                self._render_sstv()

    def _render_sstv(self) -> None:
        h, w, _ = self._sstv_rgb.shape
        qimg = QImage(self._sstv_rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
        avail_h = max(160, self.sstv_img_lbl.height() - 4)
        pix = QPixmap.fromImage(qimg).scaledToHeight(avail_h, Qt.SmoothTransformation)
        self.sstv_img_lbl.setText("")
        self.sstv_img_lbl.setPixmap(pix)

    def _clear_sstv(self) -> None:
        self._sstv_rgb.fill(0)
        self.sstv_img_lbl.setPixmap(QPixmap())
        self.sstv_img_lbl.setText("Waiting for VIS header...")
        self.sstv_status_lbl.setText("Waiting for VIS header...")
        self.dsp.sstv.reset()

    def _save_sstv_png(self) -> None:
        os.makedirs(self._save_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = self._sstv_mode_name.replace(" ", "_")
        path = os.path.join(self._save_dir, f"sstv_{tag}_{stamp}.png")
        h, w, _ = self._sstv_rgb.shape
        qimg = QImage(self._sstv_rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
        if qimg.save(path, "PNG"):
            self.log_message.emit(f"Saved SSTV PNG: {path}")

    # ------------------------------------------------------------------
    # RTTY / NAVTEX Handlers
    # ------------------------------------------------------------------
    def _on_fsk_tone_changed(self, hz: int) -> None:
        self.fsk_tone_lbl.setText(f"{hz} Hz")
        self._sync_fsk_state()

    def _sync_fsk_state(self) -> None:
        enabled = self.fsk_enable_chk.isChecked()
        kind, baud, shift = self.fsk_mode_combo.currentData()
        tone = float(self.fsk_tone_slider.value())
        rev = self.fsk_rev_chk.isChecked()

        if kind == "navtex":
            self.dsp.rtty.set_enabled(False)
            self.dsp.navtex.configure(center_hz=tone, reverse=rev)
            self.dsp.navtex.set_enabled(enabled)
            if enabled and not self.fsk_status_lbl.text():
                self.fsk_status_lbl.setText("NAVTEX searching sync...")
        else:
            self.dsp.navtex.set_enabled(False)
            self.dsp.rtty.configure(baud=baud, shift_hz=shift, center_hz=tone, reverse=rev)
            self.dsp.rtty.set_enabled(enabled)
            self.fsk_status_lbl.setText(f"RTTY {baud:g}/{shift:g} Hz" if enabled else "")

        self.active_changed.emit(self.is_any_enabled())

    def _preset_fsk(
        self, mode_idx: int, tone_hz: int, dial_hz: int, half_bw: int, reverse: bool = False
    ) -> None:
        self.tabs.setCurrentIndex(2)
        self.fsk_mode_combo.setCurrentIndex(mode_idx)
        self.fsk_tone_slider.setValue(tone_hz)
        self.fsk_rev_chk.setChecked(reverse)
        self.fsk_enable_chk.setChecked(True)
        self._sync_fsk_state()
        lo = max(150, tone_hz - half_bw)
        hi = min(3200, tone_hz + half_bw)
        self.tune_requested.emit(dial_hz, "usb", lo, hi)

    def _append_fsk_text(self, text: str) -> None:
        self.fsk_text.moveCursor(QTextCursor.End)
        self.fsk_text.insertPlainText(text)
        self.fsk_text.moveCursor(QTextCursor.End)

    # ------------------------------------------------------------------
    # PSK31 / PSK63 Handlers
    # ------------------------------------------------------------------
    def _on_psk_toggled(self, enabled: bool) -> None:
        self.dsp.psk.set_enabled(enabled)
        if not enabled:
            self.psk_snr_lbl.setText("SNR: --")
        self.active_changed.emit(self.is_any_enabled())

    def _on_psk_auto_toggled(self, auto: bool) -> None:
        self.psk_pitch_slider.setEnabled(not auto)
        self.dsp.psk.configure(auto_pitch=auto)

    def _on_psk_pitch_changed(self, hz: int) -> None:
        self.psk_pitch_lbl.setText(f"{hz} Hz")
        self.dsp.psk.configure(pitch_hz=float(hz))

    def _preset_psk(self, dial_hz: int) -> None:
        self.tabs.setCurrentIndex(3)
        self.psk_enable_chk.setChecked(True)
        self.tune_requested.emit(dial_hz, "usb", 300, 2700)

    def _append_psk_text(self, text: str) -> None:
        self.psk_text.moveCursor(QTextCursor.End)
        self.psk_text.insertPlainText(text)
        self.psk_text.moveCursor(QTextCursor.End)

    # ------------------------------------------------------------------
    # APRS / DSC Handlers
    # ------------------------------------------------------------------
    def _on_dsc_tone_changed(self, hz: int) -> None:
        self.dsc_tone_lbl.setText(f"{hz} Hz")
        self._sync_pkt_state()

    def _sync_pkt_state(self) -> None:
        enabled = self.pkt_enable_chk.isChecked()
        kind = self.pkt_mode_combo.currentData()
        is_dsc = (kind == "dsc")
        self.dsc_tone_slider.setEnabled(is_dsc)
        self.dsc_rev_chk.setEnabled(is_dsc)

        if is_dsc:
            self.dsp.aprs.set_enabled(False)
            self.dsp.dsc.configure(center_hz=float(self.dsc_tone_slider.value()), reverse=self.dsc_rev_chk.isChecked())
            self.dsp.dsc.set_enabled(enabled)
            if enabled and not self.pkt_status_lbl.text():
                self.pkt_status_lbl.setText("DSC waiting for phasing...")
        else:
            self.dsp.dsc.set_enabled(False)
            self.dsp.aprs.set_enabled(enabled)
            self.pkt_status_lbl.setText("APRS 1200 listening..." if enabled else "")

        self.active_changed.emit(self.is_any_enabled())

    def _preset_aprs_dsc(self, kind: str, dial_hz: int, mod: str, lo: int, hi: int) -> None:
        self.tabs.setCurrentIndex(4)
        idx = self.pkt_mode_combo.findData(kind)
        if idx >= 0:
            self.pkt_mode_combo.setCurrentIndex(idx)
        if kind == "dsc":
            self.dsc_tone_slider.setValue(1700)
            self.dsc_rev_chk.setChecked(False)
        self.pkt_enable_chk.setChecked(True)
        self._sync_pkt_state()
        self.tune_requested.emit(dial_hz, mod, lo, hi)

    def _append_pkt_line(self, line: str) -> None:
        self.pkt_text.appendPlainText(line)
