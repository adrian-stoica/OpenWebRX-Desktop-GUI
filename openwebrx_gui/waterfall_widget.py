"""Interactive 60 FPS RF Waterfall, Spectrum, Frequency Scale & EiBi Bookmark Widget."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QToolTip, QWidget


_LUT_SIZE = 1024


def _build_lut(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Interpolate RGB stops into a (1024,) uint32 Format_RGB32 (0xFFRRGGBB) LUT."""
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    rs = np.array([s[1][0] for s in stops], dtype=np.float32)
    gs = np.array([s[1][1] for s in stops], dtype=np.float32)
    bs = np.array([s[1][2] for s in stops], dtype=np.float32)
    grid = np.linspace(0.0, 1.0, _LUT_SIZE, dtype=np.float32)
    r = np.clip(np.interp(grid, xs, rs), 0, 255).astype(np.uint32)
    g = np.clip(np.interp(grid, xs, gs), 0, 255).astype(np.uint32)
    b = np.clip(np.interp(grid, xs, bs), 0, 255).astype(np.uint32)
    return (np.uint32(0xFF000000) | (r << np.uint32(16)) | (g << np.uint32(8)) | b).astype(np.uint32)


COLORMAPS: dict[str, np.ndarray] = {
    "SDR# Classic": _build_lut([
        (0.00, (0, 0, 12)),
        (0.16, (0, 10, 62)),
        (0.34, (0, 46, 145)),
        (0.52, (12, 132, 220)),
        (0.68, (64, 226, 248)),
        (0.80, (250, 238, 60)),
        (0.91, (245, 78, 18)),
        (1.00, (255, 255, 255)),
    ]),
    "SDR# Dark HD": _build_lut([
        (0.00, (2, 4, 10)),
        (0.24, (4, 15, 50)),
        (0.45, (10, 66, 170)),
        (0.64, (28, 182, 244)),
        (0.79, (250, 232, 55)),
        (0.91, (255, 90, 20)),
        (1.00, (255, 255, 255)),
    ]),
    "Default (OpenWebRX)": _build_lut([
        (0.00, (0, 0, 0)),
        (0.18, (10, 20, 90)),
        (0.38, (25, 80, 185)),
        (0.58, (35, 185, 220)),
        (0.76, (240, 230, 50)),
        (0.90, (250, 110, 20)),
        (1.00, (255, 255, 255)),
    ]),
    "Google Turbo": _build_lut([
        (0.00, (48, 18, 59)),
        (0.15, (68, 85, 196)),
        (0.32, (40, 166, 224)),
        (0.50, (70, 224, 130)),
        (0.68, (212, 226, 52)),
        (0.84, (251, 126, 33)),
        (1.00, (122, 4, 3)),
    ]),
    "Viridis": _build_lut([
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ]),
    "Inferno": _build_lut([
        (0.00, (0, 0, 4)),
        (0.25, (87, 16, 110)),
        (0.50, (188, 55, 84)),
        (0.75, (249, 142, 9)),
        (1.00, (252, 255, 164)),
    ]),
    "Deep Ocean": _build_lut([
        (0.00, (4, 8, 18)),
        (0.35, (10, 42, 96)),
        (0.65, (24, 150, 196)),
        (0.85, (150, 235, 250)),
        (1.00, (255, 255, 255)),
    ]),
    "Grayscale": _build_lut([
        (0.00, (0, 0, 0)),
        (1.00, (255, 255, 255)),
    ]),
}


class WaterfallWidget(QWidget):
    """Combined EiBi Bookmark Ribbon + Frequency Scale + Spectrum + Scrolling Waterfall."""

    frequency_selected = Signal(int)  # absolute Hz
    passband_changed = Signal(int, int)  # low_cut, high_cut
    bookmark_clicked = Signal(dict)  # bookmark dict
    step_requested = Signal(int)  # -1 or +1 (left-click < >)
    sidestep_requested = Signal(int)  # -1 or +1 (right-click < >)
    cursor_freq_changed = Signal(int)  # Hz under mouse
    scan_requested = Signal(int)  # -1 or +1 (2 rapid 6+-click bursts in same direction)
    scan_speed_boost_requested = Signal()  # 2 more rapid bursts in same direction while scanning
    scan_cancel_requested = Signal()  # emitted on click / opposite scroll while scan is active

    BOOKMARK_H = 30
    SCALE_H = 34
    SPECTRUM_H = 115
    SIDE_BTN_W = 28

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumHeight(340)

        # RF state
        self.center_freq: int = 7350000
        self.bandwidth: int = 2048000
        self.offset_freq: int = 0
        self.low_cut: int = -4000
        self.high_cut: int = 4000
        self.passband_locked: bool = False

        # Waterfall display state
        self.wf_min_db: float = -88.0
        self.wf_max_db: float = -20.0
        self.wf_gamma: float = 1.35
        self.wf_smooth: float = 0.35
        self.colormap_name: str = "SDR# Classic"
        self._lut: np.ndarray = COLORMAPS[self.colormap_name]
        self._active_lut: np.ndarray = self._lut
        self._rebuild_gamma_lut()
        self.show_spectrum: bool = True
        self.show_peak_hold: bool = True
        self.show_bookmarks: bool = True

        # Zoom & Pan (view_start..view_end in [0.0, 1.0] fraction of full bandwidth)
        self._view_start: float = 0.0
        self._view_end: float = 1.0

        # FFT / Waterfall zero-copy RGB32 mipmap ring buffers (zero rebuild on zoom/pan!)
        self._fft_size: int = 4096
        self._last_fft: Optional[np.ndarray] = None
        self._wf_ema: Optional[np.ndarray] = None
        self._spec_target: Optional[np.ndarray] = None
        self._spec_display: Optional[np.ndarray] = None
        self._spec_peak: Optional[np.ndarray] = None
        self._wf_rows: int = 1024
        self._head: int = 0  # index of newest row in circular buffers
        self._hist_count: int = 0  # number of valid rows stored (0.._wf_rows)
        self._mip_widths: list[int] = []
        self._mip_db: list[np.ndarray] = []
        self._mip_u32: list[np.ndarray] = []
        self._mip_qimg: list[QImage] = []
        self._mip_valid: list[int] = []
        self._last_mip_lvl: int = 0
        self._alloc_mipmaps(self._wf_rows, self._fft_size)

        # Fast pure-NumPy HiDPI RGB32 spectrum surface (sub-pixel AA at 120+ FPS, zero Qt path lag)
        self._spec_w: int = 0
        self._spec_h: int = 0
        self._spec_u32: Optional[np.ndarray] = None
        self._spec_bgra: Optional[np.ndarray] = None
        self._spec_qimg: Optional[QImage] = None
        self._spec_grad_col: Optional[np.ndarray] = None
        self._spec_ys_grid: Optional[np.ndarray] = None
        self._spec_xs_idx: Optional[np.ndarray] = None

        # Smooth 60 FPS interpolation state (sub-pixel scroll + eased spectrum)
        self._last_fft_ts: float = 0.0
        self._fft_dt_ema: float = 1.0 / 15.0  # adapted live to server fft_fps
        self._last_tick_ts: float = time.monotonic()
        self._anim_timer = QTimer(self)
        self._anim_timer.setTimerType(Qt.PreciseTimer)
        self._anim_timer.setInterval(16)  # ~60 FPS
        self._anim_timer.timeout.connect(self._on_anim_tick)

        # Bookmarks & bands + WFM RDS ribbon state
        self._server_bookmarks: list[dict] = []
        self._dial_bookmarks: list[dict] = []
        self._bookmark_rects: list[tuple[QRect, dict]] = []
        self._rds_mode: bool = False
        self._rds_station: str = ""
        self._rds_text: str = ""
        self._rds_meta: str = ""

        # Mouse interaction state
        self._drag_mode: Optional[str] = None  # 'pan_or_click' | 'low_cut' | 'high_cut' | 'pan'
        self._drag_start_x: float = 0.0
        self._drag_moved: bool = False
        self._drag_start_view: tuple[float, float] = (0.0, 1.0)
        self._hover_freq: Optional[int] = None
        self._hover_passband_bar: bool = False

        # Rapid 2-burst scroll auto-scan trigger & visual scan sweep state
        self._wheel_acc: int = 0
        self._last_wheel_ts: float = 0.0
        self._last_wheel_dir: int = 0
        self._cur_burst_start: float = 0.0
        self._cur_burst_count: int = 0
        self._cur_burst_qualified: bool = False
        self._scroll_bursts: list[float] = []
        self._scan_active: bool = False
        self._scan_dir: int = 0
        self._scan_cursor_freq: Optional[int] = None
        self._scan_speed_sps: int = 10
        self._scan_boost_ready_ts: float = 0.0

        self._font_small = QFont("Segoe UI", 8)
        self._font_scale = QFont("Consolas", 8)
        self._font_rds_station = QFont("Segoe UI", 10, QFont.Bold)
        self._font_rds_text = QFont("Segoe UI", 9)
        self._font_rds_meta = QFont("Consolas", 8)

    # ------------------------------------------------------------------
    # Public setters
    # ------------------------------------------------------------------
    def set_rf_params(self, center_freq: int, bandwidth: int) -> None:
        changed = (center_freq != self.center_freq) or (bandwidth != self.bandwidth)
        self.center_freq = int(center_freq)
        self.bandwidth = max(1000, int(bandwidth))
        if changed:
            self._wf_ema = None
            self._spec_target = None
            self._spec_display = None
            self._spec_peak = None
            self.update()

    def set_demod(self, offset_freq: int, low_cut: int, high_cut: int) -> None:
        self.offset_freq = int(offset_freq)
        self.low_cut = int(low_cut)
        self.high_cut = int(high_cut)
        self.update()

    def set_passband_locked(self, locked: bool) -> None:
        self.passband_locked = bool(locked)
        if self.passband_locked:
            self._hover_passband_bar = False
            if self._drag_mode in ("low_cut", "high_cut"):
                self._drag_mode = None
        self.update()

    def set_levels(self, min_db: float, max_db: float) -> None:
        self.wf_min_db = float(min_db)
        self.wf_max_db = max(self.wf_min_db + 5.0, float(max_db))
        self._invalidate_mip_colors()
        self.update()

    def _rebuild_gamma_lut(self) -> None:
        """Pre-bake contrast/gamma curve into the 1024-entry RGB32 LUT (zero per-frame overhead)."""
        if abs(self.wf_gamma - 1.0) < 1e-3:
            self._active_lut = self._lut
            return
        g = np.linspace(0.0, 1.0, _LUT_SIZE, dtype=np.float32)
        idx = np.clip(
            np.round(np.power(g, self.wf_gamma) * (_LUT_SIZE - 1)).astype(np.int32),
            0,
            _LUT_SIZE - 1,
        )
        self._active_lut = self._lut[idx]

    def set_gamma(self, gamma: float) -> None:
        self.wf_gamma = max(0.4, min(3.0, float(gamma)))
        self._rebuild_gamma_lut()
        self._invalidate_mip_colors()
        self.update()

    def set_smoothing(self, smooth: float) -> None:
        self.wf_smooth = max(0.0, min(0.9, float(smooth)))
        if self.wf_smooth <= 0.01:
            self._wf_ema = None

    def auto_level(self) -> tuple[float, float]:
        if self._last_fft is None or self._last_fft.size == 0:
            return self.wf_min_db, self.wf_max_db
        p20 = float(np.percentile(self._last_fft, 20))
        p99 = float(np.percentile(self._last_fft, 99.6))
        lo = round(p20 - 1.5, 1)
        hi = round(max(lo + 42.0, p99 + 6.0), 1)
        self.set_levels(lo, hi)
        return lo, hi

    def set_colormap(self, name: str) -> None:
        if name in COLORMAPS:
            self.colormap_name = name
            self._lut = COLORMAPS[name]
            self._rebuild_gamma_lut()
            self._invalidate_mip_colors()
            self.update()

    def set_show_spectrum(self, show: bool) -> None:
        self.show_spectrum = bool(show)
        self.update()

    def set_show_peak_hold(self, show: bool) -> None:
        self.show_peak_hold = bool(show)
        if not show:
            self._spec_peak = None
        self.update()

    def set_show_bookmarks(self, show: bool) -> None:
        self.show_bookmarks = bool(show)
        self.update()

    def set_rds_mode(self, enabled: bool) -> None:
        en = bool(enabled)
        if en != self._rds_mode:
            self._rds_mode = en
            if not en:
                self._rds_station = ""
                self._rds_text = ""
                self._rds_meta = ""
            self.update()

    def set_rds_info(self, station: str = "", radiotext: str = "", meta: str = "") -> None:
        self._rds_station = str(station or "").strip()
        self._rds_text = str(radiotext or "").strip()
        self._rds_meta = str(meta or "").strip()
        self.update()

    def reset_zoom(self) -> None:
        self._view_start = 0.0
        self._view_end = 1.0
        self.update()

    def center_view_on(self, freq_hz: int) -> None:
        """Center the current zoom window horizontally on freq_hz (preserving zoom level)."""
        v_span = max(1.0 / 32.0, min(1.0, self._view_end - self._view_start))
        if v_span >= 0.999:
            self._view_start = 0.0
            self._view_end = 1.0
        else:
            f_min = self.center_freq - self.bandwidth * 0.5
            frac = (float(freq_hz) - f_min) / max(1.0, float(self.bandwidth))
            new_v0 = max(0.0, min(1.0 - v_span, frac - 0.5 * v_span))
            self._view_start = new_v0
            self._view_end = new_v0 + v_span
        self.update()

    def set_scan_state(
        self,
        active: bool,
        direction: int = 0,
        cursor_freq: Optional[int] = None,
        speed_sps: Optional[int] = None,
    ) -> None:
        self._scan_active = bool(active)
        self._scan_dir = int(direction) if active else 0
        self._scan_cursor_freq = int(cursor_freq) if (active and cursor_freq is not None) else None
        if speed_sps is not None:
            self._scan_speed_sps = int(speed_sps)
        if not active:
            self._scroll_bursts.clear()
            self._cur_burst_count = 0
            self._cur_burst_qualified = False
            self._scan_boost_ready_ts = 0.0
            self._scan_speed_sps = 10
        self.update()

    def ensure_freq_visible(self, freq_hz: int, scan_dir: int = 0) -> None:
        """Keep freq_hz inside the visible zoom window.

        When scan_dir != 0 (scanning or fine tuning while zoomed in), reaching the very
        edge (< 0.8% from border) turns to the next page with a 10% safety overlap so
        edge signals remain reachable and never ping-pong across pages.
        """
        v_span = self._view_end - self._view_start
        if v_span >= 0.999:
            return
        f_min = self.center_freq - self.bandwidth * 0.5
        frac = (float(freq_hz) - f_min) / max(1.0, float(self.bandwidth))
        if scan_dir > 0:
            if frac > self._view_end - v_span * 0.008 or frac < self._view_start:
                new_v0 = max(0.0, min(1.0 - v_span, frac - v_span * 0.10))
                self._view_start = new_v0
                self._view_end = new_v0 + v_span
                self.update()
            return
        if scan_dir < 0:
            if frac < self._view_start + v_span * 0.008 or frac > self._view_end:
                new_v0 = max(0.0, min(1.0 - v_span, frac - v_span * 0.90))
                self._view_start = new_v0
                self._view_end = new_v0 + v_span
                self.update()
            return
        pad = v_span * 0.01
        if frac < self._view_start + pad or frac > self._view_end - pad:
            new_v0 = max(0.0, min(1.0 - v_span, frac - 0.5 * v_span))
            self._view_start = new_v0
            self._view_end = new_v0 + v_span
            self.update()

    def find_next_snr_signal(
        self,
        from_freq: int,
        direction: int,
        snr_threshold_db: float = 12.0,
        skip_hz: int = 5500,
        snap_1khz: bool = False,
    ) -> Optional[tuple[int, float]]:
        """Scan current FFT in `direction` (+1 up / -1 down) for the next transmission
        whose local SNR (above rolling local noise floor) >= snr_threshold_db.
        Returns (refined_freq_hz, peak_snr_db) or None if nothing found in current window.
        """
        fft = self._spec_target if self._spec_target is not None else self._last_fft
        if fft is None or fft.size < 64 or direction == 0:
            return None

        n = int(fft.size)
        f_min = self.center_freq - self.bandwidth * 0.5
        hz_per_bin = self.bandwidth / float(n)

        # Rolling local noise floor (25th percentile over ~32 blocks -> immune to sloped HF noise floors)
        n_blocks = max(8, min(32, n // 128))
        b_edges = np.linspace(0, n, n_blocks + 1, dtype=np.int32)
        b_centers = np.empty(n_blocks, dtype=np.float32)
        b_floors = np.empty(n_blocks, dtype=np.float32)
        for i in range(n_blocks):
            b0, b1 = int(b_edges[i]), int(b_edges[i + 1])
            b_centers[i] = 0.5 * (b0 + b1 - 1)
            b_floors[i] = float(np.percentile(fft[b0:b1], 25))
        local_floor = np.interp(np.arange(n, dtype=np.float32), b_centers, b_floors).astype(np.float32)
        snr = fft - local_floor

        # Skip only outermost 1% edge roll-off so edge signals remain scannable
        margin = max(4, int(n * 0.01))
        lo_bin = margin
        hi_bin = n - margin - 1

        start_f = from_freq + direction * max(2000, int(skip_hz))
        start_bin = int(round((start_f - f_min) / hz_per_bin))
        if direction > 0:
            if start_bin > hi_bin:
                return None
            scan_lo = max(lo_bin, start_bin)
            scan_hi = hi_bin
        else:
            if start_bin < lo_bin:
                return None
            scan_lo = lo_bin
            scan_hi = min(hi_bin, start_bin)
        if scan_lo >= scan_hi:
            return None

        above = np.flatnonzero(snr[scan_lo : scan_hi + 1] >= snr_threshold_db)
        if above.size == 0:
            return None
        above = above + scan_lo

        # Group nearby above-threshold bins into signal clusters (bridge <=2-bin dips ~500 Hz)
        gap_bins = max(2, int(round(500.0 / max(1.0, hz_per_bin))))
        splits = np.flatnonzero(np.diff(above) > gap_bins) + 1
        groups = np.split(above, splits)
        if direction < 0:
            groups = groups[::-1]

        for grp in groups:
            c0 = int(grp[0])
            c1 = int(grp[-1])
            seg_snr = snr[c0 : c1 + 1]
            peak_off = int(np.argmax(seg_snr))
            peak_bin = c0 + peak_off
            peak_snr = float(seg_snr[peak_off])
            width_bins = c1 - c0 + 1

            # Reject random 1-bin noise blips while still catching strong sharp CW/carrier spikes
            if width_bins < 2 and peak_snr < (snr_threshold_db + 3.0):
                continue

            # Sub-bin peak refinement: parabolic peak for sharp carriers, power centroid for flat-top SSB/FM
            if (peak_snr - float(np.mean(seg_snr)) >= 3.5 or width_bins <= 5) and 0 < peak_bin < (n - 1):
                y0 = float(fft[peak_bin - 1])
                y1 = float(fft[peak_bin])
                y2 = float(fft[peak_bin + 1])
                denom = y0 - 2.0 * y1 + y2
                delta_k = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
                delta_k = max(-0.5, min(0.5, delta_k))
                k_exact = float(peak_bin) + delta_k
            else:
                ks = np.arange(c0, c1 + 1, dtype=np.float64)
                w_lin = np.power(10.0, np.clip(seg_snr, 0.0, 60.0) / 10.0)
                k_exact = float(np.sum(ks * w_lin) / max(1e-12, float(np.sum(w_lin))))

            hit_freq = f_min + k_exact * hz_per_bin
            if snap_1khz:
                f_1k = round(hit_freq / 1000.0) * 1000.0
                if abs(hit_freq - f_1k) <= 240.0:
                    hit_freq = f_1k
                else:
                    hit_freq = round(hit_freq / 100.0) * 100.0
            else:
                hit_freq = round(hit_freq / 50.0) * 50.0

            return int(hit_freq), peak_snr

        return None

    def clear_waterfall(self) -> None:
        for db_arr, u32_arr in zip(self._mip_db, self._mip_u32):
            db_arr.fill(-140.0)
            u32_arr.fill(np.uint32(0xFF0E1117))
        self._head = 0
        self._hist_count = 0
        self._mip_valid = [0] * len(self._mip_u32)
        self._wf_ema = None
        self._spec_target = None
        self._spec_display = None
        self._spec_peak = None
        self._last_fft = None
        self._last_fft_ts = 0.0
        self.update()

    def set_bookmarks(self, items: list[dict], source: str) -> None:
        if source == "server":
            self._server_bookmarks = items
        else:
            self._dial_bookmarks = items
        self.update()

    # ------------------------------------------------------------------
    # Zero-Rebuild RGB32 Mipmap Ring Buffer & Fast Spectrum Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_mip_widths(fft_size: int) -> list[int]:
        widths = [fft_size]
        w = fft_size
        while w >= 2048 and (w % 2 == 0):
            w //= 2
            widths.append(w)
        return widths

    def _alloc_mipmaps(self, rows: int, fft_size: int) -> None:
        self._wf_rows = int(rows)
        self._fft_size = int(fft_size)
        self._mip_widths = self._build_mip_widths(self._fft_size)
        self._mip_db = [np.full((self._wf_rows, mw), -140.0, dtype=np.float32) for mw in self._mip_widths]
        self._mip_u32 = [np.full((self._wf_rows, mw), np.uint32(0xFF0E1117), dtype=np.uint32) for mw in self._mip_widths]
        self._mip_qimg = [
            QImage(arr.data, mw, self._wf_rows, mw * 4, QImage.Format_RGB32)
            for arr, mw in zip(self._mip_u32, self._mip_widths)
        ]
        self._mip_valid = [0] * len(self._mip_widths)
        self._last_mip_lvl = min(self._last_mip_lvl, len(self._mip_widths) - 1)

    def _invalidate_mip_colors(self) -> None:
        self._mip_valid = [0] * len(self._mip_widths)

    def _ensure_wf_rows(self, target_h: int) -> None:
        needed_rows = min(4096, max(self._wf_rows, int(target_h) + 64))
        if needed_rows <= self._wf_rows:
            return
        old_rows = self._wf_rows
        cnt = min(self._hist_count, old_rows)
        head = self._head
        first = min(cnt, old_rows - head) if cnt > 0 else 0
        rem = cnt - first if cnt > 0 else 0

        new_db_list: list[np.ndarray] = []
        new_u32_list: list[np.ndarray] = []
        new_qimg_list: list[QImage] = []
        for mw, old_db, old_u32 in zip(self._mip_widths, self._mip_db, self._mip_u32):
            ndb = np.full((needed_rows, mw), -140.0, dtype=np.float32)
            nu32 = np.full((needed_rows, mw), np.uint32(0xFF0E1117), dtype=np.uint32)
            if cnt > 0:
                ndb[:first] = old_db[head : head + first]
                nu32[:first] = old_u32[head : head + first]
                if rem > 0:
                    ndb[first : first + rem] = old_db[:rem]
                    nu32[first : first + rem] = old_u32[:rem]
            new_db_list.append(ndb)
            new_u32_list.append(nu32)
            new_qimg_list.append(QImage(nu32.data, mw, needed_rows, mw * 4, QImage.Format_RGB32))

        self._mip_db = new_db_list
        self._mip_u32 = new_u32_list
        self._mip_qimg = new_qimg_list
        self._wf_rows = needed_rows
        self._head = 0
        self._hist_count = cnt

    def _select_mip_level(self, phys_w: int) -> int:
        """Pick the coarsest peak-preserving mipmap level that still exceeds physical pixel density."""
        view_span = max(1e-6, self._view_end - self._view_start)
        chosen = 0
        for lvl, mw in enumerate(self._mip_widths):
            if view_span * mw >= phys_w * 0.85:
                chosen = lvl
            else:
                break
        return chosen

    def _recolor_mip_level(self, lvl: int, max_vis_rows: int) -> None:
        """Vectorized LUT32 recoloring of a single mipmap level (only on Min/Max/Contrast/Theme change)."""
        count = min(self._hist_count, self._wf_rows, max(1, max_vis_rows))
        if count <= 0:
            self._mip_valid[lvl] = 0
            return
        db_arr = self._mip_db[lvl]
        u32_arr = self._mip_u32[lvl]
        lo = self.wf_min_db
        scale = float(_LUT_SIZE - 1) / max(1.0, self.wf_max_db - lo)
        lut = self._active_lut
        head = self._head
        first = min(count, self._wf_rows - head)
        idx1 = np.clip((db_arr[head : head + first] - lo) * scale, 0.0, float(_LUT_SIZE - 1)).astype(np.int32)
        u32_arr[head : head + first] = lut[idx1]
        rem = count - first
        if rem > 0:
            idx2 = np.clip((db_arr[:rem] - lo) * scale, 0.0, float(_LUT_SIZE - 1)).astype(np.int32)
            u32_arr[:rem] = lut[idx2]
        self._mip_valid[lvl] = count

    def _ensure_spec_surface(self, phys_w: int, phys_h: int) -> None:
        phys_w = max(16, int(phys_w))
        phys_h = max(16, int(phys_h))
        if phys_w == self._spec_w and phys_h == self._spec_h and self._spec_u32 is not None:
            return
        self._spec_w = phys_w
        self._spec_h = phys_h
        self._spec_u32 = np.empty((phys_h, phys_w), dtype=np.uint32)
        self._spec_bgra = self._spec_u32.view(np.uint8).reshape(phys_h, phys_w, 4)
        self._spec_qimg = QImage(self._spec_u32.data, phys_w, phys_h, phys_w * 4, QImage.Format_RGB32)
        self._spec_ys_grid = np.arange(phys_h, dtype=np.int32)[:, None]
        self._spec_xs_idx = np.arange(phys_w, dtype=np.int32)
        grad = np.empty((phys_h, 1), dtype=np.uint32)
        for y in range(phys_h):
            t = y / max(1.0, float(phys_h - 1))
            # SDR#-style vivid cyan-to-deep-cobalt spectrum fill blended onto #0c1018
            if t < 0.55:
                u = t / 0.55
                a = 0.56 * (1.0 - u) + 0.34 * u
                cr = 96.0 * (1.0 - u) + 37.0 * u
                cg = 220.0 * (1.0 - u) + 130.0 * u
                cb = 255.0 * (1.0 - u) + 235.0 * u
            else:
                u = (t - 0.55) / 0.45
                a = 0.34 * (1.0 - u) + 0.10 * u
                cr = 37.0 * (1.0 - u) + 15.0 * u
                cg = 130.0 * (1.0 - u) + 36.0 * u
                cb = 235.0 * (1.0 - u) + 110.0 * u
            r = int(round(12.0 * (1.0 - a) + cr * a))
            g = int(round(16.0 * (1.0 - a) + cg * a))
            b = int(round(24.0 * (1.0 - a) + cb * a))
            grad[y, 0] = np.uint32(0xFF000000 | (r << 16) | (g << 8) | b)
        self._spec_grad_col = grad

    @staticmethod
    def _draw_aa_curve_u32(
        buf_u32: np.ndarray,
        buf_bgra: np.ndarray,
        ys_grid: np.ndarray,
        xs_idx: np.ndarray,
        ys_f: np.ndarray,
        color_bgr: tuple[int, int, int],
        half_w: float,
        max_alpha: float = 1.0,
    ) -> None:
        """Vectorized Xiaolin Wu sub-pixel anti-aliased stroke (zero Python loops, 100% smooth!)."""
        h = buf_u32.shape[0]
        y_next = np.empty_like(ys_f)
        y_next[:-1] = ys_f[1:]
        y_next[-1] = ys_f[-1]
        y_lo = np.minimum(ys_f, y_next)
        y_hi = np.maximum(ys_f, y_next)
        c0, c1, c2 = color_bgr

        steep_mask = (y_hi - y_lo) > 2.5
        has_steep = bool(np.any(steep_mask))

        # 1. Steep vertical spikes: fill solid interior vectorized, then AA blend top/bottom caps
        if has_steep:
            lo_i = np.ceil(y_lo).astype(np.int32)
            hi_i = np.floor(y_hi).astype(np.int32)
            core = steep_mask[None, :] & (ys_grid >= lo_i[None, :]) & (ys_grid <= hi_i[None, :])
            if max_alpha >= 0.99:
                col_u32 = np.uint32(0xFF000000 | (c2 << 16) | (c1 << 8) | c0)
                buf_u32[core] = col_u32
            else:
                ia = 1.0 - max_alpha
                dst = buf_bgra[core]
                buf_bgra[core, 0] = (dst[:, 0] * ia + c0 * max_alpha).astype(np.uint8)
                buf_bgra[core, 1] = (dst[:, 1] * ia + c1 * max_alpha).astype(np.uint8)
                buf_bgra[core, 2] = (dst[:, 2] * ia + c2 * max_alpha).astype(np.uint8)

            sx = xs_idx[steep_mask]
            s_lo = y_lo[steep_mask]
            s_hi = y_hi[steep_mask]
            top_base = lo_i[steep_mask]
            bot_base = hi_i[steep_mask]
            for ry_arr, ref_lo, ref_hi in (
                (top_base - 2, s_lo, s_hi),
                (top_base - 1, s_lo, s_hi),
                (bot_base + 1, s_lo, s_hi),
                (bot_base + 2, s_lo, s_hi),
            ):
                valid = (ry_arr >= 0) & (ry_arr < h)
                if not np.any(valid):
                    continue
                ry_v = ry_arr[valid]
                dist = np.maximum(0.0, np.maximum(ref_lo[valid] - ry_v, ry_v - ref_hi[valid]))
                cov = np.clip(half_w - dist, 0.0, 1.0) * max_alpha
                m = cov > 0.015
                if np.any(m):
                    rx_m = sx[valid][m]
                    ry_m = ry_v[m]
                    a = cov[m]
                    ia = 1.0 - a
                    dst = buf_bgra[ry_m, rx_m]
                    buf_bgra[ry_m, rx_m, 0] = (dst[:, 0] * ia + c0 * a).astype(np.uint8)
                    buf_bgra[ry_m, rx_m, 1] = (dst[:, 1] * ia + c1 * a).astype(np.uint8)
                    buf_bgra[ry_m, rx_m, 2] = (dst[:, 2] * ia + c2 * a).astype(np.uint8)

        # 2. Gentle slopes: exact 5-row sub-pixel coverage around segment midpoint (zero double-blend!)
        gentle_mask = ~steep_mask
        if np.any(gentle_mask):
            gx = xs_idx[gentle_mask]
            g_lo = y_lo[gentle_mask]
            g_hi = y_hi[gentle_mask]
            y_base = np.floor(0.5 * (g_lo + g_hi)).astype(np.int32)
            for dy in (-2, -1, 0, 1, 2):
                ry_arr = y_base + dy
                valid = (ry_arr >= 0) & (ry_arr < h)
                if not np.any(valid):
                    continue
                ry_v = ry_arr[valid]
                dist = np.maximum(0.0, np.maximum(g_lo[valid] - ry_v, ry_v - g_hi[valid]))
                cov = np.clip(half_w - dist, 0.0, 1.0) * max_alpha
                m = cov > 0.015
                if np.any(m):
                    rx_m = gx[valid][m]
                    ry_m = ry_v[m]
                    a = cov[m]
                    ia = 1.0 - a
                    dst = buf_bgra[ry_m, rx_m]
                    buf_bgra[ry_m, rx_m, 0] = (dst[:, 0] * ia + c0 * a).astype(np.uint8)
                    buf_bgra[ry_m, rx_m, 1] = (dst[:, 1] * ia + c1 * a).astype(np.uint8)
                    buf_bgra[ry_m, rx_m, 2] = (dst[:, 2] * ia + c2 * a).astype(np.uint8)

    def _project_rows_db(self, rows_db: np.ndarray, w: int) -> np.ndarray:
        """Project 1D/ND (..., fft_size) dB data to (..., w) float32 using carrier-preserving
        reduction when zoomed out and Catmull-Rom cubic interpolation when zoomed in."""
        n = rows_db.shape[-1]
        f_i0 = self._view_start * n
        f_i1 = self._view_end * n
        vis_bins = f_i1 - f_i0

        if vis_bins > w:
            i0 = max(0, int(math.floor(f_i0)))
            i1 = min(n, max(i0 + 1, int(math.ceil(f_i1))))
            m = i1 - i0
            e = np.clip(
                np.round(np.linspace(f_i0 - i0, f_i1 - i0, w + 1)).astype(np.int32),
                0,
                m,
            )
            starts = np.clip(e[:-1], 0, m - 1)
            end_lim = max(int(starts[-1]) + 1, min(m, int(e[-1])))
            sub = rows_db[..., i0 : i0 + end_lim]
            counts = np.empty(w, dtype=np.int32)
            counts[:-1] = starts[1:] - starts[:-1]
            counts[-1] = sub.shape[-1] - starts[-1]
            if np.all(counts > 0):
                peaks = np.maximum.reduceat(sub, starts, axis=-1)
                means = np.add.reduceat(sub, starts, axis=-1) / counts.astype(np.float32)
                excess = np.clip((peaks - means - 2.0) * 0.22, 0.0, 1.0)
                return means + (peaks - means) * (0.35 + 0.65 * excess)
            return np.maximum.reduceat(sub, starts, axis=-1)

        # Zoomed in: Catmull-Rom cubic spline interpolation (smooth rounded peaks on spectrum)
        k_q = np.linspace(f_i0, f_i1, w, endpoint=False, dtype=np.float32)
        k1 = np.clip(np.floor(k_q).astype(np.int32), 0, n - 1)
        k0 = np.clip(k1 - 1, 0, n - 1)
        k2 = np.clip(k1 + 1, 0, n - 1)
        k3 = np.clip(k1 + 2, 0, n - 1)
        t = (k_q - k1).astype(np.float32)
        y0 = rows_db[..., k0]
        y1 = rows_db[..., k1]
        y2 = rows_db[..., k2]
        y3 = rows_db[..., k3]
        c1 = 0.5 * (y2 - y0)
        c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
        c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
        proj = y1 + t * (c1 + t * (c2 + t * c3))
        lo_bnd = np.minimum(y1, y2) - 1.5
        hi_bnd = np.maximum(y1, y2) + 2.5
        return np.clip(proj, lo_bnd, hi_bnd)

    def _on_anim_tick(self) -> None:
        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self._last_tick_ts))
        self._last_tick_ts = now

        # Auto-stop timer when idle/disconnected to save CPU
        if self._last_fft_ts <= 0.0 or (now - self._last_fft_ts) > 1.5:
            self._anim_timer.stop()
            return

        # Smoothly ease displayed spectrum toward latest target at 60 FPS + gently decay Peak Hold
        if self._spec_target is not None:
            if self._spec_display is None or self._spec_display.size != self._spec_target.size:
                self._spec_display = self._spec_target.copy()
            else:
                alpha = 1.0 - math.exp(-dt / 0.055)
                self._spec_display += alpha * (self._spec_target - self._spec_display)
            if self.show_peak_hold:
                if self._spec_peak is None or self._spec_peak.size != self._spec_target.size:
                    self._spec_peak = self._spec_target.copy()
                else:
                    self._spec_peak = np.maximum(self._spec_target, self._spec_peak - np.float32(5.5 * dt))

        self.update()

    def push_fft(self, fft_db: np.ndarray) -> None:
        if fft_db.size < 16:
            return
        now = time.monotonic()
        if self._last_fft_ts > 0.0:
            raw_dt = now - self._last_fft_ts
            if 0.015 <= raw_dt <= 1.0:
                self._fft_dt_ema = 0.85 * self._fft_dt_ema + 0.15 * raw_dt
        self._last_fft_ts = now

        self._last_fft = fft_db
        if fft_db.size != self._fft_size:
            self._head = 0
            self._hist_count = 0
            self._alloc_mipmaps(self._wf_rows, int(fft_db.size))
            self._wf_ema = None
            self._spec_target = None
            self._spec_display = None
            self._spec_peak = None

        # SDR#-style asymmetric attack/decay temporal smoothing for cleaner waterfall floor
        if self.wf_smooth > 0.01:
            if self._wf_ema is None or self._wf_ema.size != fft_db.size:
                self._wf_ema = fft_db.copy()
            else:
                alpha_dn = max(0.12, 1.0 - self.wf_smooth)
                alpha_up = max(0.75, 1.0 - 0.30 * self.wf_smooth)
                diff = fft_db - self._wf_ema
                alpha = np.where(diff > 0.0, alpha_up, alpha_dn).astype(np.float32)
                self._wf_ema = self._wf_ema + alpha * diff
            wf_row = self._wf_ema
        else:
            self._wf_ema = None
            wf_row = fft_db

        # Update spectrum target (fast attack, smooth release; eased at 60 FPS by timer)
        if self._spec_target is None or self._spec_target.size != fft_db.size:
            self._spec_target = fft_db.copy()
            self._spec_display = fft_db.copy()
            if self.show_peak_hold:
                self._spec_peak = fft_db.copy()
        else:
            self._spec_target = 0.50 * self._spec_target + 0.50 * fft_db
            if self.show_peak_hold:
                if self._spec_peak is None or self._spec_peak.size != fft_db.size:
                    self._spec_peak = fft_db.copy()
                else:
                    self._spec_peak = np.maximum(self._spec_peak, fft_db)

        _, _, _, y_wf = self._layout_y()
        self._ensure_wf_rows(max(1, self.height() - y_wf))

        # Zero-copy circular advance across all peak-preserving RGB32 mipmap levels (~0.12 ms total!)
        self._head = (self._head - 1) % self._wf_rows
        if self._hist_count < self._wf_rows:
            self._hist_count += 1

        head = self._head
        lo = self.wf_min_db
        scale = float(_LUT_SIZE - 1) / max(1.0, self.wf_max_db - lo)
        lut = self._active_lut
        cur = wf_row
        n_lvls = len(self._mip_db)
        for i in range(n_lvls):
            self._mip_db[i][head] = cur
            if self._mip_valid[i] > 0 or self._hist_count == 1 or i == self._last_mip_lvl:
                idx = np.clip((cur - lo) * scale, 0.0, float(_LUT_SIZE - 1)).astype(np.int32)
                self._mip_u32[i][head] = lut[idx]
                self._mip_valid[i] = min(self._hist_count, self._mip_valid[i] + 1)
            if i + 1 < n_lvls:
                pairs = cur.reshape(-1, 2)
                p_max = np.maximum(pairs[:, 0], pairs[:, 1])
                p_avg = 0.5 * (pairs[:, 0] + pairs[:, 1])
                ex = np.clip((p_max - p_avg - 1.5) * 0.28, 0.0, 1.0)
                cur = p_avg + (p_max - p_avg) * (0.40 + 0.60 * ex)

        if not self._anim_timer.isActive():
            self._last_tick_ts = now
            self._anim_timer.start()

        self.update()

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------
    def _visible_freq_range(self) -> tuple[float, float]:
        f_min = self.center_freq - self.bandwidth * 0.5
        v0 = f_min + self._view_start * self.bandwidth
        v1 = f_min + self._view_end * self.bandwidth
        return v0, v1

    def freq_to_x(self, freq_hz: float) -> float:
        v0, v1 = self._visible_freq_range()
        span = max(1.0, v1 - v0)
        return ((freq_hz - v0) / span) * self.width()

    def x_to_freq(self, x: float) -> float:
        v0, v1 = self._visible_freq_range()
        return v0 + (x / max(1, self.width())) * (v1 - v0)

    def _layout_y(self) -> tuple[int, int, int, int]:
        y_bm = 0
        y_scale = self.BOOKMARK_H if (self.show_bookmarks or self._rds_mode) else 0
        y_spec = y_scale + self.SCALE_H
        y_wf = y_spec + (self.SPECTRUM_H if self.show_spectrum else 0)
        return y_bm, y_scale, y_spec, y_wf

    def _left_btn_rect(self) -> QRect:
        _, y_scale, _, _ = self._layout_y()
        return QRect(2, y_scale + 3, self.SIDE_BTN_W, self.SCALE_H - 6)

    def _right_btn_rect(self) -> QRect:
        _, y_scale, _, _ = self._layout_y()
        return QRect(self.width() - self.SIDE_BTN_W - 2, y_scale + 3, self.SIDE_BTN_W, self.SCALE_H - 6)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w = self.width()
        h = self.height()
        y_bm, y_scale, y_spec, y_wf = self._layout_y()

        # Background
        p.fillRect(0, 0, w, h, QColor(14, 17, 23))

        # 1. Waterfall (zero-rebuild RGB32 mipmap blit — locked 60 FPS even while zooming & panning!)
        wf_h = max(1, h - y_wf)
        dpr = max(1.0, float(self.devicePixelRatioF()))
        phys_w = max(256, int(round(w * dpr)))
        self._ensure_wf_rows(wf_h)

        src_h = min(self._hist_count, self._wf_rows, wf_h + 2)
        if src_h > 0:
            lvl = self._select_mip_level(phys_w)
            self._last_mip_lvl = lvl
            if self._mip_valid[lvl] < src_h:
                self._recolor_mip_level(lvl, wf_h + 4)

            mip_w = self._mip_widths[lvl]
            mip_img = self._mip_qimg[lvl]
            # Align QImage texel center (k + 0.5) with exact FFT bin frequency k/N (and mipmap pair center)
            texel_off = 0.5 * (mip_w / float(max(1, self._fft_size)))
            src_x0 = self._view_start * mip_w + texel_off
            src_w = max(1.0, (self._view_end - self._view_start) * mip_w)

            # Sub-pixel offset in [0.0, 1.0) glides smoothly downward between incoming FFT frames
            if self._last_fft_ts > 0.0 and self._anim_timer.isActive():
                frac_y = min(0.99, max(0.0, (time.monotonic() - self._last_fft_ts) / max(0.015, self._fft_dt_ema)))
            else:
                frac_y = 0.0
            p.save()
            p.setClipRect(0, y_wf, w, wf_h)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            head = self._head
            first = min(src_h, self._wf_rows - head)
            y_draw = y_wf - (1.0 - frac_y)
            p.drawImage(
                QRectF(0.0, y_draw, float(w), float(first)),
                mip_img,
                QRectF(src_x0, float(head), src_w, float(first)),
            )
            rem = src_h - first
            if rem > 0:
                p.drawImage(
                    QRectF(0.0, y_draw + first, float(w), float(rem)),
                    mip_img,
                    QRectF(src_x0, 0.0, src_w, float(rem)),
                )
            p.restore()

        # Passband vertical guide over waterfall
        tuned = self.center_freq + self.offset_freq
        x_lo = self.freq_to_x(tuned + self.low_cut)
        x_hi = self.freq_to_x(tuned + self.high_cut)
        x_c = self.freq_to_x(tuned)
        if x_hi > 0 and x_lo < w:
            p.fillRect(QRectF(x_lo, y_wf, max(1.0, x_hi - x_lo), wf_h), QColor(255, 220, 60, 26))
            p.setPen(QPen(QColor(255, 220, 60, 120), 1))
            p.drawLine(int(x_c), y_wf, int(x_c), h)

        # 2. Spectrum Display
        if self.show_spectrum:
            self._paint_spectrum(p, w, y_spec, self.SPECTRUM_H, x_lo, x_hi, x_c)

        # 3. Frequency Scale + Passband Caret + < > Buttons
        self._paint_scale(p, w, y_scale, self.SCALE_H, x_lo, x_hi, x_c)

        # 4. Top Ribbon: WFM RDS Bar (when on WFM) or Bookmark Ribbon (EiBi + Bandplan)
        if self._rds_mode:
            self._paint_rds_bar(p, w, y_bm, self.BOOKMARK_H)
        elif self.show_bookmarks:
            self._paint_bookmarks(p, w, y_bm, self.BOOKMARK_H)

        # Subtle hover crosshair
        if self._hover_freq is not None:
            hx = int(self.freq_to_x(self._hover_freq))
            if 0 <= hx <= w:
                p.setPen(QPen(QColor(255, 255, 255, 55), 1, Qt.DashLine))
                p.drawLine(hx, y_scale, hx, h)

        # Live SNR Auto-Scan visual sweep line + simple direction label
        if self._scan_active:
            if self._scan_cursor_freq is not None:
                sx = int(self.freq_to_x(self._scan_cursor_freq))
                if 0 <= sx <= w:
                    p.setPen(QPen(QColor(56, 189, 248, 220), 2))
                    p.drawLine(sx, y_scale, sx, h)
            badge = "SCANNING UP ▶" if self._scan_dir > 0 else "◀ SCANNING DOWN"
            b_rect = QRect(w // 2 - 74, y_wf + 8, 148, 22)
            p.fillRect(b_rect, QColor(14, 24, 42, 215))
            p.setPen(QPen(QColor(56, 189, 248), 1))
            p.drawRect(b_rect)
            p.setFont(self._font_small)
            p.setPen(QColor(186, 230, 253))
            p.drawText(b_rect, Qt.AlignCenter, badge)

        p.end()

    def _paint_spectrum(
        self,
        p: QPainter,
        w: int,
        y0: int,
        sh: int,
        x_lo: float,
        x_hi: float,
        x_c: float,
    ) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        phys_w = max(16, int(round(w * dpr)))
        phys_h = max(16, int(round(sh * dpr)))
        self._ensure_spec_surface(phys_w, phys_h)
        buf = self._spec_u32
        bgra = self._spec_bgra
        ys_grid = self._spec_ys_grid
        xs_idx = self._spec_xs_idx
        assert (
            buf is not None
            and bgra is not None
            and ys_grid is not None
            and xs_idx is not None
            and self._spec_grad_col is not None
            and self._spec_qimg is not None
        )

        bg_u32 = np.uint32(0xFF0C1018)
        span = max(10.0, self.wf_max_db - self.wf_min_db)
        pad_px = 2.0 * dpr
        usable_h = max(4.0, float(phys_h) - 2.0 * pad_px)

        # Render filled SDR# gradient at native HiDPI physical resolution
        arr = self._spec_display if self._spec_display is not None else self._spec_target
        y_f: Optional[np.ndarray] = None
        if arr is not None and arr.size >= 16:
            vals = self._project_rows_db(arr, phys_w)
            y_f = float(phys_h) - pad_px - np.clip((vals - self.wf_min_db) / span, 0.0, 1.0) * usable_h
            y_ceil = np.clip(np.ceil(y_f).astype(np.int32), 0, phys_h - 1)
            np.copyto(buf, self._spec_grad_col)
            buf[ys_grid < y_ceil[None, :]] = bg_u32
        else:
            buf.fill(bg_u32)

        # Horizontal dB grid lines + vertical frequency grid lines directly in physical pixels
        step_db = 20.0 if span > 60 else 10.0
        first_db = math.ceil(self.wf_min_db / step_db) * step_db
        h_grid_u32 = np.uint32(0xFF222A3B)
        v_grid_u32 = np.uint32(0xFF1C2434)
        db_labels: list[tuple[int, str]] = []
        db = first_db
        while db < self.wf_max_db:
            frac = (db - self.wf_min_db) / span
            gy_phys = int(round(phys_h - frac * phys_h))
            gy_log = int(round(sh - frac * sh))
            if 0 <= gy_phys < phys_h:
                buf[gy_phys, :] = h_grid_u32
                db_labels.append((y0 + gy_log - 2, f"{int(db)} dB"))
            db += step_db

        v0, v1 = self._visible_freq_range()
        f_span = max(1.0, v1 - v0)
        approx_ticks = max(2.0, w / 110.0)
        raw_step = f_span / approx_ticks
        mag = 10.0 ** math.floor(math.log10(max(1.0, raw_step)))
        major = mag * 10.0
        for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
            if mag * mult >= raw_step:
                major = mag * mult
                break
        f_tick = math.ceil(v0 / major) * major
        while f_tick <= v1:
            gx_phys = int(round(self.freq_to_x(f_tick) * dpr))
            if 0 <= gx_phys < phys_w:
                buf[:, gx_phys] = v_grid_u32
            f_tick += major

        # Peak Hold sub-pixel anti-aliased golden trace (SDR#-style)
        if (
            arr is not None
            and arr.size >= 16
            and self.show_peak_hold
            and self._spec_peak is not None
            and self._spec_peak.size == arr.size
        ):
            pvals = self._project_rows_db(self._spec_peak, phys_w)
            py_f = float(phys_h) - pad_px - np.clip((pvals - self.wf_min_db) / span, 0.0, 1.0) * usable_h
            self._draw_aa_curve_u32(
                buf,
                bgra,
                ys_grid,
                xs_idx,
                py_f,
                color_bgr=(70, 212, 248),  # warm gold in BGR
                half_w=max(0.85, 0.85 * dpr),
                max_alpha=0.58,
            )

        # Live spectrum sub-pixel anti-aliased bright sky-cyan trace
        if y_f is not None:
            self._draw_aa_curve_u32(
                buf,
                bgra,
                ys_grid,
                xs_idx,
                y_f,
                color_bgr=(255, 222, 125),  # #7ddeff in BGR
                half_w=max(1.12, 1.10 * dpr),
                max_alpha=1.0,
            )

        p.drawImage(
            QRectF(0.0, float(y0), float(w), float(sh)),
            self._spec_qimg,
            QRectF(0.0, 0.0, float(phys_w), float(phys_h)),
        )

        # Passband shaded overlay
        if x_hi > 0 and x_lo < w:
            p.fillRect(QRectF(x_lo, y0, max(1.0, x_hi - x_lo), sh), QColor(255, 220, 60, 38))
            p.setPen(QPen(QColor(255, 220, 60, 180), 1))
            p.drawLine(int(x_c), y0, int(x_c), y0 + sh)

        # dB labels
        p.setFont(self._font_small)
        p.setPen(QColor(115, 130, 155))
        for ly, txt in db_labels:
            p.drawText(6, ly, txt)

        p.setPen(QPen(QColor(48, 58, 76), 1))
        p.drawLine(0, y0 + sh - 1, w, y0 + sh - 1)

    def _paint_scale(
        self,
        p: QPainter,
        w: int,
        y0: int,
        sh: int,
        x_lo: float,
        x_hi: float,
        x_c: float,
    ) -> None:
        p.fillRect(0, y0, w, sh, QColor(28, 33, 43))
        v0, v1 = self._visible_freq_range()
        span = max(1.0, v1 - v0)

        # Pick clean major tick spacing (~110px apart)
        approx_ticks = max(2.0, w / 110.0)
        raw_step = span / approx_ticks
        mag = 10.0 ** math.floor(math.log10(max(1.0, raw_step)))
        for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
            major = mag * mult
            if major >= raw_step:
                break
        minor = major / 5.0

        p.setFont(self._font_scale)
        first_minor = math.ceil(v0 / minor) * minor
        f = first_minor
        while f <= v1:
            x = int(self.freq_to_x(f))
            is_major = abs((f / major) - round(f / major)) < 1e-4
            if is_major:
                p.setPen(QPen(QColor(170, 185, 205), 1))
                p.drawLine(x, y0 + sh - 10, x, y0 + sh)
                if span < 50000:
                    lbl = f"{f / 1e3:.1f} kHz"
                elif major >= 100000:
                    lbl = f"{f / 1e6:.2f} MHz"
                else:
                    lbl = f"{f / 1e6:.3f} MHz"
                p.setPen(QColor(215, 225, 240))
                p.drawText(x - 36, y0 + 2, 72, 16, Qt.AlignCenter, lbl)
            else:
                p.setPen(QPen(QColor(95, 105, 125), 1))
                p.drawLine(x, y0 + sh - 5, x, y0 + sh)
            f += minor

        # Passband trapezoid / caret on scale
        if x_hi > -10 and x_lo < w + 10:
            bar_alpha = 195 if self._hover_passband_bar else 145
            p.fillRect(QRectF(x_lo, y0 + 18, max(2.0, x_hi - x_lo), sh - 18), QColor(250, 204, 21, bar_alpha))
            if self._hover_passband_bar:
                p.setPen(QPen(QColor(254, 240, 138, 220), 1))
                p.drawLine(int(x_lo), y0 + 18, int(x_hi), y0 + 18)
            p.setPen(QPen(QColor(253, 224, 71), 2))
            p.drawLine(int(x_lo), y0 + 18, int(x_lo), y0 + sh)
            p.drawLine(int(x_hi), y0 + 18, int(x_hi), y0 + sh)
            p.drawLine(int(x_c), y0 + 10, int(x_c), y0 + sh)
            # Filter cutoff numbers next to caret
            p.setFont(self._font_small)
            p.setPen(QColor(254, 240, 138))
            lo_txt = f"{self.low_cut // 1000}k" if abs(self.low_cut) >= 10000 else f"{self.low_cut}"
            hi_txt = f"{self.high_cut // 1000}k" if abs(self.high_cut) >= 10000 else f"{self.high_cut}"
            p.drawText(int(x_lo) - 44, y0 + 17, 40, 14, Qt.AlignRight, lo_txt)
            p.drawText(int(x_hi) + 4, y0 + 17, 44, 14, Qt.AlignLeft, hi_txt)

        # Left & Right < > Step / Side-step buttons
        for rect, sym in ((self._left_btn_rect(), "◀"), (self._right_btn_rect(), "▶")):
            p.fillRect(rect, QColor(45, 53, 68, 220))
            p.setPen(QPen(QColor(100, 116, 139), 1))
            p.drawRect(rect)
            p.setPen(QColor(226, 232, 240))
            p.drawText(rect, Qt.AlignCenter, sym)

        p.setPen(QPen(QColor(60, 70, 90), 1))
        p.drawLine(0, y0 + sh - 1, w, y0 + sh - 1)

    def _paint_rds_bar(self, p: QPainter, w: int, y0: int, bh: int) -> None:
        """Draw live FM Broadcast RDS text in the black strip above the frequency scale."""
        p.fillRect(0, y0, w, bh, QColor(16, 20, 28))
        self._bookmark_rects.clear()

        has_rds = bool(self._rds_station or self._rds_text or self._rds_meta)
        x_left = 10
        x_right = w - 10

        if not has_rds:
            p.setFont(self._font_rds_text)
            p.setPen(QColor(100, 116, 139))
            p.drawText(QRect(x_left, y0, max(10, x_right - x_left), bh), Qt.AlignVCenter | Qt.AlignLeft, "Waiting for RDS...")
        else:
            # Right-aligned metadata (Program Type / PI / TA / Clock)
            if self._rds_meta:
                p.setFont(self._font_rds_meta)
                fm_meta = QFontMetrics(self._font_rds_meta)
                mw = min(fm_meta.horizontalAdvance(self._rds_meta) + 8, max(80, w // 3))
                meta_rect = QRect(x_right - mw, y0, mw, bh)
                p.setPen(QColor(148, 163, 184))
                p.drawText(meta_rect, Qt.AlignVCenter | Qt.AlignRight, fm_meta.elidedText(self._rds_meta, Qt.ElideRight, mw))
                x_right = meta_rect.left() - 12

            # Station name (PS) in bold warm yellow
            if self._rds_station:
                p.setFont(self._font_rds_station)
                fm_st = QFontMetrics(self._font_rds_station)
                sw = min(fm_st.horizontalAdvance(self._rds_station) + 6, max(80, x_right - x_left))
                p.setPen(QColor(253, 224, 71))
                p.drawText(QRect(x_left, y0, sw, bh), Qt.AlignVCenter | Qt.AlignLeft, fm_st.elidedText(self._rds_station, Qt.ElideRight, sw))
                x_left += sw + 8

            # RadioText / RT+ (Artist - Title / info) in crisp white-slate
            if self._rds_text and x_right > x_left + 20:
                p.setFont(self._font_rds_text)
                fm_rt = QFontMetrics(self._font_rds_text)
                prefix = "—  " if self._rds_station else ""
                full_rt = prefix + self._rds_text
                avail = max(10, x_right - x_left)
                p.setPen(QColor(226, 232, 240))
                p.drawText(QRect(x_left, y0, avail, bh), Qt.AlignVCenter | Qt.AlignLeft, fm_rt.elidedText(full_rt, Qt.ElideRight, avail))

        p.setPen(QPen(QColor(50, 60, 78), 1))
        p.drawLine(0, y0 + bh - 1, w, y0 + bh - 1)

    def _paint_bookmarks(self, p: QPainter, w: int, y0: int, bh: int) -> None:
        p.fillRect(0, y0, w, bh, QColor(20, 24, 32))
        v0, v1 = self._visible_freq_range()
        self._bookmark_rects.clear()

        p.setFont(self._font_small)
        fm = QFontMetrics(self._font_small)

        # Combine server/EiBi bookmarks (yellow) and bandplan/dial bookmarks (green)
        combined: list[tuple[dict, bool]] = []
        for bm in self._server_bookmarks:
            freq = bm.get("frequency", 0)
            if v0 <= freq <= v1:
                combined.append((bm, True))
        for bm in self._dial_bookmarks:
            freq = bm.get("frequency", 0)
            if v0 <= freq <= v1:
                combined.append((bm, False))

        combined.sort(key=lambda item: item[0].get("frequency", 0))

        # Place non-overlapping pills left-to-right (up to 2 rows if needed, or clean 1-row culling)
        last_right = -100
        for bm, is_server in combined:
            freq = bm.get("frequency", 0)
            x = int(self.freq_to_x(freq))
            name = str(bm.get("name", ""))[:22]
            tw = fm.horizontalAdvance(name) + 10
            rect = QRect(x - tw // 2, y0 + 5, tw, bh - 10)
            if rect.left() < last_right + 3:
                continue
            if rect.right() > w - 2 or rect.left() < 2:
                continue

            bg = QColor(120, 95, 20, 220) if is_server else QColor(22, 101, 52, 210)
            border = QColor(250, 204, 21) if is_server else QColor(74, 222, 128)
            p.fillRect(rect, bg)
            p.setPen(QPen(border, 1))
            p.drawRect(rect)
            p.setPen(QColor(250, 250, 250))
            p.drawText(rect, Qt.AlignCenter, name)

            # Small tick down to scale
            p.setPen(QPen(border, 1))
            p.drawLine(x, rect.bottom(), x, y0 + bh)

            self._bookmark_rects.append((rect, bm))
            last_right = rect.right()

        p.setPen(QPen(QColor(50, 60, 78), 1))
        p.drawLine(0, y0 + bh - 1, w, y0 + bh - 1)

    # ------------------------------------------------------------------
    # Mouse & Wheel Interaction
    # ------------------------------------------------------------------
    def _hit_passband_edge(self, pos: QPoint) -> Optional[str]:
        if self.passband_locked:
            return None
        _, y_scale, _, _ = self._layout_y()
        if not (y_scale <= pos.y() <= y_scale + self.SCALE_H + (self.SPECTRUM_H if self.show_spectrum else 0)):
            return None
        tuned = self.center_freq + self.offset_freq
        x_lo = self.freq_to_x(tuned + self.low_cut)
        x_hi = self.freq_to_x(tuned + self.high_cut)
        if abs(pos.x() - x_lo) <= 7:
            return "low_cut"
        if abs(pos.x() - x_hi) <= 7:
            return "high_cut"
        return None

    def _hit_passband_bar(self, pos: QPoint) -> bool:
        """True when mouse is over the darker yellow passband bar on the frequency scale."""
        if self.passband_locked:
            return False
        _, y_scale, _, _ = self._layout_y()
        if not (y_scale + 10 <= pos.y() <= y_scale + self.SCALE_H):
            return False
        tuned = self.center_freq + self.offset_freq
        x_lo = self.freq_to_x(tuned + self.low_cut)
        x_hi = self.freq_to_x(tuned + self.high_cut)
        return (x_lo - 4.0) <= pos.x() <= (x_hi + 4.0)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        y_bm, y_scale, y_spec, y_wf = self._layout_y()

        # Check < > buttons on scale
        if self._left_btn_rect().contains(pos):
            if event.button() == Qt.RightButton:
                self.sidestep_requested.emit(-1)
            elif event.button() == Qt.LeftButton:
                self.step_requested.emit(-1)
            return
        if self._right_btn_rect().contains(pos):
            if event.button() == Qt.RightButton:
                self.sidestep_requested.emit(1)
            elif event.button() == Qt.LeftButton:
                self.step_requested.emit(1)
            return

        # Bookmark click
        if self.show_bookmarks and y_bm <= pos.y() < y_scale and event.button() == Qt.LeftButton:
            for rect, bm in self._bookmark_rects:
                if rect.contains(pos):
                    self.bookmark_clicked.emit(bm)
                    return

        # Right-button drag anywhere also pans
        if event.button() == Qt.RightButton:
            self._drag_mode = "pan"
            self._drag_start_x = event.position().x()
            self._drag_moved = False
            self._drag_start_view = (self._view_start, self._view_end)
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.LeftButton:
            edge = self._hit_passband_edge(pos)
            if edge is not None:
                self._drag_mode = edge
                self.setCursor(Qt.SizeHorCursor)
                return

            # Left-button press: drag pans the waterfall, simple click tunes on release
            self._drag_mode = "pan_or_click"
            self._drag_start_x = event.position().x()
            self._drag_moved = False
            self._drag_start_view = (self._view_start, self._view_end)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        x = event.position().x()
        freq = int(round(self.x_to_freq(x)))
        self._hover_freq = freq
        self.cursor_freq_changed.emit(freq)

        if self._drag_mode in ("pan", "pan_or_click"):
            dx = x - self._drag_start_x
            if self._drag_mode == "pan_or_click" and not self._drag_moved:
                if abs(dx) < 4.0:
                    return
                self._drag_moved = True
                self.setCursor(Qt.ClosedHandCursor)
            v0, v1 = self._drag_start_view
            v_span = v1 - v0
            shift = -(dx / max(1, self.width())) * v_span
            new_v0 = max(0.0, min(1.0 - v_span, v0 + shift))
            self._view_start = new_v0
            self._view_end = new_v0 + v_span
            self.update()
            return

        if self._drag_mode in ("low_cut", "high_cut"):
            tuned = self.center_freq + self.offset_freq
            rel = int(round(freq - tuned))
            if self._drag_mode == "low_cut":
                new_lo = max(-12000, min(self.high_cut - 100, rel))
                self.low_cut = new_lo
            else:
                new_hi = min(12000, max(self.low_cut + 100, rel))
                self.high_cut = new_hi
            self.passband_changed.emit(self.low_cut, self.high_cut)
            self.update()
            return

        # Hover tooltip for EiBi / server bookmarks
        _, y_scale, _, _ = self._layout_y()
        if self.show_bookmarks and pos.y() < y_scale:
            for rect, bm in self._bookmark_rects:
                if rect.contains(pos):
                    f_khz = bm.get("frequency", 0) / 1000.0
                    mod = str(bm.get("modulation", "")).upper()
                    desc = bm.get("description", "")
                    tip = f"<b>{bm.get('name', '')}</b><br>{f_khz:.1f} kHz ({mod})"
                    if desc:
                        tip += f"<br>{desc}"
                    QToolTip.showText(event.globalPosition().toPoint(), tip, self)
                    self.setCursor(Qt.PointingHandCursor)
                    self.update()
                    return

        self._hover_passband_bar = self._hit_passband_bar(pos)
        if self._hit_passband_edge(pos) is not None or self._hover_passband_bar:
            self.setCursor(Qt.SizeHorCursor)
        else:
            self.setCursor(Qt.CrossCursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "pan_or_click" and not self._drag_moved and event.button() == Qt.LeftButton:
            if self._scan_active:
                self.scan_cancel_requested.emit()
            freq = int(round(self.x_to_freq(event.position().x())))
            self.frequency_selected.emit(freq)
        self._drag_mode = None
        self._drag_moved = False
        self.setCursor(Qt.CrossCursor)

    def leaveEvent(self, event) -> None:
        self._hover_freq = None
        self._hover_passband_bar = False
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.angleDelta().x()
        if delta == 0:
            return

        # Mouse over the darker yellow passband bar on the frequency scale:
        # - Scroll -> shift passband left/right (PBT / IF Shift, preserving bandwidth)
        # - Shift+Scroll or Ctrl+Scroll -> widen/narrow passband filter
        if self._hit_passband_bar(event.position().toPoint()):
            if (delta > 0 and self._wheel_acc < 0) or (delta < 0 and self._wheel_acc > 0):
                self._wheel_acc = 0
            self._wheel_acc += delta
            if abs(self._wheel_acc) < 120:
                return
            notches = int(self._wheel_acc / 120)
            self._wheel_acc -= notches * 120
            direction = 1 if notches > 0 else -1
            bw = max(100, self.high_cut - self.low_cut)

            if event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
                # Widen (+1) or narrow (-1) filter bandwidth in fine 50 Hz steps
                step = 50 * direction
                if self.low_cut < 0 < self.high_cut:
                    # Symmetric DSB/AM/SAM/FM/IQ passband
                    new_lo = max(-12000, self.low_cut - step)
                    new_hi = min(12000, self.high_cut + step)
                    if new_hi - new_lo < 200:
                        mid = (self.low_cut + self.high_cut) // 2
                        new_lo, new_hi = mid - 100, mid + 100
                elif 0 <= self.low_cut <= 400:
                    # USB: keep low edge near carrier, expand/contract upper edge by 50 Hz
                    new_lo = self.low_cut
                    new_hi = max(new_lo + 200, min(12000, self.high_cut + step))
                elif -400 <= self.high_cut <= 0:
                    # LSB: keep high edge near carrier, expand/contract lower edge by 50 Hz
                    new_hi = self.high_cut
                    new_lo = min(new_hi - 200, max(-12000, self.low_cut - step))
                else:
                    # CW or shifted off-center passband: symmetric around filter center
                    new_lo = max(-12000, self.low_cut - step)
                    new_hi = min(12000, self.high_cut + step)
                    if new_hi - new_lo < 100:
                        mid = (self.low_cut + self.high_cut) // 2
                        new_lo, new_hi = mid - 50, mid + 50
            else:
                # Shift passband left (-1) or right (+1) in fine 50 Hz steps preserving exact bandwidth
                shift = 50 * direction
                if self.low_cut + shift < -12000:
                    shift = -12000 - self.low_cut
                elif self.high_cut + shift > 12000:
                    shift = 12000 - self.high_cut
                new_lo = self.low_cut + shift
                new_hi = self.high_cut + shift

            if new_lo != self.low_cut or new_hi != self.high_cut:
                self.low_cut = int(new_lo)
                self.high_cut = int(new_hi)
                self.passband_changed.emit(self.low_cut, self.high_cut)
                self.update()
            return

        # Ctrl + Scroll or Shift + Scroll -> Zoom in/out around mouse cursor
        if event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
            zoom_factor = 0.78 if delta > 0 else 1.28
            frac = max(0.0, min(1.0, event.position().x() / max(1, self.width())))

            v0, v1 = self._view_start, self._view_end
            cur_span = v1 - v0
            anchor = v0 + frac * cur_span

            new_span = max(1.0 / 32.0, min(1.0, cur_span * zoom_factor))
            new_v0 = anchor - frac * new_span
            new_v0 = max(0.0, min(1.0 - new_span, new_v0))

            self._view_start = new_v0
            self._view_end = new_v0 + new_span
            self.update()
            return

        # Accumulate high-res wheel deltas into standard 120-unit notches
        if (delta > 0 and self._wheel_acc < 0) or (delta < 0 and self._wheel_acc > 0):
            self._wheel_acc = 0
        self._wheel_acc += delta
        if abs(self._wheel_acc) < 120:
            return
        notches = int(self._wheel_acc / 120)
        self._wheel_acc -= notches * 120
        direction = 1 if notches > 0 else -1

        now = time.monotonic()

        # While SNR scan is running:
        # - Opposite-direction scroll cancels scan immediately.
        # - Same-direction scroll NEVER cancels scan; after a 450 ms gear-shift cooldown,
        #   2 more qualified fast bursts (>= 6 notches @ <= 17 ms/notch) boost scan speed (10 -> 15 -> 18/s).
        if self._scan_active:
            if direction != self._scan_dir:
                self._scroll_bursts.clear()
                self._cur_burst_count = 0
                self._cur_burst_qualified = False
                self.scan_cancel_requested.emit()
                return

            if now < self._scan_boost_ready_ts:
                self._last_wheel_ts = now
                self._last_wheel_dir = direction
                return

            if self._record_fast_burst(now, direction, abs(notches)):
                self._scan_boost_ready_ts = now + 0.45
                self.scan_speed_boost_requested.emit()
            return

        # Not scanning: 2 qualified fast bursts (>= 6 notches @ <= 17 ms/notch, <= 0.50 s apart)
        # immediately start SNR Auto-Scan; short (1-5 notch) or slow strokes stay pure fine tuning.
        if self._record_fast_burst(now, direction, abs(notches)):
            self._scan_boost_ready_ts = now + 0.45
            self.scan_requested.emit(direction)
            return

        # Normal Scroll -> Tune up/down by current tuning step
        self.step_requested.emit(direction)

    def _record_fast_burst(self, now: float, direction: int, notch_count: int) -> bool:
        """Track fast wheel bursts; return True when 2 qualified fast bursts occur within 0.50 s."""
        if direction != self._last_wheel_dir or self._last_wheel_ts <= 0.0:
            self._scroll_bursts.clear()
            self._cur_burst_start = now
            self._cur_burst_count = notch_count
            self._cur_burst_qualified = False
        elif (now - self._last_wheel_ts) >= 0.14:
            self._cur_burst_start = now
            self._cur_burst_count = notch_count
            self._cur_burst_qualified = False
        else:
            self._cur_burst_count += notch_count

        self._last_wheel_ts = now
        self._last_wheel_dir = direction

        if not self._cur_burst_qualified and self._cur_burst_count >= 6:
            avg_dt = (now - self._cur_burst_start) / max(1, self._cur_burst_count - 1)
            if avg_dt <= 0.017:
                self._cur_burst_qualified = True
                if self._scroll_bursts and (self._cur_burst_start - self._scroll_bursts[-1]) <= 0.50:
                    self._scroll_bursts.append(self._cur_burst_start)
                else:
                    self._scroll_bursts = [self._cur_burst_start]

                if len(self._scroll_bursts) >= 2:
                    self._scroll_bursts.clear()
                    self._cur_burst_count = 0
                    self._cur_burst_qualified = False
                    return True
        return False
