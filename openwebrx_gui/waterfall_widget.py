"""Interactive 60 FPS RF Waterfall, Spectrum, Frequency Scale & EiBi Bookmark Widget."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QToolTip, QWidget


def _build_lut(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Interpolate RGB stops into a (256, 3) uint8 colormap lookup table."""
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    rs = np.array([s[1][0] for s in stops], dtype=np.float32)
    gs = np.array([s[1][1] for s in stops], dtype=np.float32)
    bs = np.array([s[1][2] for s in stops], dtype=np.float32)
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    lut[:, 0] = np.clip(np.interp(grid, xs, rs), 0, 255).astype(np.uint8)
    lut[:, 1] = np.clip(np.interp(grid, xs, gs), 0, 255).astype(np.uint8)
    lut[:, 2] = np.clip(np.interp(grid, xs, bs), 0, 255).astype(np.uint8)
    return lut


COLORMAPS: dict[str, np.ndarray] = {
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

    BOOKMARK_H = 30
    SCALE_H = 34
    SPECTRUM_H = 115
    SIDE_BTN_W = 28

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(340)

        # RF state
        self.center_freq: int = 7350000
        self.bandwidth: int = 2048000
        self.offset_freq: int = 0
        self.low_cut: int = -4000
        self.high_cut: int = 4000

        # Waterfall display state
        self.wf_min_db: float = -88.0
        self.wf_max_db: float = -20.0
        self.colormap_name: str = "Default (OpenWebRX)"
        self._lut: np.ndarray = COLORMAPS[self.colormap_name]
        self.show_spectrum: bool = True
        self.show_bookmarks: bool = True

        # Zoom & Pan (view_start..view_end in [0.0, 1.0] fraction of full bandwidth)
        self._view_start: float = 0.0
        self._view_end: float = 1.0

        # FFT / Waterfall zero-copy ring buffer (raw float32 history + RGB display cache)
        self._fft_size: int = 4096
        self._last_fft: Optional[np.ndarray] = None
        self._spec_target: Optional[np.ndarray] = None
        self._spec_display: Optional[np.ndarray] = None
        self._wf_rows: int = 1024
        self._hist_db: np.ndarray = np.full((self._wf_rows, self._fft_size), -140.0, dtype=np.float32)
        self._head: int = 0  # index of newest row in circular buffers
        self._hist_count: int = 0  # number of valid rows stored (0.._wf_rows)
        self._rgb_valid_rows: int = 0  # number of newest rows projected in _wf_rgb
        self._wf_width: int = 1024
        self._wf_rgb: np.ndarray = np.zeros((self._wf_rows, self._wf_width, 3), dtype=np.uint8)
        self._wf_img: QImage = QImage(
            self._wf_rgb.data, self._wf_width, self._wf_rows, self._wf_width * 3, QImage.Format_RGB888
        )
        self._wf_dirty: bool = False

        # Smooth 60 FPS interpolation state (sub-pixel scroll + eased spectrum)
        self._last_fft_ts: float = 0.0
        self._fft_dt_ema: float = 1.0 / 15.0  # adapted live to server fft_fps
        self._last_tick_ts: float = time.monotonic()
        self._anim_timer = QTimer(self)
        self._anim_timer.setTimerType(Qt.PreciseTimer)
        self._anim_timer.setInterval(16)  # ~60 FPS
        self._anim_timer.timeout.connect(self._on_anim_tick)

        # Bookmarks & bands
        self._server_bookmarks: list[dict] = []
        self._dial_bookmarks: list[dict] = []
        self._bookmark_rects: list[tuple[QRect, dict]] = []

        # Mouse interaction state
        self._drag_mode: Optional[str] = None  # 'pan_or_click' | 'low_cut' | 'high_cut' | 'pan'
        self._drag_start_x: float = 0.0
        self._drag_moved: bool = False
        self._drag_start_view: tuple[float, float] = (0.0, 1.0)
        self._hover_freq: Optional[int] = None

        self._font_small = QFont("Segoe UI", 8)
        self._font_scale = QFont("Consolas", 8)

    # ------------------------------------------------------------------
    # Public setters
    # ------------------------------------------------------------------
    def set_rf_params(self, center_freq: int, bandwidth: int) -> None:
        changed = (center_freq != self.center_freq) or (bandwidth != self.bandwidth)
        self.center_freq = int(center_freq)
        self.bandwidth = max(1000, int(bandwidth))
        if changed:
            self._spec_target = None
            self._spec_display = None
            self.update()

    def set_demod(self, offset_freq: int, low_cut: int, high_cut: int) -> None:
        self.offset_freq = int(offset_freq)
        self.low_cut = int(low_cut)
        self.high_cut = int(high_cut)
        self.update()

    def set_levels(self, min_db: float, max_db: float) -> None:
        self.wf_min_db = float(min_db)
        self.wf_max_db = max(self.wf_min_db + 5.0, float(max_db))
        self._wf_dirty = True
        self.update()

    def auto_level(self) -> tuple[float, float]:
        if self._last_fft is None or self._last_fft.size == 0:
            return self.wf_min_db, self.wf_max_db
        p10 = float(np.percentile(self._last_fft, 12))
        p99 = float(np.percentile(self._last_fft, 99.6))
        lo = round(p10 - 3.0, 1)
        hi = round(max(lo + 35.0, p99 + 8.0), 1)
        self.set_levels(lo, hi)
        return lo, hi

    def set_colormap(self, name: str) -> None:
        if name in COLORMAPS:
            self.colormap_name = name
            self._lut = COLORMAPS[name]
            self._wf_dirty = True
            self.update()

    def set_show_spectrum(self, show: bool) -> None:
        self.show_spectrum = bool(show)
        self.update()

    def set_show_bookmarks(self, show: bool) -> None:
        self.show_bookmarks = bool(show)
        self.update()

    def reset_zoom(self) -> None:
        self._view_start = 0.0
        self._view_end = 1.0
        self._wf_dirty = True
        self.update()

    def clear_waterfall(self) -> None:
        self._hist_db.fill(-140.0)
        self._wf_rgb.fill(0)
        self._head = 0
        self._hist_count = 0
        self._rgb_valid_rows = 0
        self._wf_dirty = False
        self._spec_target = None
        self._spec_display = None
        self._last_fft = None
        self._last_fft_ts = 0.0
        self.update()

    def set_bookmarks(self, items: list[dict], source: str) -> None:
        if source == "server":
            self._server_bookmarks = items
        else:
            self._dial_bookmarks = items
        self.update()

    def _ensure_wf_size(self, target_w: int, target_h: int) -> None:
        target_w = max(256, int(target_w))
        needed_rows = min(4096, max(self._wf_rows, int(target_h) + 64))
        rows_changed = needed_rows > self._wf_rows
        if rows_changed:
            new_hist = np.full((needed_rows, self._fft_size), -140.0, dtype=np.float32)
            cnt = min(self._hist_count, self._wf_rows)
            if cnt > 0:
                head = self._head
                first = min(cnt, self._wf_rows - head)
                new_hist[:first] = self._hist_db[head : head + first]
                rem = cnt - first
                if rem > 0:
                    new_hist[first : first + rem] = self._hist_db[:rem]
            self._hist_db = new_hist
            self._head = 0
            self._hist_count = cnt
            self._wf_rows = needed_rows

        if rows_changed or target_w != self._wf_width:
            self._wf_width = target_w
            self._wf_rgb = np.zeros((self._wf_rows, self._wf_width, 3), dtype=np.uint8)
            self._wf_img = QImage(
                self._wf_rgb.data, self._wf_width, self._wf_rows, self._wf_width * 3, QImage.Format_RGB888
            )
            self._rgb_valid_rows = 0
            self._wf_dirty = True

    def _project_rows_to_rgb(self, rows_db: np.ndarray) -> np.ndarray:
        """Vectorized projection of (..., fft_size) dB rows to (..., _wf_width, 3) uint8 RGB."""
        n = rows_db.shape[-1]
        w = self._wf_width
        f_i0 = self._view_start * n
        f_i1 = self._view_end * n
        vis_bins = f_i1 - f_i0

        if vis_bins > w:
            # Zoomed out: peak-preserving reduction aligned to exact pixel-edge bins
            edges = np.clip(
                np.round(np.linspace(f_i0, f_i1, w + 1)).astype(np.int32),
                0,
                n - 1,
            )
            proj = np.maximum.reduceat(rows_db, edges[:-1], axis=-1)
        else:
            # Zoomed in: exact sub-bin linear interpolation aligned with freq_to_x()
            k_q = np.linspace(f_i0, f_i1, w, endpoint=False, dtype=np.float32)
            k0 = np.clip(np.floor(k_q).astype(np.int32), 0, n - 1)
            k1 = np.clip(k0 + 1, 0, n - 1)
            frac = (k_q - k0).astype(np.float32)
            proj = rows_db[..., k0] * (1.0 - frac) + rows_db[..., k1] * frac

        span = max(1.0, self.wf_max_db - self.wf_min_db)
        norm = np.clip((proj - self.wf_min_db) * (255.0 / span), 0.0, 255.0).astype(np.uint8)
        return self._lut[norm]

    def _rebuild_rgb_cache(self, max_vis_rows: int) -> None:
        """Re-project existing raw FFT history into the circular RGB cache (on zoom/pan/level/theme change)."""
        self._wf_dirty = False
        count = min(self._hist_count, self._wf_rows, max(1, max_vis_rows))
        if count <= 0:
            self._wf_rgb.fill(0)
            self._rgb_valid_rows = 0
            return
        head = self._head
        first = min(count, self._wf_rows - head)
        self._wf_rgb[head : head + first] = self._project_rows_to_rgb(self._hist_db[head : head + first])
        rem = count - first
        if rem > 0:
            self._wf_rgb[:rem] = self._project_rows_to_rgb(self._hist_db[:rem])
        self._rgb_valid_rows = count

    def _on_anim_tick(self) -> None:
        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self._last_tick_ts))
        self._last_tick_ts = now

        # Auto-stop timer when idle/disconnected to save CPU
        if self._last_fft_ts <= 0.0 or (now - self._last_fft_ts) > 1.5:
            self._anim_timer.stop()
            return

        # Smoothly ease displayed spectrum toward latest target at 60 FPS
        if self._spec_target is not None:
            if self._spec_display is None or self._spec_display.size != self._spec_target.size:
                self._spec_display = self._spec_target.copy()
            else:
                alpha = 1.0 - math.exp(-dt / 0.055)
                self._spec_display += alpha * (self._spec_target - self._spec_display)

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
            self._fft_size = int(fft_db.size)
            self._hist_db = np.full((self._wf_rows, self._fft_size), -140.0, dtype=np.float32)
            self._head = 0
            self._hist_count = 0
            self._rgb_valid_rows = 0
            self._wf_rgb.fill(0)
            self._spec_target = None
            self._spec_display = None

        # Update spectrum target (fast attack, smooth release; eased at 60 FPS by timer)
        if self._spec_target is None or self._spec_target.size != fft_db.size:
            self._spec_target = fft_db.copy()
            self._spec_display = fft_db.copy()
        else:
            self._spec_target = 0.50 * self._spec_target + 0.50 * fft_db

        _, _, _, y_wf = self._layout_y()
        self._ensure_wf_size(self.width(), max(1, self.height() - y_wf))

        # Zero-copy circular advance (newest row written at _head)
        self._head = (self._head - 1) % self._wf_rows
        self._hist_db[self._head] = fft_db
        if self._hist_count < self._wf_rows:
            self._hist_count += 1

        if not self._wf_dirty:
            self._wf_rgb[self._head] = self._project_rows_to_rgb(fft_db)
            self._rgb_valid_rows = min(self._hist_count, self._rgb_valid_rows + 1)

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
        y_scale = self.BOOKMARK_H if self.show_bookmarks else 0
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

        # 1. Waterfall (zero-copy 2-slice circular draw + smooth 60 FPS sub-pixel vertical glide)
        wf_h = max(1, h - y_wf)
        self._ensure_wf_size(w, wf_h)
        if self._wf_dirty or (self._hist_count > self._rgb_valid_rows and wf_h + 2 > self._rgb_valid_rows):
            self._rebuild_rgb_cache(wf_h + 4)

        src_h = min(self._hist_count, self._wf_rows, wf_h + 2)
        if src_h > 0:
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
                self._wf_img,
                QRectF(0.0, float(head), float(self._wf_width), float(first)),
            )
            rem = src_h - first
            if rem > 0:
                p.drawImage(
                    QRectF(0.0, y_draw + first, float(w), float(rem)),
                    self._wf_img,
                    QRectF(0.0, 0.0, float(self._wf_width), float(rem)),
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

        # 4. Bookmark Ribbon (EiBi + Bandplan)
        if self.show_bookmarks:
            self._paint_bookmarks(p, w, y_bm, self.BOOKMARK_H)

        # Subtle hover crosshair
        if self._hover_freq is not None:
            hx = int(self.freq_to_x(self._hover_freq))
            if 0 <= hx <= w:
                p.setPen(QPen(QColor(255, 255, 255, 55), 1, Qt.DashLine))
                p.drawLine(hx, y_scale, hx, h)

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
        p.fillRect(0, y0, w, sh, QColor(12, 16, 24))

        # Horizontal dB grid lines
        p.setPen(QPen(QColor(45, 55, 72), 1))
        p.setFont(self._font_small)
        span = max(10.0, self.wf_max_db - self.wf_min_db)
        step_db = 20.0 if span > 60 else 10.0
        first_db = math.ceil(self.wf_min_db / step_db) * step_db
        db = first_db
        while db < self.wf_max_db:
            fy = y0 + sh - ((db - self.wf_min_db) / span) * sh
            p.setPen(QPen(QColor(38, 46, 62), 1))
            p.drawLine(0, int(fy), w, int(fy))
            p.setPen(QColor(115, 130, 155))
            p.drawText(6, int(fy) - 2, f"{int(db)} dB")
            db += step_db

        # Passband shaded overlay
        if x_hi > 0 and x_lo < w:
            p.fillRect(QRectF(x_lo, y0, max(1.0, x_hi - x_lo), sh), QColor(255, 220, 60, 38))
            p.setPen(QPen(QColor(255, 220, 60, 180), 1))
            p.drawLine(int(x_c), y0, int(x_c), y0 + sh)

        # Spectrum curve (exact floating-point bin alignment matching freq_to_x, eased at 60 FPS)
        arr = self._spec_display if self._spec_display is not None else self._spec_target
        if arr is not None and arr.size >= 16:
            n = arr.size
            f_i0 = self._view_start * n
            f_i1 = self._view_end * n
            vis_bins = f_i1 - f_i0

            if vis_bins > w:
                edges = np.clip(
                    np.round(np.linspace(f_i0, f_i1, w + 1)).astype(np.int32),
                    0,
                    n - 1,
                )
                vals = np.maximum.reduceat(arr, edges[:-1])
                xs = np.arange(w, dtype=np.float32)
            else:
                # Plot exact FFT bin vertices at their true freq_to_x positions
                k0 = max(0, int(math.floor(f_i0)) - 1)
                k1 = min(n, int(math.ceil(f_i1)) + 2)
                ks = np.arange(k0, k1, dtype=np.float32)
                vals = arr[k0:k1]
                # Bin k is at fraction k / n of bandwidth
                xs = ((ks / n - self._view_start) / max(1e-9, self._view_end - self._view_start)) * w

            ys = y0 + sh - np.clip((vals - self.wf_min_db) / span, 0.0, 1.0) * (sh - 4) - 2
            xs_list = xs.tolist()
            ys_list = ys.tolist()

            path = QPainterPath()
            path.moveTo(xs_list[0], ys_list[0])
            line_to = path.lineTo
            for xv, yv in zip(xs_list[1:], ys_list[1:]):
                line_to(xv, yv)

            fill_path = QPainterPath(path)
            fill_path.lineTo(float(xs[-1]), float(y0 + sh))
            fill_path.lineTo(float(xs[0]), float(y0 + sh))
            fill_path.closeSubpath()

            grad = QLinearGradient(0, y0, 0, y0 + sh)
            grad.setColorAt(0.0, QColor(56, 189, 248, 120))
            grad.setColorAt(1.0, QColor(30, 64, 175, 25))
            p.setRenderHint(QPainter.Antialiasing, True)
            p.fillPath(fill_path, QBrush(grad))
            p.setPen(QPen(QColor(96, 210, 255), 1.3))
            p.drawPath(path)
            p.setRenderHint(QPainter.Antialiasing, False)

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
            p.fillRect(QRectF(x_lo, y0 + 18, max(2.0, x_hi - x_lo), sh - 18), QColor(250, 204, 21, 145))
            p.setPen(QPen(QColor(253, 224, 71), 2))
            p.drawLine(int(x_lo), y0 + 18, int(x_lo), y0 + sh)
            p.drawLine(int(x_hi), y0 + 18, int(x_hi), y0 + sh)
            p.drawLine(int(x_c), y0 + 10, int(x_c), y0 + sh)
            # Filter cutoff numbers next to caret
            p.setFont(self._font_small)
            p.setPen(QColor(254, 240, 138))
            p.drawText(int(x_lo) - 44, y0 + 17, 40, 14, Qt.AlignRight, f"{self.low_cut}")
            p.drawText(int(x_hi) + 4, y0 + 17, 44, 14, Qt.AlignLeft, f"{self.high_cut}")

        # Left & Right < > Step / Side-step buttons
        for rect, sym in ((self._left_btn_rect(), "◀"), (self._right_btn_rect(), "▶")):
            p.fillRect(rect, QColor(45, 53, 68, 220))
            p.setPen(QPen(QColor(100, 116, 139), 1))
            p.drawRect(rect)
            p.setPen(QColor(226, 232, 240))
            p.drawText(rect, Qt.AlignCenter, sym)

        p.setPen(QPen(QColor(60, 70, 90), 1))
        p.drawLine(0, y0 + sh - 1, w, y0 + sh - 1)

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
            self._wf_dirty = True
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

        if self._hit_passband_edge(pos) is not None:
            self.setCursor(Qt.SizeHorCursor)
        else:
            self.setCursor(Qt.CrossCursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "pan_or_click" and not self._drag_moved and event.button() == Qt.LeftButton:
            freq = int(round(self.x_to_freq(event.position().x())))
            self.frequency_selected.emit(freq)
        self._drag_mode = None
        self._drag_moved = False
        self.setCursor(Qt.CrossCursor)

    def leaveEvent(self, event) -> None:
        self._hover_freq = None
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.angleDelta().x()
        if delta == 0:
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
            self._wf_dirty = True
            self.update()
            return

        # Normal Scroll -> Tune up/down by current tuning step
        self.step_requested.emit(1 if delta > 0 else -1)
