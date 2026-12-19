"""Local PC HF Weather FAX (WEFAX) Decoder (120 LPM, IOC 576 / 288).

Demodulates audio FM (1500 Hz = black, 2300 Hz = white, center 1900 Hz)
via analytic quadrature FM discrimination and renders grayscale scanlines
live with adjustable slant correction and manual/auto phase shift.
"""

from __future__ import annotations

import math
import threading
from typing import Callable, Optional

import numpy as np

from ..filters import butter_sos, sos_filter_stateful


class WefaxDecoder:
    """Real-time WEFAX audio-to-scanline decoder."""

    LINE_WIDTH = 1809  # Standard IOC 576 pixel width (pi * 576 = 1809.56)

    def __init__(
        self,
        sample_rate: int = 12000,
        on_line: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_line = on_line
        self._enabled = False
        self._sr = int(sample_rate)

        self._lpm = 120.0  # 120 lines per minute (0.5 s/line)
        self._slant_ppm = 0.0  # Fine sample-rate / slant correction (-500..+500 ppm)
        self._phase_shift = 0  # Horizontal pixel phase offset (0..LINE_WIDTH-1)
        self._invert = False

        # Quadrature FM demodulator centered at 1900 Hz
        self._lo_phase = 0.0
        self._prev_iq = complex(1.0, 0.0)
        self._init_filters()

        # Fractional line accumulator
        self._line_buf: list[np.ndarray] = []
        self._line_samples = 0
        self._frac_err = 0.0
        self._lines_decoded = 0
        self._auto_phase_armed = True
        self._phase_hits = 0

    def _init_filters(self) -> None:
        nyq = self._sr * 0.5
        # ±600 Hz baseband filter around 1900 Hz (passes 1300..2500 Hz cleanly)
        self._sos_iq = butter_sos(4, min(650.0, nyq * 0.45) / nyq, "lowpass")
        self._zi_i = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)
        self._zi_q = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)

        # Gentle post-discriminator smoothing (~1200 Hz)
        self._sos_vid = butter_sos(2, min(1100.0, nyq * 0.45) / nyq, "lowpass")
        self._zi_vid = np.zeros((self._sos_vid.shape[0], 2), dtype=np.float64)

    def set_callback(self, on_line: Optional[Callable[[np.ndarray], None]]) -> None:
        with self._lock:
            self._on_line = on_line

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if enabled and not self._enabled:
                self._reset_locked()
            self._enabled = bool(enabled)

    def set_lpm(self, lpm: float) -> None:
        with self._lock:
            self._lpm = max(60.0, min(240.0, float(lpm)))

    def set_slant_ppm(self, ppm: float) -> None:
        with self._lock:
            self._slant_ppm = max(-1000.0, min(1000.0, float(ppm)))

    def set_phase_shift(self, pixels: int) -> None:
        with self._lock:
            self._phase_shift = int(pixels) % self.LINE_WIDTH

    def arm_auto_phase(self) -> None:
        with self._lock:
            self._auto_phase_armed = True
            self._phase_hits = 0

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._lo_phase = 0.0
        self._prev_iq = complex(1.0, 0.0)
        self._zi_i.fill(0.0)
        self._zi_q.fill(0.0)
        self._zi_vid.fill(0.0)
        self._line_buf.clear()
        self._line_samples = 0
        self._frac_err = 0.0
        self._lines_decoded = 0
        self._auto_phase_armed = True
        self._phase_hits = 0

    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> list[np.ndarray]:
        with self._lock:
            if not self._enabled or samples.size == 0:
                return []
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._init_filters()
                self._reset_locked()
            lpm = self._lpm
            slant_ppm = self._slant_ppm
            cb = self._on_line

        # 1. Down-convert 1900 Hz center to baseband I/Q
        n = samples.size
        omega = 2.0 * math.pi * 1900.0 / float(self._sr)
        phases = self._lo_phase + omega * np.arange(n, dtype=np.float64)
        self._lo_phase = float((self._lo_phase + omega * n) % (2.0 * math.pi))

        mix_i = samples * np.cos(phases)
        mix_q = -samples * np.sin(phases)

        fi, self._zi_i = sos_filter_stateful(self._sos_iq, mix_i, self._zi_i)
        fq, self._zi_q = sos_filter_stateful(self._sos_iq, mix_q, self._zi_q)

        # 2. Quadrature FM discriminator -> instantaneous frequency offset (Hz)
        iq = fi + 1j * fq
        iq_prev = np.empty_like(iq)
        iq_prev[0] = self._prev_iq
        iq_prev[1:] = iq[:-1]
        self._prev_iq = complex(iq[-1])

        dphi = np.angle(iq * np.conj(iq_prev))
        inst_freq = 1900.0 + dphi * (self._sr / (2.0 * math.pi))

        # Smooth video frequency
        vid_hz, self._zi_vid = sos_filter_stateful(self._sos_vid, inst_freq, self._zi_vid)

        # Map 1500 Hz -> 0 (black), 2300 Hz -> 255 (white)
        lum = np.clip((vid_hz - 1500.0) * (255.0 / 800.0), 0.0, 255.0).astype(np.float32)

        # 3. Slice into exact scanlines (samples/line = sr * 60 / lpm * (1 + slant))
        exact_spl = (self._sr * 60.0 / lpm) * (1.0 + slant_ppm * 1e-6)
        emitted: list[np.ndarray] = []

        with self._lock:
            self._line_buf.append(lum)
            self._line_samples += lum.size

            while self._line_samples >= int(exact_spl):
                full = np.concatenate(self._line_buf) if len(self._line_buf) > 1 else self._line_buf[0]
                take = int(round(exact_spl + self._frac_err))
                if full.size < take:
                    self._line_buf = [full]
                    self._line_samples = full.size
                    break
                self._frac_err = (exact_spl + self._frac_err) - take
                raw_line = full[:take]
                rem = full[take:]
                self._line_buf = [rem] if rem.size > 0 else []
                self._line_samples = rem.size

                # Resample line cleanly to LINE_WIDTH pixels
                xp = np.linspace(0.0, 1.0, raw_line.size, dtype=np.float32)
                xq = np.linspace(0.0, 1.0, self.LINE_WIDTH, dtype=np.float32)
                px = np.interp(xq, xp, raw_line).astype(np.uint8)

                # Auto-phase detection: WEFAX phasing lines are 95% white + 5% black pulse
                if self._auto_phase_armed:
                    mean_l = float(np.mean(px))
                    min_l = float(np.min(px))
                    if mean_l > 175.0 and min_l < 70.0:
                        # Find center of the ~90 px black phasing bar
                        dark = (px < 100).astype(np.float32)
                        k = np.ones(75, dtype=np.float32)
                        conv = np.convolve(np.concatenate((dark, dark[:74])), k, mode="valid")
                        best = int(np.argmax(conv))
                        if conv[best] > 45.0:
                            self._phase_shift = (best + 37) % self.LINE_WIDTH
                            self._phase_hits += 1
                            if self._phase_hits >= 4:
                                self._auto_phase_armed = False

                if self._phase_shift:
                    px = np.roll(px, -self._phase_shift)

                self._lines_decoded += 1
                emitted.append(px)

        if cb is not None:
            for line in emitted:
                cb(line)
        return emitted
