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
        on_phase_locked: Optional[Callable[[int], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_line = on_line
        self._on_phase_locked = on_phase_locked
        self._enabled = False
        self._sr = int(sample_rate)

        self._lpm = 120.0  # 120 lines per minute (0.5 s/line)
        self._slant_ppm = 0.0  # Fine sample-rate / slant correction (-500..+500 ppm)
        self._phase_shift = 0  # Horizontal pixel phase offset (0..LINE_WIDTH-1)
        self._output_raw_phase = False  # When True, UI owns display roll (zero thread race)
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
        self._phase_candidates: list[int] = []
        self._phase_polarity: str = ""
        self._phase_miss = 0

    def _init_filters(self) -> None:
        nyq = self._sr * 0.5
        # ±600 Hz baseband filter around 1900 Hz (passes 1300..2500 Hz cleanly)
        self._sos_iq = butter_sos(4, min(650.0, nyq * 0.45) / nyq, "lowpass")
        self._zi_i = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)
        self._zi_q = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)

        # Gentle post-discriminator smoothing (~1200 Hz)
        self._sos_vid = butter_sos(2, min(1100.0, nyq * 0.45) / nyq, "lowpass")
        self._zi_vid = np.zeros((self._sos_vid.shape[0], 2), dtype=np.float64)

    def set_callback(
        self,
        on_line: Optional[Callable[[np.ndarray], None]],
        on_phase_locked: Optional[Callable[[int], None]] = None,
    ) -> None:
        with self._lock:
            self._on_line = on_line
            if on_phase_locked is not None:
                self._on_phase_locked = on_phase_locked

    def set_output_raw_phase(self, raw: bool) -> None:
        """When True, emit unshifted scanlines so the UI can roll all past & future lines live."""
        with self._lock:
            self._output_raw_phase = bool(raw)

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
            self._phase_candidates.clear()
            self._phase_polarity = ""
            self._phase_miss = 0

    def disarm_auto_phase(self) -> None:
        with self._lock:
            self._auto_phase_armed = False
            self._phase_candidates.clear()
            self._phase_polarity = ""
            self._phase_miss = 0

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
        self._phase_candidates.clear()
        self._phase_polarity = ""
        self._phase_miss = 0

    @classmethod
    def _detect_phasing_pulse(cls, px: np.ndarray) -> Optional[tuple[int, str]]:
        """Detect a true WEFAX phasing line without false-triggering on weather maps.

        Supports:
        - Standard WMO/DWD phasing: ~95% black (1500 Hz) + ~5% white pulse (2300 Hz).
        - Inverted legacy phasing: ~95% white + ~5% black pulse (strict single-pulse check).
        Returns (pulse_center_px, polarity) or None.
        """
        w = cls.LINE_WIDTH
        pulse_w = 90  # ~5% of 1809 px
        dark_mask = px < 115
        bright_mask = px > 155
        dark_frac = float(np.mean(dark_mask))
        bright_frac = float(np.mean(bright_mask))

        # 1. WMO / DWD standard: solid black line with a single ~5% white phasing bar
        if dark_frac >= 0.78 and 0.02 <= bright_frac <= 0.14:
            sig = bright_mask.astype(np.float32)
            ext = np.concatenate((sig, sig[: pulse_w - 1]))
            csum = np.empty(ext.size + 1, dtype=np.float32)
            csum[0] = 0.0
            np.cumsum(ext, out=csum[1:])
            conv = csum[pulse_w:] - csum[:-pulse_w]
            best = int(np.argmax(conv))
            if conv[best] >= 42.0:
                center = (best + pulse_w // 2) % w
                # Verify bright pixels are concentrated in this single pulse (not spread noise)
                half_win = 85
                idx = np.arange(w)
                dist = np.minimum((idx - center) % w, (center - idx) % w)
                in_win = float(np.sum(bright_mask[dist <= half_win]))
                total_b = float(np.sum(bright_mask))
                if total_b > 0 and (in_win / total_b) >= 0.72:
                    return center, "wmo_white"

        # 2. Inverted phasing: pure white line with a single ~5% black bar (zero map features elsewhere)
        if bright_frac >= 0.85 and 0.02 <= dark_frac <= 0.10:
            sig = dark_mask.astype(np.float32)
            ext = np.concatenate((sig, sig[: pulse_w - 1]))
            csum = np.empty(ext.size + 1, dtype=np.float32)
            csum[0] = 0.0
            np.cumsum(ext, out=csum[1:])
            conv = csum[pulse_w:] - csum[:-pulse_w]
            best = int(np.argmax(conv))
            if conv[best] >= 50.0:
                center = (best + pulse_w // 2) % w
                half_win = 75
                idx = np.arange(w)
                dist = np.minimum((idx - center) % w, (center - idx) % w)
                in_win = float(np.sum(dark_mask[dist <= half_win]))
                total_d = float(np.sum(dark_mask))
                if total_d > 0 and (in_win / total_d) >= 0.88:
                    return center, "inv_black"

        return None

    @classmethod
    def _circ_dist(cls, a: int, b: int) -> int:
        w = cls.LINE_WIDTH
        d = abs(a - b) % w
        return min(d, w - d)

    @classmethod
    def _circ_mean(cls, vals: list[int]) -> int:
        w = cls.LINE_WIDTH
        angles = [2.0 * math.pi * v / w for v in vals]
        sx = sum(math.cos(a) for a in angles)
        sy = sum(math.sin(a) for a in angles)
        ang = math.atan2(sy, sx) % (2.0 * math.pi)
        return int(round(ang * w / (2.0 * math.pi))) % w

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
            cb_phase = self._on_phase_locked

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
        locked_phase_evt: Optional[int] = None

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

                # Multi-line consistent WMO/DWD Auto-Phase detection (no map false positives)
                if self._auto_phase_armed:
                    hit = self._detect_phasing_pulse(px)
                    if hit is not None:
                        pos, pol = hit
                        self._phase_miss = 0
                        if (
                            self._phase_candidates
                            and pol == self._phase_polarity
                            and self._circ_dist(pos, self._phase_candidates[-1]) <= 30
                        ):
                            self._phase_candidates.append(pos)
                        else:
                            self._phase_candidates = [pos]
                            self._phase_polarity = pol

                        need_hits = 6 if pol == "wmo_white" else 8
                        if len(self._phase_candidates) >= need_hits:
                            locked = self._circ_mean(self._phase_candidates)
                            self._phase_shift = locked
                            self._auto_phase_armed = False
                            self._phase_candidates.clear()
                            self._phase_polarity = ""
                            locked_phase_evt = locked
                    else:
                        if self._phase_candidates:
                            self._phase_miss += 1
                            if self._phase_miss > 2:
                                self._phase_candidates.clear()
                                self._phase_polarity = ""
                                self._phase_miss = 0

                if not self._output_raw_phase and self._phase_shift:
                    px = np.roll(px, -self._phase_shift)

                self._lines_decoded += 1
                emitted.append(px)

        if locked_phase_evt is not None and cb_phase is not None:
            cb_phase(locked_phase_evt)
        if cb is not None:
            for line in emitted:
                cb(line)
        return emitted
