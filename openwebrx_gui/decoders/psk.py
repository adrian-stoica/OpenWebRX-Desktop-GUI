"""Local PC PSK31 / PSK63 (BPSK + Varicode) Decoder.

Pure-NumPy quadrature DBPSK receiver with:
- Auto-Pitch coarse FFT peak tracker (400..2500 Hz) + fine carrier AFC (costas/squaring)
- Early-Late envelope symbol timing recovery (31.25 baud PSK31 & 62.5 baud PSK63)
- Differential BPSK demodulator (0 = 180 deg reversal, 1 = constant phase)
- Full G3PLX PSK31 Varicode table ('00' character delimiter)
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..filters import butter_sos, sos_filter_stateful


# Official Peter Martinez (G3PLX) PSK31 Varicode table (transmitted MSB/left-bit first)
CHAR_TO_VARICODE: dict[str, str] = {
    "\b": "1011111111",
    "\t": "11101111",
    "\n": "11101",
    "\r": "11111",
    " ": "1",
    "!": "111111111",
    '"': "101011111",
    "#": "111110101",
    "$": "111011011",
    "%": "1011010101",
    "&": "1010111011",
    "'": "101111111",
    "(": "11111011",
    ")": "11110111",
    "*": "101101111",
    "+": "111011111",
    ",": "1110101",
    "-": "110101",
    ".": "1010111",
    "/": "110101111",
    "0": "10110111",
    "1": "10111101",
    "2": "11101101",
    "3": "11111111",
    "4": "101110111",
    "5": "101011011",
    "6": "101101011",
    "7": "110101101",
    "8": "110101011",
    "9": "110110111",
    ":": "11110101",
    ";": "110111101",
    "<": "111101101",
    "=": "1010101",
    ">": "111010111",
    "?": "1010101111",
    "@": "1010111101",
    "A": "1111101",
    "B": "11101011",
    "C": "10101101",
    "D": "10110101",
    "E": "1110111",
    "F": "11011011",
    "G": "11111101",
    "H": "101010101",
    "I": "1111111",
    "J": "111111101",
    "K": "101111101",
    "L": "11010111",
    "M": "10111011",
    "N": "11011101",
    "O": "10101011",
    "P": "11010101",
    "Q": "111011101",
    "R": "10101111",
    "S": "1101111",
    "T": "1101101",
    "U": "101010111",
    "V": "110110101",
    "W": "101011101",
    "X": "101110101",
    "Y": "101111011",
    "Z": "1010101101",
    "[": "1011101101",
    "\\": "111110111",
    "]": "111101111",
    "^": "1010111111",
    "_": "101101101",
    "`": "1011011111",
    "a": "1011",
    "b": "1011111",
    "c": "101111",
    "d": "101101",
    "e": "11",
    "f": "111101",
    "g": "1011011",
    "h": "101011",
    "i": "1101",
    "j": "111101011",
    "k": "10111111",
    "l": "11011",
    "m": "111011",
    "n": "1111",
    "o": "111",
    "p": "111111",
    "q": "110111111",
    "r": "10101",
    "s": "10111",
    "t": "101",
    "u": "110111",
    "v": "1111011",
    "w": "1101011",
    "x": "11011111",
    "y": "1011101",
    "z": "111010101",
    "{": "1010110111",
    "|": "110111011",
    "}": "1010110101",
    "~": "1011010111",
}

VARICODE_TO_CHAR: dict[str, str] = {v: k for k, v in CHAR_TO_VARICODE.items()}


@dataclass
class PskTelemetry:
    pitch_hz: float = 1000.0
    snr_db: float = 0.0
    locked: bool = False
    baud: float = 31.25


class PskDecoder:
    """Real-time local BPSK31 / BPSK63 decoder with Auto-Pitch AFC."""

    def __init__(
        self,
        sample_rate: int = 12000,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_text = on_text
        self._enabled = False
        self._sr = int(sample_rate)

        self._baud = 31.25  # 31.25 (PSK31) or 62.5 (PSK63)
        self._pitch_hz = 1000.0
        self._auto_pitch = True
        self._snr_db = 0.0
        self._locked = False

        # Baseband NCO & matched LPF
        self._lo_phase = 0.0
        self._init_filters()

        # Coarse FFT auto-pitch accumulator (2048 for PSK63 -> fast lock, 4096 for PSK31)
        self._fft_size = 2048 if self._baud > 45.0 else 4096
        self._fft_buf = np.zeros(self._fft_size, dtype=np.float32)
        self._fft_fill = 0
        self._fft_win = np.hanning(self._fft_size).astype(np.float32)

        # Symbol timing & DBPSK state
        self._sym_phase = 0.0
        self._early_mag = 0.0
        self._late_mag = 0.0
        self._prev_sym = complex(0.0, 0.0)
        self._env_ema = 1e-4
        self._noise_ema = 1e-4
        self._quality = 0.0

        # Varicode bit accumulator
        self._bits = ""
        self._zero_run = 0
        self._last_cr = False

    def _init_filters(self) -> None:
        nyq = self._sr * 0.5
        # Matched LPF ~1.1 * baud (34 Hz for PSK31, 69 Hz for PSK63)
        cutoff = max(25.0, min(self._baud * 1.15, nyq * 0.45))
        self._sos = butter_sos(2, cutoff / nyq, "lowpass")
        self._zi_i = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        self._zi_q = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def set_callback(self, on_text: Optional[Callable[[str], None]]) -> None:
        with self._lock:
            self._on_text = on_text

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if enabled and not self._enabled:
                self._reset_locked()
            self._enabled = bool(enabled)

    def configure(
        self,
        baud: Optional[float] = None,
        pitch_hz: Optional[float] = None,
        auto_pitch: Optional[bool] = None,
    ) -> None:
        with self._lock:
            reinit = False
            if baud is not None:
                new_b = 62.5 if float(baud) > 45.0 else 31.25
                if abs(new_b - self._baud) > 0.1:
                    self._baud = new_b
                    reinit = True
            if pitch_hz is not None:
                self._pitch_hz = max(350.0, min(2600.0, float(pitch_hz)))
            if auto_pitch is not None:
                self._auto_pitch = bool(auto_pitch)
            if reinit:
                self._fft_size = 2048 if self._baud > 45.0 else 4096
                self._fft_buf = np.zeros(self._fft_size, dtype=np.float32)
                self._fft_win = np.hanning(self._fft_size).astype(np.float32)
                self._init_filters()
                self._reset_locked()

    def get_telemetry(self) -> PskTelemetry:
        with self._lock:
            return PskTelemetry(
                pitch_hz=self._pitch_hz,
                snr_db=self._snr_db,
                locked=self._locked,
                baud=self._baud,
            )

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._lo_phase = 0.0
        self._zi_i.fill(0.0)
        self._zi_q.fill(0.0)
        self._fft_buf.fill(0.0)
        self._fft_fill = 0
        self._sym_phase = 0.0
        self._early_mag = 0.0
        self._late_mag = 0.0
        self._prev_sym = complex(0.0, 0.0)
        self._env_ema = 1e-4
        self._noise_ema = 1e-4
        self._quality = 0.0
        self._bits = ""
        self._zero_run = 0
        self._last_cr = False
        self._locked = False

    def _update_coarse_pitch(self, samples: np.ndarray) -> None:
        """Estimate strongest PSK signal center in 400..2500 Hz via smoothed FFT."""
        n = samples.size
        if n >= self._fft_size:
            self._fft_buf[:] = samples[-self._fft_size :]
            self._fft_fill = self._fft_size
        else:
            self._fft_buf[:-n] = self._fft_buf[n:]
            self._fft_buf[-n:] = samples
            self._fft_fill = min(self._fft_size, self._fft_fill + n)

        if self._fft_fill < self._fft_size:
            return

        spec = np.fft.rfft(self._fft_buf * self._fft_win)
        pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float64)
        bin_hz = float(self._sr) / float(self._fft_size)
        lo_bin = max(2, int(400.0 / bin_hz))
        hi_bin = min(pwr.size - 2, int(2500.0 / bin_hz))
        if hi_bin <= lo_bin + 12:
            return

        # Boxcar smoothing over ~1.4 * baud merges PSK idle dual-sidebands (±baud/2) into ONE peak at true center!
        k_half = max(3, int(round((self._baud * 0.72) / bin_hz)))
        kernel = np.ones(2 * k_half + 1, dtype=np.float64)
        kernel /= np.sum(kernel)
        band = pwr[lo_bin:hi_bin]
        smooth = np.convolve(band, kernel, mode="same")

        peak_idx = int(np.argmax(smooth))
        peak_val = float(smooth[peak_idx])
        med_val = float(np.median(smooth)) + 1e-12
        snr_db = 10.0 * math.log10(max(1.0, peak_val / med_val))

        # Power-weighted spectral centroid within ±0.9 * baud around boxcar peak
        # Accurately finds true carrier center for both idle (dual sideband) and active data!
        c_half = max(3, int(round((self._baud * 0.90) / bin_hz)))
        c0 = max(0, peak_idx - c_half)
        c1 = min(band.size, peak_idx + c_half + 1)
        seg = np.maximum(band[c0:c1] - med_val, 0.0)
        seg_sum = float(np.sum(seg))
        if seg_sum > 1e-12:
            bins = np.arange(c0, c1, dtype=np.float64)
            est_bin = float(np.sum(bins * seg) / seg_sum)
        else:
            est_bin = float(peak_idx)

        est_hz = (lo_bin + est_bin) * bin_hz
        with self._lock:
            self._snr_db = snr_db
            # Snap if far off & strong (beyond fine AFC pull-in range ±baud/5)
            if snr_db > 7.5 and abs(est_hz - self._pitch_hz) > self._baud * 0.22:
                self._pitch_hz = est_hz
                self._prev_sym = complex(0.0, 0.0)
                self._bits = ""
                self._zero_run = 0
                self._quality = 0.0

    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> str:
        with self._lock:
            if not self._enabled or samples.size == 0:
                return ""
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._init_filters()
                self._reset_locked()
            auto_p = self._auto_pitch
            cb = self._on_text

        if auto_p:
            self._update_coarse_pitch(samples)

        with self._lock:
            pitch = self._pitch_hz
            baud = self._baud

        # 1. Quadrature down-convert at pitch_hz -> matched baseband I/Q
        n = samples.size
        omega = 2.0 * math.pi * pitch / float(self._sr)
        phases = self._lo_phase + omega * np.arange(n, dtype=np.float64)
        self._lo_phase = float((self._lo_phase + omega * n) % (2.0 * math.pi))

        x = samples.astype(np.float64, copy=False)
        fi, self._zi_i = sos_filter_stateful(self._sos, x * np.cos(phases), self._zi_i)
        fq, self._zi_q = sos_filter_stateful(self._sos, -x * np.sin(phases), self._zi_q)

        spb = float(self._sr) / baud
        t_early = 0.25 * spb
        t_mid = 0.50 * spb
        t_late = 0.75 * spb
        out_chars: list[str] = []

        for i in range(n):
            z = complex(float(fi[i]), float(fq[i]))
            mag = abs(z)

            prev_ph = self._sym_phase
            self._sym_phase += 1.0

            if prev_ph < t_early <= self._sym_phase:
                self._early_mag = mag
            if prev_ph < t_mid <= self._sym_phase:
                # Sample symbol center -> Differential BPSK detection
                self._env_ema = 0.92 * self._env_ema + 0.08 * mag
                if mag > max(1.5e-4, 0.12 * self._env_ema):
                    prod = z * self._prev_sym.conjugate()
                    p_mag = abs(prod)
                    if p_mag > 1e-9:
                        bit = 1 if prod.real >= 0.0 else 0
                        coherence = abs(prod.real) / p_mag
                        self._quality = 0.65 * self._quality + 0.35 * coherence
                        # Fine carrier AFC via phase-doubling (eliminates 180 deg BPSK flips)
                        if auto_p:
                            phase_err = 0.5 * math.atan2(
                                (prod * prod).imag, (prod * prod).real
                            )
                            df_hz = phase_err * baud / (2.0 * math.pi)
                            with self._lock:
                                self._pitch_hz = max(
                                    350.0, min(2600.0, self._pitch_hz + 0.08 * df_hz)
                                )
                                self._locked = self._quality > 0.72
                        if self._quality > 0.72:
                            ch = self._push_bit(bit)
                            if ch:
                                out_chars.append(ch)
                        else:
                            self._bits = ""
                            self._zero_run = 0
                    self._prev_sym = z
                else:
                    with self._lock:
                        self._locked = False
                    self._prev_sym = z

            if prev_ph < t_late <= self._sym_phase:
                self._late_mag = mag

            if self._sym_phase >= spb:
                # Apply Early-Late envelope timing correction once per symbol at wrap
                # Peak of |z| occurs at symbol center; if late > early, center is later -> slow phase down.
                denom = self._early_mag + self._late_mag + 1e-6
                err = (self._late_mag - self._early_mag) / denom
                self._sym_phase -= spb + 0.14 * spb * err
                if self._sym_phase < -0.25 * spb:
                    self._sym_phase = -0.25 * spb
                elif self._sym_phase > 0.25 * spb:
                    self._sym_phase = 0.25 * spb

        text = "".join(out_chars)
        if text and cb is not None:
            cb(text)
        return text

    def _push_bit(self, bit: int) -> str:
        if bit == 0:
            self._zero_run += 1
            if self._zero_run == 2:
                # '00' character boundary: strip trailing '0' that belonged to delimiter
                code = self._bits[:-1] if self._bits.endswith("0") else self._bits
                self._bits = ""
                if code:
                    ch = VARICODE_TO_CHAR.get(code, "")
                    if ch == "\r":
                        self._last_cr = True
                        return "\n"
                    if ch == "\n":
                        if self._last_cr:
                            self._last_cr = False
                            return ""
                        return "\n"
                    if ch == "\b":
                        return ""
                    self._last_cr = False
                    return ch
            elif self._zero_run > 2:
                self._bits = ""
            else:
                if self._bits:
                    self._bits += "0"
        else:
            self._zero_run = 0
            self._bits += "1"
            if len(self._bits) > 12:
                # Invalid / noise run
                self._bits = ""
        return ""
