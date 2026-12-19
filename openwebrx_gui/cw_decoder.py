"""Local PC CW (Morse Code) Decoder with Auto-Pitch (AFC) & Auto-WPM Tracking.

Inspired by fldigi's CW modem: narrowband quadrature matched envelope detector,
instant Auto-Pitch lock, QSB-adaptive hysteresis with proper persistence
debounce, and automatic 2-cluster dit/dah WPM tracking (5..50 WPM).
"""

from __future__ import annotations

import collections
import math
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .filters import bessel4_lowpass_sos, sos_filter_stateful


MORSE_TABLE: dict[str, str] = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E",
    "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",
    "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O",
    ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",
    "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y",
    "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
    ".-.-.-": ".", "--..--": ",", "..--..": "?", "-..-.": "/",
    "-....-": "-", "-.--.": "(", "-.--.-": ")", "---...": ":",
    "-...-": "=", ".-.-.": "+", ".--.-.": "@", ".----.": "'",
    "-.-.--": "!", ".-..-.": '"',
    # Common HAM prosigns
    "...-.-": " <SK> ",
    "-.-.-": " <CT> ",
    ".-...": " <AS> ",
    "-...-.-": " <BK> ",
}


@dataclass
class CWTelemetry:
    enabled: bool = False
    wpm: float = 20.0
    pitch_hz: float = 780.0
    auto_pitch: bool = True
    key_down: bool = False
    snr_db: float = 0.0
    pending_symbols: str = ""


class CWDecoder:
    """Real-time CW audio decoder with quadrature tone tracking & adaptive WPM."""

    ENV_RATE = 500  # 2 ms envelope resolution (clean up to 50+ WPM)

    def __init__(self, sample_rate: int = 12000, on_text: Optional[Callable[[str], None]] = None) -> None:
        self._lock = threading.Lock()
        self._on_text = on_text

        # User settings
        self._enabled = False
        self._auto_pitch = True
        self._target_pitch_hz = 780.0
        self._pitch_min_hz = 380.0
        self._pitch_max_hz = 1250.0
        self._snr_squelch_db = 4.5

        # DSP state
        self._sr = int(sample_rate)
        self._decim = max(1, round(self._sr / self.ENV_RATE))
        self._eff_env_rate = self._sr / float(self._decim)
        self._dt_ms = 1000.0 / self._eff_env_rate

        self._phase = 0.0
        self._pitch_hz = 780.0
        self._pitch_buf = np.zeros(1024, dtype=np.float32)
        self._pitch_fill = 0
        self._cand_pitch: Optional[float] = None
        self._cand_hits = 0

        # Narrowband baseband I/Q LPF (4th-order Bessel-like smooth @ 52 Hz)
        self._init_lpf()

        # Adaptive envelope detector (handles QSB fading)
        self._env_low = 0.005
        self._env_high = 0.02
        self._key_down = False
        self._state_ms = 0.0
        self._debounce_ms = 0.0
        self._snr_db = 0.0

        # Adaptive WPM & symbol timing state
        self._dit_ms = 60.0  # 20 WPM initial (1200 / 20)
        self._recent_durs: collections.deque[float] = collections.deque(maxlen=24)
        self._symbols: list[str] = []
        self._char_emitted = True
        self._word_emitted = True

    def _init_lpf(self) -> None:
        nyq = self._sr * 0.5
        # 55 Hz low-pass rejects adjacent CW stations & gives huge SNR gain
        # while keeping crisp rise time (~6 ms) for up to 45 WPM (26 ms dit)
        cutoff = min(55.0, nyq * 0.35) / nyq
        self._sos_iq = bessel4_lowpass_sos(cutoff)
        self._zi_i = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)
        self._zi_q = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)

    # ------------------------------------------------------------------
    # Configuration API (thread-safe)
    # ------------------------------------------------------------------
    def set_callback(self, on_text: Optional[Callable[[str], None]]) -> None:
        with self._lock:
            self._on_text = on_text

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if enabled and not self._enabled:
                self._reset_state_locked()
            self._enabled = bool(enabled)

    def set_auto_pitch(self, auto: bool) -> None:
        with self._lock:
            self._auto_pitch = bool(auto)
            if not auto:
                self._pitch_hz = self._target_pitch_hz

    def set_pitch(self, hz: float) -> None:
        with self._lock:
            hz = max(300.0, min(1500.0, float(hz)))
            self._target_pitch_hz = hz
            if not self._auto_pitch:
                self._pitch_hz = hz

    def set_squelch_db(self, db: float) -> None:
        with self._lock:
            self._snr_squelch_db = max(1.0, min(18.0, float(db)))

    def reset_wpm(self, wpm: float = 20.0) -> None:
        with self._lock:
            wpm = max(5.0, min(50.0, float(wpm)))
            self._dit_ms = 1200.0 / wpm
            self._recent_durs.clear()
            self._symbols.clear()
            self._char_emitted = True
            self._word_emitted = True

    def reset(self) -> None:
        with self._lock:
            self._reset_state_locked()

    def _reset_state_locked(self) -> None:
        self._env_low = 0.005
        self._env_high = 0.02
        self._key_down = False
        self._state_ms = 0.0
        self._debounce_ms = 0.0
        self._symbols.clear()
        self._char_emitted = True
        self._word_emitted = True
        self._pitch_fill = 0
        self._cand_pitch = None
        self._cand_hits = 0
        self._zi_i.fill(0.0)
        self._zi_q.fill(0.0)

    def get_telemetry(self) -> CWTelemetry:
        with self._lock:
            wpm = 1200.0 / max(20.0, self._dit_ms)
            return CWTelemetry(
                enabled=self._enabled,
                wpm=wpm,
                pitch_hz=self._pitch_hz,
                auto_pitch=self._auto_pitch,
                key_down=self._key_down,
                snr_db=self._snr_db,
                pending_symbols="".join(self._symbols),
            )

    # ------------------------------------------------------------------
    # Audio Processing (called from DSP worker thread)
    # ------------------------------------------------------------------
    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> str:
        """Process a block of mono float32 audio and return any newly decoded text."""
        with self._lock:
            if not self._enabled or samples.size == 0:
                return ""
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._decim = max(1, round(self._sr / self.ENV_RATE))
                self._eff_env_rate = self._sr / float(self._decim)
                self._dt_ms = 1000.0 / self._eff_env_rate
                self._init_lpf()
                self._reset_state_locked()

            auto_pitch = self._auto_pitch
            pitch_hz = self._pitch_hz
            squelch_db = self._snr_squelch_db
            cb = self._on_text

        # 1. Auto-Pitch estimation (fast snap on new station, gentle AFC when locked)
        if auto_pitch:
            new_pitch = self._update_pitch_estimate(samples)
            if new_pitch is not None:
                with self._lock:
                    if abs(new_pitch - self._pitch_hz) <= 30.0:
                        # Smoothly track small drift
                        self._pitch_hz = 0.78 * self._pitch_hz + 0.22 * new_pitch
                        self._cand_pitch = None
                        self._cand_hits = 0
                    else:
                        # New station at different pitch: snap immediately once confirmed
                        if self._cand_pitch is not None and abs(new_pitch - self._cand_pitch) <= 25.0:
                            self._cand_hits += 1
                        else:
                            self._cand_pitch = new_pitch
                            self._cand_hits = 1
                        if self._cand_hits >= 1:
                            self._pitch_hz = new_pitch
                            self._cand_pitch = None
                            self._cand_hits = 0
                            # New pitch => likely a new operator -> reset WPM history for instant re-lock
                            self._recent_durs.clear()
                            self._zi_i.fill(0.0)
                            self._zi_q.fill(0.0)
                    pitch_hz = self._pitch_hz

        # 2. Quadrature down-conversion to baseband at detected CW pitch
        n = samples.size
        omega = 2.0 * math.pi * pitch_hz / float(self._sr)
        phases = self._phase + omega * np.arange(n, dtype=np.float64)
        self._phase = float((self._phase + omega * n) % (2.0 * math.pi))

        mix_i = samples * np.cos(phases)
        mix_q = samples * np.sin(phases)

        filt_i, self._zi_i = sos_filter_stateful(self._sos_iq, mix_i, self._zi_i)
        filt_q, self._zi_q = sos_filter_stateful(self._sos_iq, mix_q, self._zi_q)

        # Envelope magnitude decimated to ~500 Hz (2 ms/sample)
        env = np.hypot(filt_i, filt_q)[:: self._decim].astype(np.float32)
        if env.size == 0:
            return ""

        # 3. Adaptive threshold + proper persistence debounce + Auto-WPM
        decoded_chunks: list[str] = []
        dt_ms = self._dt_ms
        min_ratio = 10.0 ** (squelch_db / 20.0)
        debounce_req_ms = 8.0  # 4 envelope samples -> rejects impulse spikes cleanly

        with self._lock:
            env_low = self._env_low
            env_high = self._env_high
            key_down = self._key_down
            state_ms = self._state_ms
            debounce_ms = self._debounce_ms

            for val in env:
                v = float(val)

                # Track peak envelope (fast attack, moderate QSB release ~0.7s)
                if v > env_high:
                    env_high = 0.70 * env_high + 0.30 * v
                else:
                    env_high = 0.997 * env_high + 0.003 * v

                # Track noise floor (fast drop, very slow upward drift during key-up)
                if v < env_low:
                    env_low = 0.82 * env_low + 0.18 * v
                elif v < env_low * 1.9:
                    env_low = 0.994 * env_low + 0.006 * v
                else:
                    env_low = 0.9998 * env_low + 0.0002 * v

                env_low = max(1e-5, env_low)
                env_high = max(env_low * 1.05, env_high)

                ratio = env_high / env_low
                has_signal = ratio >= min_ratio

                span = env_high - env_low
                thresh_on = env_low + 0.48 * span
                thresh_off = env_low + 0.32 * span

                want_down = has_signal and (v > thresh_on if not key_down else v > thresh_off)

                if want_down == key_down:
                    state_ms += dt_ms + debounce_ms
                    debounce_ms = 0.0

                    # Flush character / word space while key is UP
                    if not key_down:
                        if not self._char_emitted and state_ms >= self._dit_ms * 2.1:
                            ch = self._flush_char_locked()
                            if ch:
                                decoded_chunks.append(ch)
                            self._char_emitted = True
                            self._word_emitted = False
                        elif self._char_emitted and not self._word_emitted and state_ms >= self._dit_ms * 5.2:
                            decoded_chunks.append(" ")
                            self._word_emitted = True
                else:
                    # Require the NEW state to persist >= debounce_req_ms before committing!
                    debounce_ms += dt_ms
                    if debounce_ms >= debounce_req_ms:
                        if key_down:
                            # Finished a verified key-down element (dit or dah)
                            self._record_element_locked(state_ms)
                            self._char_emitted = False
                            self._word_emitted = False
                        key_down = want_down
                        state_ms = debounce_ms
                        debounce_ms = 0.0

            self._env_low = env_low
            self._env_high = env_high
            self._key_down = key_down
            self._state_ms = state_ms
            self._debounce_ms = debounce_ms
            self._snr_db = max(0.0, 20.0 * math.log10(max(1.0, env_high / max(1e-6, env_low))))

        out_text = "".join(decoded_chunks)
        if out_text and cb is not None:
            cb(out_text)
        return out_text

    # ------------------------------------------------------------------
    # Auto-Pitch & Auto-WPM Internals
    # ------------------------------------------------------------------
    def _update_pitch_estimate(self, samples: np.ndarray) -> Optional[float]:
        n = samples.size
        buf_len = self._pitch_buf.size
        if n >= buf_len:
            self._pitch_buf[:] = samples[-buf_len:]
            self._pitch_fill = buf_len
        else:
            self._pitch_buf[:-n] = self._pitch_buf[n:]
            self._pitch_buf[-n:] = samples
            self._pitch_fill = min(buf_len, self._pitch_fill + n)

        if self._pitch_fill < buf_len:
            return None

        # Zero-pad 2x (2048 pts -> 5.86 Hz/bin at 12 kHz) with Hann window
        n_fft = buf_len * 2
        win = np.hanning(buf_len).astype(np.float32)
        spec = np.abs(np.fft.rfft(self._pitch_buf * win, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self._sr)

        mask = (freqs >= self._pitch_min_hz) & (freqs <= self._pitch_max_hz)
        if not np.any(mask):
            return None
        sub = spec[mask]
        sub_f = freqs[mask]
        med = float(np.median(sub)) + 1e-9
        peak_idx = int(np.argmax(sub))
        peak_val = float(sub[peak_idx])

        # Require a strong, genuine narrowband CW tone (> 6.5x median = +16 dB FFT SNR)
        # so silence/band-noise peaks never pull the pitch away!
        if peak_val < med * 6.5:
            return None

        # Parabolic interpolation around peak bin for ~1 Hz pitch accuracy
        if 0 < peak_idx < sub.size - 1:
            y0, y1, y2 = float(sub[peak_idx - 1]), peak_val, float(sub[peak_idx + 1])
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
            df = float(sub_f[1] - sub_f[0])
            return float(sub_f[peak_idx] + delta * df)
        return float(sub_f[peak_idx])

    def _record_element_locked(self, dur_ms: float) -> None:
        # Ignore ultra-short glitches or continuous tuning carriers > 900 ms
        if dur_ms < 16.0 or dur_ms > 900.0:
            return

        # Update WPM estimator BEFORE classifying when history is young so
        # the very first few elements of a new speed converge fast!
        self._recent_durs.append(dur_ms)
        self._update_wpm_locked()

        split = self._dit_ms * 2.0
        sym = "-" if dur_ms >= split else "."
        self._symbols.append(sym)
        if len(self._symbols) > 10:
            self._symbols = self._symbols[-10:]

    def _update_wpm_locked(self) -> None:
        if len(self._recent_durs) < 3:
            return

        durs = np.array(self._recent_durs, dtype=np.float32)
        d_min = float(np.percentile(durs, 15))
        d_max = float(np.percentile(durs, 85))

        if d_max >= d_min * 1.85:
            # Clean bimodal dit/dah cluster -> 1D 2-means refinement
            c1, c2 = d_min, d_max
            for _ in range(4):
                mid = 0.5 * (c1 + c2)
                g1 = durs[durs < mid]
                g2 = durs[durs >= mid]
                if g1.size > 0:
                    c1 = float(np.median(g1))
                if g2.size > 0:
                    c2 = float(np.median(g2))
            if 1.9 <= (c2 / max(1.0, c1)) <= 4.6:
                est_dit = 0.6 * c1 + 0.4 * (c2 / 3.0)
                est_dit = max(24.0, min(240.0, est_dit))  # 5..50 WPM
                # Snap quickly when just starting or after a big WPM jump
                if len(self._recent_durs) <= 6 or abs(est_dit - self._dit_ms) / max(1.0, self._dit_ms) > 0.25:
                    self._dit_ms = 0.35 * self._dit_ms + 0.65 * est_dit
                else:
                    self._dit_ms = 0.80 * self._dit_ms + 0.20 * est_dit
        else:
            med = float(np.median(durs))
            if med < self._dit_ms * 0.55:
                self._dit_ms = max(24.0, 0.5 * self._dit_ms + 0.5 * med)

    def _flush_char_locked(self) -> str:
        if not self._symbols:
            return ""
        code = "".join(self._symbols)
        self._symbols.clear()
        return MORSE_TABLE.get(code, "?")
