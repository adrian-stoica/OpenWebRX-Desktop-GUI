"""Local PC RTTY (Baudot ITA2) and NAVTEX / SITOR-B (CCIR-476 FEC) Decoders.

Pure-NumPy quadrature matched-tone FSK demodulators with zero SciPy dependency:
- RttyDecoder: 45.45 baud / 170 Hz (HAM), 50 baud / 450 Hz (DDH47 weather), etc.
- NavtexDecoder: 100 baud / 170 Hz (518 kHz & 490 kHz), CCIR-476 4-of-7 FEC + DX/RX interleaving.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Callable, Optional

import numpy as np

from ..filters import butter_sos, sos_filter_stateful


# ---------------------------------------------------------------------------
# Standard ITA2 / Baudot 5-bit tables (bit 0 = LSB transmitted first)
# ---------------------------------------------------------------------------
_ITA2_LTRS: dict[int, str] = {
    0x00: "",
    0x01: "E",
    0x02: "\n",
    0x03: "A",
    0x04: " ",
    0x05: "S",
    0x06: "I",
    0x07: "U",
    0x08: "\r",
    0x09: "D",
    0x0A: "R",
    0x0B: "J",
    0x0C: "N",
    0x0D: "F",
    0x0E: "C",
    0x0F: "K",
    0x10: "T",
    0x11: "Z",
    0x12: "L",
    0x13: "W",
    0x14: "H",
    0x15: "Y",
    0x16: "P",
    0x17: "Q",
    0x18: "O",
    0x19: "B",
    0x1A: "G",
    0x1B: "",  # FIGS
    0x1C: "M",
    0x1D: "X",
    0x1E: "V",
    0x1F: "",  # LTRS
}

_ITA2_FIGS: dict[int, str] = {
    0x00: "",
    0x01: "3",
    0x02: "\n",
    0x03: "-",
    0x04: " ",
    0x05: "'",
    0x06: "8",
    0x07: "7",
    0x08: "\r",
    0x09: "$",
    0x0A: "4",
    0x0B: "\a",
    0x0C: ",",
    0x0D: "!",
    0x0E: ":",
    0x0F: "(",
    0x10: "5",
    0x11: "+",
    0x12: ")",
    0x13: "2",
    0x14: "#",
    0x15: "6",
    0x16: "0",
    0x17: "1",
    0x18: "9",
    0x19: "?",
    0x1A: "&",
    0x1B: "",  # FIGS
    0x1C: ".",
    0x1D: "/",
    0x1E: "=",
    0x1F: "",  # LTRS
}


# ---------------------------------------------------------------------------
# ITU-R M.476-5 (CCIR-476) 7-bit constant-weight (4 ones, 3 zeros) tables
# Bits shifted in LSB-first: code = (code >> 1) | (bit << 6)
# 1 = B (Mark, lower RF tone -85 Hz in USB), 0 = Y (Space, higher RF tone +85 Hz in USB)
# ---------------------------------------------------------------------------
CCIR_LTRS = 0x5A
CCIR_FIGS = 0x36
CCIR_ALPHA = 0x0F  # Idle / Phasing 1 (RX slot)
CCIR_BETA = 0x33   # Idle Beta
CCIR_REP = 0x66    # Phasing 2 / RQ (DX slot)
CCIR_BLANK = 0x6A

CCIR_LTRS_TABLE: dict[int, str] = {
    0x47: "A",
    0x72: "B",
    0x1D: "C",
    0x53: "D",
    0x56: "E",
    0x1B: "F",
    0x35: "G",
    0x69: "H",
    0x4D: "I",
    0x17: "J",
    0x1E: "K",
    0x65: "L",
    0x39: "M",
    0x59: "N",
    0x71: "O",
    0x2D: "P",
    0x2E: "Q",
    0x55: "R",
    0x4B: "S",
    0x74: "T",
    0x4E: "U",
    0x3C: "V",
    0x27: "W",
    0x3A: "X",
    0x2B: "Y",
    0x63: "Z",
    0x5C: " ",
    0x78: "\r",
    0x6C: "\n",
}

CCIR_FIGS_TABLE: dict[int, str] = {
    0x47: "-",
    0x72: "?",
    0x1D: ":",
    0x53: "",
    0x56: "3",
    0x1B: "!",
    0x35: "&",
    0x69: "#",
    0x4D: "8",
    0x17: "'",
    0x1E: "(",
    0x65: ")",
    0x39: ".",
    0x59: ",",
    0x71: "9",
    0x2D: "0",
    0x2E: "1",
    0x55: "4",
    0x4B: "'",
    0x74: "5",
    0x4E: "7",
    0x3C: ";",
    0x27: "2",
    0x3A: "/",
    0x2B: "6",
    0x63: '"',
    0x5C: " ",
    0x78: "\r",
    0x6C: "\n",
}

_VALID_CCIR_CODES: frozenset[int] = frozenset(
    list(CCIR_LTRS_TABLE.keys())
    + [CCIR_LTRS, CCIR_FIGS, CCIR_ALPHA, CCIR_BETA, CCIR_REP, CCIR_BLANK]
)


def _is_valid_ccir(code: int) -> bool:
    return (code & 0x7F) in _VALID_CCIR_CODES


class _DualToneFskDemod:
    """Quadrature matched-tone dual-channel FSK envelope discriminator."""

    def __init__(self, sample_rate: int, f_mark: float, f_space: float, baud: float) -> None:
        self.sr = int(sample_rate)
        self.f_mark = float(f_mark)
        self.f_space = float(f_space)
        self.baud = float(baud)
        self._ph_m = 0.0
        self._ph_s = 0.0
        self._init_filters()

    def _init_filters(self) -> None:
        nyq = self.sr * 0.5
        # Cutoff ~0.75 * baud balances ISI vs noise rejection
        cutoff = max(20.0, min(self.baud * 0.85, abs(self.f_mark - self.f_space) * 0.48, nyq * 0.45))
        self._sos = butter_sos(2, cutoff / nyq, "lowpass")
        self._zi_mi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        self._zi_mq = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        self._zi_si = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        self._zi_sq = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def configure(self, sample_rate: int, f_mark: float, f_space: float, baud: float) -> None:
        changed = (
            int(sample_rate) != self.sr
            or abs(f_mark - self.f_mark) > 0.1
            or abs(f_space - self.f_space) > 0.1
            or abs(baud - self.baud) > 0.01
        )
        if not changed:
            return
        self.sr = int(sample_rate)
        self.f_mark = float(f_mark)
        self.f_space = float(f_space)
        self.baud = float(baud)
        self._init_filters()

    def reset(self) -> None:
        self._ph_m = 0.0
        self._ph_s = 0.0
        self._zi_mi.fill(0.0)
        self._zi_mq.fill(0.0)
        self._zi_si.fill(0.0)
        self._zi_sq.fill(0.0)

    def demodulate(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (disc, energy) arrays where disc > 0 means Mark (1), disc < 0 means Space (0)."""
        n = samples.size
        idx = np.arange(n, dtype=np.float64)
        om_m = 2.0 * math.pi * self.f_mark / float(self.sr)
        om_s = 2.0 * math.pi * self.f_space / float(self.sr)

        pm = self._ph_m + om_m * idx
        ps = self._ph_s + om_s * idx
        self._ph_m = float((self._ph_m + om_m * n) % (2.0 * math.pi))
        self._ph_s = float((self._ph_s + om_s * n) % (2.0 * math.pi))

        x = samples.astype(np.float64, copy=False)
        mi, self._zi_mi = sos_filter_stateful(self._sos, x * np.cos(pm), self._zi_mi)
        mq, self._zi_mq = sos_filter_stateful(self._sos, -x * np.sin(pm), self._zi_mq)
        si, self._zi_si = sos_filter_stateful(self._sos, x * np.cos(ps), self._zi_si)
        sq, self._zi_sq = sos_filter_stateful(self._sos, -x * np.sin(ps), self._zi_sq)

        env_m = np.hypot(mi, mq)
        env_s = np.hypot(si, sq)
        disc = (env_m - env_s).astype(np.float32)
        energy = (env_m + env_s).astype(np.float32)
        return disc, energy


class RttyDecoder:
    """Real-time local RTTY (Baudot ITA2) decoder supporting 45.45/170, 50/450, etc."""

    def __init__(
        self,
        sample_rate: int = 12000,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_text = on_text
        self._enabled = False
        self._sr = int(sample_rate)

        self._baud = 45.45
        self._shift_hz = 170.0
        self._center_hz = 1500.0
        self._reverse = False
        self._uos = True  # Unshift-On-Space

        self._demod = _DualToneFskDemod(
            self._sr,
            self._center_hz + self._shift_hz * 0.5,
            self._center_hz - self._shift_hz * 0.5,
            self._baud,
        )

        # UART receiver state
        self._state = "IDLE"  # 'IDLE' | 'START' | 'DATA' | 'STOP'
        self._prev_bit = 1
        self._timer = 0.0
        self._bit_idx = 0
        self._byte_val = 0
        self._figs = False
        self._last_cr = False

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
        shift_hz: Optional[float] = None,
        center_hz: Optional[float] = None,
        reverse: Optional[bool] = None,
        uos: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if baud is not None:
                self._baud = max(20.0, min(200.0, float(baud)))
            if shift_hz is not None:
                self._shift_hz = max(85.0, min(1200.0, float(shift_hz)))
            if center_hz is not None:
                self._center_hz = max(500.0, min(2800.0, float(center_hz)))
            if reverse is not None:
                self._reverse = bool(reverse)
            if uos is not None:
                self._uos = bool(uos)
            self._update_demod_locked()

    def _update_demod_locked(self) -> None:
        half = self._shift_hz * 0.5
        if self._reverse:
            f_mark = self._center_hz - half
            f_space = self._center_hz + half
        else:
            f_mark = self._center_hz + half
            f_space = self._center_hz - half
        self._demod.configure(self._sr, f_mark, f_space, self._baud)

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._demod.reset()
        self._state = "IDLE"
        self._prev_bit = 1
        self._timer = 0.0
        self._bit_idx = 0
        self._byte_val = 0
        self._figs = False
        self._last_cr = False

    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> str:
        with self._lock:
            if not self._enabled or samples.size == 0:
                return ""
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._update_demod_locked()
                self._reset_locked()
            baud = self._baud
            cb = self._on_text

        disc, energy = self._demod.demodulate(samples)
        spb = float(self._sr) / baud
        out_chars: list[str] = []

        # Simple squelch threshold so pure silence doesn't generate false start bits
        for i in range(disc.size):
            d = float(disc[i])
            e = float(energy[i])
            bit = 1 if (e < 1e-4 or d >= 0.0) else 0

            if self._state == "IDLE":
                # Falling edge Mark (1) -> Space (0) with real tone energy
                if self._prev_bit == 1 and bit == 0 and e >= 2e-4:
                    self._state = "START"
                    self._timer = 0.5 * spb
            elif self._state == "START":
                self._timer -= 1.0
                if self._timer <= 0.0:
                    if bit == 0:
                        self._state = "DATA"
                        self._bit_idx = 0
                        self._byte_val = 0
                        self._timer += spb
                    else:
                        self._state = "IDLE"
            elif self._state == "DATA":
                self._timer -= 1.0
                if self._timer <= 0.0:
                    self._byte_val |= (bit << self._bit_idx)
                    self._bit_idx += 1
                    self._timer += spb
                    if self._bit_idx >= 5:
                        self._state = "STOP"
            elif self._state == "STOP":
                self._timer -= 1.0
                if self._timer <= 0.0:
                    if bit == 1:
                        ch = self._decode_baudot(self._byte_val)
                        if ch:
                            out_chars.append(ch)
                    self._state = "IDLE"

            self._prev_bit = bit

        text = "".join(out_chars)
        if text and cb is not None:
            cb(text)
        return text

    def _decode_baudot(self, code: int) -> str:
        code &= 0x1F
        if code == 0x1F:
            self._figs = False
            return ""
        if code == 0x1B:
            self._figs = True
            return ""
        if code == 0x04:
            if self._uos:
                self._figs = False
            self._last_cr = False
            return " "
        if code == 0x08:  # CR
            self._last_cr = True
            return "\n"
        if code == 0x02:  # LF
            if self._last_cr:
                self._last_cr = False
                return ""
            return "\n"
        self._last_cr = False
        ch = _ITA2_FIGS.get(code, "") if self._figs else _ITA2_LTRS.get(code, "")
        return "" if ch == "\a" else ch


class NavtexDecoder:
    """Real-time local NAVTEX / SITOR-B (100 baud, 170 Hz, CCIR-476 FEC) decoder."""

    BAUD = 100.0
    SHIFT_HZ = 170.0

    def __init__(
        self,
        sample_rate: int = 12000,
        on_text: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_text = on_text
        self._on_status = on_status
        self._enabled = False
        self._sr = int(sample_rate)
        self._center_hz = 1000.0
        self._reverse = False

        # Standard USB NAVTEX: B ('1') = -85 Hz (lower), Y ('0') = +85 Hz (higher)
        self._demod = _DualToneFskDemod(
            self._sr,
            self._center_hz - 85.0,
            self._center_hz + 85.0,
            self.BAUD,
        )

        # Bit clock recovery (transition-locked NCO)
        self._prev_sign = 1
        self._bit_phase = 0.0

        # Framing & SITOR-B FEC state
        self._synced = False
        self._shift_reg = 0
        self._bit_count = 0
        self._recent_syms: deque[int] = deque(maxlen=64)
        self._is_rx_slot = False
        self._dx_history: deque[int] = deque([0, 0, 0], maxlen=3)
        self._bad_run = 0
        self._figs = False
        self._last_cr = False

    def set_callbacks(
        self,
        on_text: Optional[Callable[[str], None]],
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        with self._lock:
            self._on_text = on_text
            self._on_status = on_status

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if enabled and not self._enabled:
                self._reset_locked()
            self._enabled = bool(enabled)

    def configure(
        self,
        center_hz: Optional[float] = None,
        reverse: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if center_hz is not None:
                self._center_hz = max(500.0, min(2800.0, float(center_hz)))
            if reverse is not None:
                self._reverse = bool(reverse)
            self._update_demod_locked()

    def _update_demod_locked(self) -> None:
        half = self.SHIFT_HZ * 0.5
        if self._reverse:
            f_b = self._center_hz + half
            f_y = self._center_hz - half
        else:
            f_b = self._center_hz - half
            f_y = self._center_hz + half
        self._demod.configure(self._sr, f_b, f_y, self.BAUD)

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._demod.reset()
        self._prev_sign = 1
        self._bit_phase = 0.0
        self._synced = False
        self._shift_reg = 0
        self._bit_count = 0
        self._recent_syms.clear()
        self._is_rx_slot = False
        self._dx_history = deque([0, 0, 0], maxlen=3)
        self._bad_run = 0
        self._figs = False
        self._last_cr = False

    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> str:
        with self._lock:
            if not self._enabled or samples.size == 0:
                return ""
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._update_demod_locked()
                self._reset_locked()
            cb_text = self._on_text
            cb_st = self._on_status

        disc, energy = self._demod.demodulate(samples)
        spb = float(self._sr) / self.BAUD
        out_chars: list[str] = []
        status_msg: Optional[str] = None

        for i in range(disc.size):
            d = float(disc[i])
            e = float(energy[i])
            if e < 1.5e-4:
                continue

            sign = 1 if d >= 0.0 else 0
            # On transition, pull bit sampling phase gently toward bit boundary (0.0)
            if sign != self._prev_sign:
                err = self._bit_phase
                if err > 0.5 * spb:
                    err -= spb
                # PLL loop gain: nudge phase toward 0 at edge -> sample center at 0.5*spb
                self._bit_phase -= 0.22 * err
                self._prev_sign = sign

            prev_ph = self._bit_phase
            self._bit_phase += 1.0
            # Sample cleanly at bit midpoint (0.5 * spb)
            mid = 0.5 * spb
            if prev_ph < mid <= self._bit_phase:
                ch, st = self._push_bit(sign)
                if ch:
                    out_chars.append(ch)
                if st:
                    status_msg = st

            if self._bit_phase >= spb:
                self._bit_phase -= spb

        text = "".join(out_chars)
        if text and cb_text is not None:
            cb_text(text)
        if status_msg and cb_st is not None:
            cb_st(status_msg)
        return text

    def _push_bit(self, bit: int) -> tuple[str, Optional[str]]:
        # Shift LSB-first into 7-bit register
        self._shift_reg = ((self._shift_reg >> 1) | ((bit & 1) << 6)) & 0x7F

        if not self._synced:
            # Sliding 7-bit search: track symbol at every bit position via 7-phase ring
            # Simpler & rock-solid: store last 56 bits and check for phasing or FEC repeats!
            self._recent_syms.append(self._shift_reg)
            # Check for standard NAVTEX phasing: REP(0x66) then 7 bits later ALPHA(0x0F) then 7 bits later REP(0x66)
            if len(self._recent_syms) >= 15:
                s0 = self._recent_syms[-15]
                s1 = self._recent_syms[-8]
                s2 = self._recent_syms[-1]
                if s0 == CCIR_REP and s1 == CCIR_ALPHA and s2 == CCIR_REP:
                    self._synced = True
                    self._bit_count = 0
                    self._is_rx_slot = True  # Next 7-bit symbol is RX (ALPHA)
                    self._dx_history = deque([CCIR_REP, CCIR_REP, CCIR_REP], maxlen=3)
                    self._bad_run = 0
                    return "", "NAVTEX Sync (Phasing locked)"
                if s0 == CCIR_ALPHA and s1 == CCIR_REP and s2 == CCIR_ALPHA:
                    self._synced = True
                    self._bit_count = 0
                    self._is_rx_slot = False  # Next 7-bit symbol is DX (REP)
                    self._dx_history = deque([CCIR_REP, CCIR_REP, CCIR_REP], maxlen=3)
                    self._bad_run = 0
                    return "", "NAVTEX Sync (Phasing locked)"
            # Mid-message SITOR-B FEC sync: RX repeats DX from 5 symbols (35 bits) earlier
            if len(self._recent_syms) >= 50:
                rx2 = self._recent_syms[-1]
                dx2 = self._recent_syms[-36]
                rx1 = self._recent_syms[-15]
                dx1 = self._recent_syms[-50]
                if (
                    rx2 == dx2
                    and rx1 == dx1
                    and rx2 != rx1
                    and _is_valid_ccir(rx2)
                    and _is_valid_ccir(rx1)
                    and _is_valid_ccir(self._recent_syms[-8])
                    and _is_valid_ccir(self._recent_syms[-22])
                ):
                    self._synced = True
                    self._bit_count = 0
                    self._is_rx_slot = False  # Next 7-bit symbol is DX
                    self._dx_history = deque(
                        [0, self._recent_syms[-22], self._recent_syms[-8]],
                        maxlen=3,
                    )
                    self._bad_run = 0
                    return "", "NAVTEX Sync (FEC mid-message locked)"
            return "", None

        # Synced: collect 7 bits per CCIR-476 symbol
        self._bit_count += 1
        if self._bit_count < 7:
            return "", None
        self._bit_count = 0
        sym = self._shift_reg

        if not self._is_rx_slot:
            # DX slot: remember symbol for FEC comparison 5 slots (3 DX steps) later
            self._dx_history.append(sym)
            self._is_rx_slot = True
            return "", None

        # RX slot: pairs with DX from 2 DX-slots ago (dx_history[0], 5 symbols earlier)
        self._is_rx_slot = False
        dx_sym = self._dx_history[0]
        rx_sym = sym

        dx_ok = _is_valid_ccir(dx_sym)
        rx_ok = _is_valid_ccir(rx_sym)

        if dx_ok and rx_ok:
            chosen = dx_sym if dx_sym == rx_sym else (rx_sym if dx_sym in (CCIR_ALPHA, CCIR_REP) else dx_sym)
            self._bad_run = 0
        elif dx_ok:
            chosen = dx_sym
            self._bad_run = 0
        elif rx_ok:
            chosen = rx_sym
            self._bad_run = 0
        else:
            self._bad_run += 1
            if self._bad_run >= 12:
                self._synced = False
                self._recent_syms.clear()
                return "", "NAVTEX Sync lost — searching..."
            return "*", None

        # Skip phasing / idle characters cleanly
        if chosen in (CCIR_ALPHA, CCIR_BETA, CCIR_REP, CCIR_BLANK):
            return "", None
        if chosen == CCIR_LTRS:
            self._figs = False
            return "", None
        if chosen == CCIR_FIGS:
            self._figs = True
            return "", None

        ch = CCIR_FIGS_TABLE.get(chosen, "") if self._figs else CCIR_LTRS_TABLE.get(chosen, "")
        if ch == "\r":
            self._last_cr = True
            return "\n", None
        if ch == "\n":
            if self._last_cr:
                self._last_cr = False
                return "", None
            return "\n", None
        self._last_cr = False
        return ch, None
