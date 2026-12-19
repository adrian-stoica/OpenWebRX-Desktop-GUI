"""Local PC Maritime DSC (ITU-R M.493 Digital Selective Calling) Decoder.

Pure-NumPy 100 baud / 170 Hz FSK decoder (HF 2187.5 / 4207.5 / 6312 / 8414.5 /
12577 / 16804.5 kHz USB, standard audio center 1700 Hz):
- 10-bit self-checking symbol validation (7 info bits + 3-bit zero-count check)
- Phasing sync on DX(125) / RX(111..104)
- Time-diversity DX/RX FEC (5-slot DX history, 4 intervening symbols)
- ECC checksum verification & human-readable MMSI / Format / Category formatting
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import threading
from typing import Callable, Optional

import numpy as np

from .rtty_navtex import _DualToneFskDemod


_DSC_FORMATS: dict[int, str] = {
    102: "Geographical Area",
    112: "DISTRESS",
    114: "Group Call",
    116: "All Ships",
    120: "Selective",
    123: "Automated/Semi-Auto",
}

_DSC_CATEGORIES: dict[int, str] = {
    100: "Routine",
    108: "Safety",
    110: "Urgency",
    112: "DISTRESS",
}

_DSC_TELECOMMANDS: dict[int, str] = {
    100: "F3E/G3E Simplex",
    101: "F3E/G3E Duplex",
    103: "Polling",
    104: "Unable to comply",
    105: "End of call",
    106: "Data",
    109: "J3E Telephony",
    110: "Distress Ack",
    112: "Distress Relay",
    113: "F1B/J2B FEC",
    115: "F1B/J2B ARQ",
    118: "Test",
    121: "Ship Position",
    126: "No Info",
}

_DSC_EOS: dict[int, str] = {
    117: "ACK RQ",
    122: "ACK BQ",
    127: "EOS",
}


def decode_dsc_symbol(word10: int) -> Optional[int]:
    """Validate 10-bit ITU-R M.493 symbol (b0..b6 info LSB-first, b7..b9 zero-count MSB-first)."""
    val = word10 & 0x7F
    b7 = (word10 >> 7) & 1
    b8 = (word10 >> 8) & 1
    b9 = (word10 >> 9) & 1
    rx_zeros = (b7 << 2) | (b8 << 1) | b9
    actual_zeros = 7 - bin(val).count("1")
    return val if rx_zeros == actual_zeros else None


def encode_dsc_symbol(val: int) -> int:
    """Encode a 0..127 symbol into its 10-bit ITU-R M.493 word (LSB transmitted first)."""
    val &= 0x7F
    zeros = 7 - bin(val).count("1")
    b7 = (zeros >> 2) & 1
    b8 = (zeros >> 1) & 1
    b9 = zeros & 1
    return val | (b7 << 7) | (b8 << 8) | (b9 << 9)


def _syms_to_mmsi(syms: list[int]) -> str:
    digits = "".join(f"{s:02d}" for s in syms[:5] if 0 <= s <= 99)
    return digits[:9] if len(digits) >= 9 else digits


def _format_dsc_message(syms: list[int]) -> str:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    if len(syms) < 3:
        return f"[{ts}] DSC raw: {syms}"

    # Verify trailing ECC checksum (XOR of format + payload + EOS)
    ecc_ok = False
    if len(syms) >= 4:
        body = syms[:-1]
        ecc = 0
        for s in body:
            ecc ^= s
        ecc_ok = (ecc & 0x7F) == (syms[-1] & 0x7F)

    fmt_code = syms[0]
    fmt_name = _DSC_FORMATS.get(fmt_code, f"Fmt {fmt_code}")
    eos_code = syms[-2] if len(syms) >= 2 else -1
    eos_name = _DSC_EOS.get(eos_code, "")
    tag = "ECC OK" if ecc_ok else "ECC ?"

    if fmt_code == 112 and len(syms) >= 12:
        # Distress: fmt(112) + self_id(5) + nature(1) + coords(5) + utc(2) + tc(1) + eos + ecc
        src_mmsi = _syms_to_mmsi(syms[1:6])
        return f"[{ts}] DSC [{fmt_name}] From MMSI {src_mmsi} | syms={syms[6:-2]} ({eos_name}, {tag})"

    if fmt_code == 116 and len(syms) >= 10:
        # All Ships: fmt(116) + cat(1) + self_id(5) + tc1(1) + tc2(1) + ... + eos + ecc
        cat = _DSC_CATEGORIES.get(syms[1], f"Cat {syms[1]}")
        src_mmsi = _syms_to_mmsi(syms[2:7])
        tc1 = _DSC_TELECOMMANDS.get(syms[7], str(syms[7]))
        return f"[{ts}] DSC [{fmt_name} | {cat}] From MMSI {src_mmsi} | {tc1} ({eos_name}, {tag})"

    if fmt_code in (120, 114) and len(syms) >= 15:
        # Selective / Group: fmt + dst_mmsi(5) + cat(1) + src_mmsi(5) + tc1 + tc2 + ...
        dst_mmsi = _syms_to_mmsi(syms[1:6])
        cat = _DSC_CATEGORIES.get(syms[6], f"Cat {syms[6]}")
        src_mmsi = _syms_to_mmsi(syms[7:12])
        tc1 = _DSC_TELECOMMANDS.get(syms[12], str(syms[12]))
        return f"[{ts}] DSC [{fmt_name} | {cat}] {src_mmsi} -> {dst_mmsi} | {tc1} ({eos_name}, {tag})"

    return f"[{ts}] DSC [{fmt_name}] syms={syms[:-1]} ({tag})"


class DscDecoder:
    """Real-time local Maritime DSC (ITU-R M.493, 100 baud / 170 Hz) decoder."""

    BAUD = 100.0
    SHIFT_HZ = 170.0

    def __init__(
        self,
        sample_rate: int = 12000,
        on_message: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_message = on_message
        self._on_status = on_status
        self._enabled = False
        self._sr = int(sample_rate)
        self._center_hz = 1700.0
        self._reverse = False

        # ITU-R M.493 F1B in USB: B ('1') = -85 Hz (lower), Y ('0') = +85 Hz (higher)
        self._demod = _DualToneFskDemod(
            self._sr,
            self._center_hz - 85.0,
            self._center_hz + 85.0,
            self.BAUD,
        )

        self._prev_sign = 1
        self._bit_phase = 0.0

        # Phasing & FEC framing state
        self._synced = False
        self._shift_reg = 0
        self._bit_count = 0
        self._recent_words: deque[int] = deque(maxlen=40)
        self._is_rx_slot = False
        self._dx_hist: deque[Optional[int]] = deque([None] * 5, maxlen=5)
        self._msg_syms: list[int] = []
        self._in_msg = False
        self._eos_seen = False
        self._bad_run = 0

    def set_callbacks(
        self,
        on_message: Optional[Callable[[str], None]],
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        with self._lock:
            self._on_message = on_message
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
                self._center_hz = max(600.0, min(2600.0, float(center_hz)))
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
        self._recent_words.clear()
        self._is_rx_slot = False
        self._dx_hist = deque([None] * 5, maxlen=5)
        self._msg_syms.clear()
        self._in_msg = False
        self._eos_seen = False
        self._bad_run = 0

    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> list[str]:
        with self._lock:
            if not self._enabled or samples.size == 0:
                return []
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._update_demod_locked()
                self._reset_locked()
            cb_msg = self._on_message
            cb_st = self._on_status

        disc, energy = self._demod.demodulate(samples)
        spb = float(self._sr) / self.BAUD
        mid = 0.5 * spb
        emitted: list[str] = []
        status_msg: Optional[str] = None

        for i in range(disc.size):
            e = float(energy[i])
            if e < 1.5e-4:
                continue
            sign = 1 if float(disc[i]) >= 0.0 else 0
            if sign != self._prev_sign:
                err = self._bit_phase
                if err > 0.5 * spb:
                    err -= spb
                self._bit_phase -= 0.22 * err
                self._prev_sign = sign

            prev_ph = self._bit_phase
            self._bit_phase += 1.0
            if prev_ph < mid <= self._bit_phase:
                msg, st = self._push_bit(sign)
                if msg:
                    emitted.append(msg)
                if st:
                    status_msg = st

            if self._bit_phase >= spb:
                self._bit_phase -= spb

        if emitted and cb_msg is not None:
            for m in emitted:
                cb_msg(m)
        if status_msg and cb_st is not None:
            cb_st(status_msg)
        return emitted

    def _push_bit(self, bit: int) -> tuple[Optional[str], Optional[str]]:
        self._shift_reg = ((self._shift_reg >> 1) | ((bit & 1) << 9)) & 0x3FF

        if not self._synced:
            self._recent_words.append(self._shift_reg)
            # Detect DSC phasing: DX(125) -> 10 bits later RX(rx_n in 105..111) -> 10 bits later DX(125) -> 10 bits later RX(rx_n - 1)
            if len(self._recent_words) >= 31:
                s0 = decode_dsc_symbol(self._recent_words[-31])
                s1 = decode_dsc_symbol(self._recent_words[-21])
                s2 = decode_dsc_symbol(self._recent_words[-11])
                s3 = decode_dsc_symbol(self._recent_words[-1])
                if s0 == 125 and s2 == 125 and s1 is not None and s3 is not None and 105 <= s1 <= 111 and s3 == s1 - 1:
                    self._synced = True
                    self._bit_count = 0
                    self._is_rx_slot = False  # Next 10-bit symbol is DX
                    self._dx_hist = deque([125, 125, 125, 125, 125], maxlen=5)
                    self._msg_syms.clear()
                    self._in_msg = False
                    self._eos_seen = False
                    self._bad_run = 0
                    return None, f"DSC Phasing locked (RX={s3})"
            return None, None

        self._bit_count += 1
        if self._bit_count < 10:
            return None, None
        self._bit_count = 0
        sym = decode_dsc_symbol(self._shift_reg)

        if not self._is_rx_slot:
            self._dx_hist.append(sym)
            self._is_rx_slot = True
            return None, None

        # RX slot pairs with DX from 4 DX-steps earlier (dx_hist[0])
        self._is_rx_slot = False
        dx_sym = self._dx_hist[0]
        rx_sym = sym

        # Still in phasing RX countdown (104..111)? Ignore until message RX begins!
        if not self._in_msg and rx_sym is not None and 104 <= rx_sym <= 111:
            return None, None

        chosen: Optional[int]
        if dx_sym is not None and rx_sym is not None:
            chosen = dx_sym if dx_sym == rx_sym else (rx_sym if dx_sym == 125 else dx_sym)
            self._bad_run = 0
        elif dx_sym is not None:
            chosen = dx_sym
            self._bad_run = 0
        elif rx_sym is not None:
            chosen = rx_sym
            self._bad_run = 0
        else:
            self._bad_run += 1
            if self._bad_run >= 8:
                self._synced = False
                self._recent_words.clear()
                return None, "DSC sync lost — waiting..."
            return None, None

        if chosen == 125 and not self._in_msg:
            return None, None

        # First format specifier is repeated twice at start of ITU-R M.493 message
        if not self._in_msg:
            if chosen in _DSC_FORMATS:
                self._in_msg = True
                self._msg_syms = [chosen]
                self._eos_seen = False
            return None, None

        # Skip the duplicate second format specifier right after the first
        if len(self._msg_syms) == 1 and chosen == self._msg_syms[0]:
            return None, None

        self._msg_syms.append(chosen)

        if self._eos_seen:
            # This symbol is the ECC checksum — finalize and emit!
            formatted = _format_dsc_message(self._msg_syms)
            self._synced = False
            self._recent_words.clear()
            self._in_msg = False
            self._eos_seen = False
            self._msg_syms.clear()
            return formatted, "DSC message decoded — waiting..."

        if chosen in _DSC_EOS:
            self._eos_seen = True
        elif len(self._msg_syms) > 48:
            self._synced = False
            self._recent_words.clear()
            self._in_msg = False
            return None, "DSC frame overflow — reset"

        return None, None
