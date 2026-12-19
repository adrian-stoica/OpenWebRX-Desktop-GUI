"""Local PC APRS / AX.25 Packet 1200 baud (Bell 202 AFSK) Decoder.

Pure-NumPy demodulator with zero SciPy dependency:
- Bell 202 AFSK quadrature matched-tone detector (1200 Hz / 2200 Hz @ 1200 baud)
- Transition-locked bit clock recovery + NRZI decoding
- HDLC 0x7E framing, bit unstuffing, and strict CRC-16-CCITT (FCS) verification
- AX.25 UI/Info frame parser emitting formatted `SRC>DST,PATH: payload` lines
"""

from __future__ import annotations

from datetime import datetime, timezone
import threading
from typing import Callable, Optional

import numpy as np

from .rtty_navtex import _DualToneFskDemod


def _crc16_ccitt(data: bytes) -> int:
    """Compute AX.25 / HDLC reflected CRC-16-CCITT (poly 0x8408, init 0xFFFF, final ~)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x8408
            else:
                crc >>= 1
    return crc ^ 0xFFFF


def _decode_ax25_addr(raw7: bytes) -> tuple[str, bool, bool]:
    """Decode a 7-byte AX.25 address field -> (CALL-SSID, has_been_repeated, is_last)."""
    chars = []
    for b in raw7[:6]:
        c = (b >> 1) & 0x7F
        if c != 0x20 and 32 <= c <= 126:
            chars.append(chr(c))
    ssid_byte = raw7[6]
    ssid = (ssid_byte >> 1) & 0x0F
    h_bit = bool(ssid_byte & 0x80)
    is_last = bool(ssid_byte & 0x01)
    call = "".join(chars).strip()
    if ssid > 0:
        call = f"{call}-{ssid}"
    return call, h_bit, is_last


def parse_ax25_frame(frame: bytes) -> Optional[str]:
    """Verify CRC-16 FCS and format an AX.25 frame as `SRC>DST,PATH: info`."""
    if len(frame) < 18:  # 7 dst + 7 src + 1 ctrl + 1 pid + 2 fcs
        return None
    body = frame[:-2]
    rx_fcs = frame[-2] | (frame[-1] << 8)
    if _crc16_ccitt(body) != rx_fcs:
        return None

    dst, _, dst_last = _decode_ax25_addr(body[0:7])
    src, _, is_last = _decode_ax25_addr(body[7:14])
    if not src or not dst:
        return None

    pos = 14
    digis: list[str] = []
    while not is_last and pos + 7 <= len(body) and len(digis) < 8:
        dcall, h_bit, is_last = _decode_ax25_addr(body[pos : pos + 7])
        if dcall:
            digis.append(dcall + ("*" if h_bit else ""))
        pos += 7

    if pos >= len(body):
        return None
    ctrl = body[pos]
    pos += 1
    # UI frame (0x03) or I-frame has a 1-byte PID before info
    if (ctrl & 0x03) == 0x03 and pos < len(body):
        pos += 1  # skip PID

    info_raw = body[pos:]
    info = info_raw.decode("latin-1", errors="replace").replace("\r", " ").replace("\n", " ").strip()
    path = f",{','.join(digis)}" if digis else ""
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    return f"[{ts}] {src}>{dst}{path}: {info}"


class AprsDecoder:
    """Real-time local 1200 baud Bell 202 AFSK / AX.25 / APRS decoder."""

    BAUD = 1200.0
    MARK_HZ = 1200.0
    SPACE_HZ = 2200.0

    def __init__(
        self,
        sample_rate: int = 12000,
        on_packet: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_packet = on_packet
        self._enabled = False
        self._sr = int(sample_rate)

        self._demod = _DualToneFskDemod(self._sr, self.MARK_HZ, self.SPACE_HZ, self.BAUD)
        # Override LPF cutoff to ~650 Hz (optimal for Bell 202 1200 baud)
        self._demod.configure(self._sr, self.MARK_HZ, self.SPACE_HZ, 800.0)

        # Bit clock recovery & NRZI / HDLC state
        self._prev_sign = 1
        self._bit_phase = 0.0
        self._prev_nrzi = 1
        self._shift_reg = 0
        self._in_frame = False
        self._ones_run = 0
        self._cur_byte = 0
        self._bit_idx = 0
        self._frame_buf = bytearray()
        self._packets_ok = 0

    def set_callback(self, on_packet: Optional[Callable[[str], None]]) -> None:
        with self._lock:
            self._on_packet = on_packet

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if enabled and not self._enabled:
                self._reset_locked()
            self._enabled = bool(enabled)

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._demod.reset()
        self._prev_sign = 1
        self._bit_phase = 0.0
        self._prev_nrzi = 1
        self._shift_reg = 0
        self._in_frame = False
        self._ones_run = 0
        self._cur_byte = 0
        self._bit_idx = 0
        self._frame_buf.clear()

    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> list[str]:
        with self._lock:
            if not self._enabled or samples.size == 0:
                return []
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._demod.configure(self._sr, self.MARK_HZ, self.SPACE_HZ, 800.0)
                self._reset_locked()
            cb = self._on_packet

        disc, energy = self._demod.demodulate(samples)
        spb = float(self._sr) / self.BAUD
        mid = 0.5 * spb
        emitted: list[str] = []

        for i in range(disc.size):
            e = float(energy[i])
            if e < 1.5e-4:
                continue
            sign = 1 if float(disc[i]) >= 0.0 else 0

            # PLL transition lock onto bit boundaries
            if sign != self._prev_sign:
                err = self._bit_phase
                if err > 0.5 * spb:
                    err -= spb
                self._bit_phase -= 0.25 * err
                self._prev_sign = sign

            prev_ph = self._bit_phase
            self._bit_phase += 1.0
            if prev_ph < mid <= self._bit_phase:
                # NRZI: no transition -> 1, transition -> 0
                nrzi_bit = 1 if sign == self._prev_nrzi else 0
                self._prev_nrzi = sign
                pkt = self._push_hdlc_bit(nrzi_bit)
                if pkt:
                    emitted.append(pkt)

            if self._bit_phase >= spb:
                self._bit_phase -= spb

        if emitted and cb is not None:
            for line in emitted:
                cb(line)
        return emitted

    def _push_hdlc_bit(self, bit: int) -> Optional[str]:
        # Track raw 8-bit shift register for 0x7E HDLC flag (01111110)
        self._shift_reg = ((self._shift_reg >> 1) | ((bit & 1) << 7)) & 0xFF

        if self._shift_reg == 0x7E:
            result: Optional[str] = None
            if self._in_frame and len(self._frame_buf) >= 18:
                result = parse_ax25_frame(bytes(self._frame_buf))
                if result:
                    self._packets_ok += 1
            self._in_frame = True
            self._ones_run = 0
            self._cur_byte = 0
            self._bit_idx = 0
            self._frame_buf.clear()
            return result

        if not self._in_frame:
            return None

        if bit == 1:
            self._ones_run += 1
            if self._ones_run >= 7:
                # HDLC abort sequence
                self._in_frame = False
                self._frame_buf.clear()
                return None
        else:
            if self._ones_run == 5:
                # Bit-unstuffing: discard stuffed '0' after five consecutive '1's
                self._ones_run = 0
                return None
            self._ones_run = 0

        # Accumulate LSB-first into bytes
        self._cur_byte |= (bit << self._bit_idx)
        self._bit_idx += 1
        if self._bit_idx == 8:
            self._frame_buf.append(self._cur_byte)
            self._cur_byte = 0
            self._bit_idx = 0
            if len(self._frame_buf) > 512:
                self._in_frame = False
                self._frame_buf.clear()
        return None
