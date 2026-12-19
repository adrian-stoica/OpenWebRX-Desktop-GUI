"""Local PC SSTV Decoder (Martin M1/M2, Scottie S1/S2, Robot 36, PD120).

Detects standard SSTV VIS headers automatically (1900 Hz leader -> 1200 Hz break
-> 8-bit VIS), plus supports manual mode start, and emits live RGB scanlines.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..filters import butter_sos, sos_filter_stateful


@dataclass(frozen=True)
class SstvModeSpec:
    name: str
    vis: int
    width: int
    height: int
    kind: str  # 'martin' | 'scottie' | 'robot36' | 'pd120'
    sync_ms: float
    porch_ms: float
    scan_ms: float
    sep_ms: float


SSTV_MODES: dict[int, SstvModeSpec] = {
    44: SstvModeSpec("Martin M1", 44, 320, 256, "martin", 4.862, 0.572, 146.432, 0.572),
    40: SstvModeSpec("Martin M2", 40, 320, 256, "martin", 4.862, 0.572, 73.216, 0.572),
    60: SstvModeSpec("Scottie S1", 60, 320, 256, "scottie", 9.000, 1.500, 138.240, 1.500),
    56: SstvModeSpec("Scottie S2", 56, 320, 256, "scottie", 9.000, 1.500, 88.064, 1.500),
    8: SstvModeSpec("Robot 36", 8, 320, 240, "robot36", 9.000, 3.000, 88.000, 4.500),
    95: SstvModeSpec("PD120", 95, 640, 496, "pd120", 20.000, 2.080, 121.600, 0.0),
}

SSTV_MODES_BY_NAME: dict[str, SstvModeSpec] = {m.name: m for m in SSTV_MODES.values()}


class SstvDecoder:
    """Real-time audio SSTV decoder with VIS auto-detect and live RGB rows."""

    def __init__(
        self,
        sample_rate: int = 12000,
        on_start: Optional[Callable[[str, int, int], None]] = None,
        on_row: Optional[Callable[[int, np.ndarray], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._on_start = on_start
        self._on_row = on_row
        self._on_status = on_status

        self._enabled = False
        self._sr = int(sample_rate)
        self._lo_phase = 0.0
        self._prev_iq = complex(1.0, 0.0)
        self._init_filters()

        # State machine: 'IDLE' | 'LEADER' | 'VIS_BITS' | 'DECODE'
        self._state = "IDLE"
        self._freq_buf = np.empty(0, dtype=np.float32)
        self._leader_ms = 0.0
        self._vis_samples_needed = 0

        # Active image decoding state
        self._mode: Optional[SstvModeSpec] = None
        self._row_idx = 0
        self._line_cursor = 0.0
        self._status = "Waiting for VIS header..."

    def _init_filters(self) -> None:
        nyq = self._sr * 0.5
        # Center at 1750 Hz, ±850 Hz covers 900..2600 Hz (sync 1200 Hz .. white 2300 Hz)
        self._sos_iq = butter_sos(4, min(900.0, nyq * 0.45) / nyq, "lowpass")
        self._zi_i = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)
        self._zi_q = np.zeros((self._sos_iq.shape[0], 2), dtype=np.float64)

        self._sos_vid = butter_sos(2, min(1400.0, nyq * 0.45) / nyq, "lowpass")
        self._zi_vid = np.zeros((self._sos_vid.shape[0], 2), dtype=np.float64)

    def set_callbacks(
        self,
        on_start: Optional[Callable[[str, int, int], None]],
        on_row: Optional[Callable[[int, np.ndarray], None]],
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        with self._lock:
            self._on_start = on_start
            self._on_row = on_row
            self._on_status = on_status

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if enabled and not self._enabled:
                self._reset_locked()
            self._enabled = bool(enabled)

    def force_mode(self, mode_name: str) -> None:
        """Manually start decoding a specific SSTV mode immediately (no VIS needed)."""
        spec = SSTV_MODES_BY_NAME.get(mode_name)
        if spec is None:
            return
        with self._lock:
            self._mode = spec
            self._state = "DECODE"
            self._row_idx = 0
            self._freq_buf = np.empty(0, dtype=np.float32)
            self._status = f"Decoding {spec.name} (manual)..."
            cb_start = self._on_start
            cb_st = self._on_status
        if cb_start:
            cb_start(spec.name, spec.width, spec.height)
        if cb_st:
            cb_st(self._status)

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._lo_phase = 0.0
        self._prev_iq = complex(1.0, 0.0)
        self._zi_i.fill(0.0)
        self._zi_q.fill(0.0)
        self._zi_vid.fill(0.0)
        self._state = "IDLE"
        self._mode = None
        self._row_idx = 0
        self._leader_ms = 0.0
        self._freq_buf = np.empty(0, dtype=np.float32)
        self._status = "Waiting for VIS header..."

    def process(self, samples: np.ndarray, sample_rate: int = 12000) -> None:
        with self._lock:
            if not self._enabled or samples.size == 0:
                return
            if sample_rate != self._sr:
                self._sr = int(sample_rate)
                self._init_filters()
                self._reset_locked()

        # 1. FM discriminate centered at 1750 Hz
        n = samples.size
        omega = 2.0 * math.pi * 1750.0 / float(self._sr)
        phases = self._lo_phase + omega * np.arange(n, dtype=np.float64)
        self._lo_phase = float((self._lo_phase + omega * n) % (2.0 * math.pi))

        mix_i = samples * np.cos(phases)
        mix_q = -samples * np.sin(phases)
        fi, self._zi_i = sos_filter_stateful(self._sos_iq, mix_i, self._zi_i)
        fq, self._zi_q = sos_filter_stateful(self._sos_iq, mix_q, self._zi_q)

        iq = fi + 1j * fq
        iq_prev = np.empty_like(iq)
        iq_prev[0] = self._prev_iq
        iq_prev[1:] = iq[:-1]
        self._prev_iq = complex(iq[-1])

        dphi = np.angle(iq * np.conj(iq_prev))
        inst_freq = 1750.0 + dphi * (self._sr / (2.0 * math.pi))
        vid_hz, self._zi_vid = sos_filter_stateful(self._sos_vid, inst_freq, self._zi_vid)
        vid = vid_hz.astype(np.float32)

        with self._lock:
            self._freq_buf = np.concatenate((self._freq_buf, vid))
            # Prevent unbounded growth when idle
            max_keep = int(self._sr * 3.0)
            if self._state == "IDLE" and self._freq_buf.size > max_keep:
                self._freq_buf = self._freq_buf[-max_keep:]

        self._step_state_machine()

    def _step_state_machine(self) -> None:
        sr = self._sr
        while True:
            with self._lock:
                state = self._state
                buf = self._freq_buf

            if state == "IDLE":
                # Scan in 10 ms windows for 1900 Hz leader (>180 ms) followed by 1200 Hz VIS start bit (30 ms)
                step = max(1, int(0.010 * sr))
                if buf.size < int(0.65 * sr):
                    return
                # Compute 10 ms median frequencies across available buffer
                n_win = buf.size // step
                reshaped = buf[: n_win * step].reshape(n_win, step)
                meds = np.median(reshaped, axis=1)

                found_idx = -1
                leader_run = 0
                for idx in range(n_win - 35):
                    f = float(meds[idx])
                    if 1820.0 <= f <= 1980.0:
                        leader_run += 1
                    elif leader_run >= 15 and 1120.0 <= f <= 1280.0:
                        # Check for VIS break (10 ms) + second leader (300 ms) + start bit (30 ms)
                        # Or direct VIS start bit after second leader
                        # Look ahead ~31..35 windows for 1200 Hz start bit, or check if this IS the start bit
                        after = meds[idx + 1 : idx + 31]
                        if np.count_nonzero((after >= 1820.0) & (after <= 1980.0)) >= 20:
                            # This was the 10 ms break between leader halves; continue!
                            leader_run = 20
                            continue
                        # Check 3 consecutive windows (30 ms) near 1200 Hz => VIS start bit!
                        if idx + 2 < n_win and all(1110.0 <= float(meds[idx + k]) <= 1290.0 for k in range(3)):
                            found_idx = idx * step
                            break
                        leader_run = 0
                    else:
                        leader_run = 0

                if found_idx < 0:
                    # Keep last 0.6s for overlap
                    keep = int(0.60 * sr)
                    with self._lock:
                        self._freq_buf = self._freq_buf[-keep:]
                    return

                # Transition to VIS_BITS right at start bit
                with self._lock:
                    self._freq_buf = self._freq_buf[found_idx:]
                    self._state = "VIS_BITS"
                    self._vis_samples_needed = int(0.32 * sr)  # 10 * 30 ms + margin
                continue

            if state == "VIS_BITS":
                if buf.size < self._vis_samples_needed:
                    return
                # Sample centers of the 8 VIS bits (30 ms each, LSB first, after 30 ms start bit)
                # 1100 Hz = bit 1, 1300 Hz = bit 0
                bit_len = 0.030 * sr
                bits = []
                for b in range(8):
                    c = int((1.5 + b) * bit_len)
                    w = int(0.008 * sr)
                    f_bit = float(np.median(buf[max(0, c - w) : min(buf.size, c + w)]))
                    bits.append(1 if f_bit < 1200.0 else 0)
                vis_code = 0
                for b in range(7):  # 7 data bits + 1 even parity bit
                    vis_code |= (bits[b] << b)
                parity = sum(bits[:7]) % 2
                parity_ok = (parity == bits[7])

                spec = SSTV_MODES.get(vis_code)
                skip = int(10.0 * bit_len)  # start + 8 bits + stop = 300 ms
                with self._lock:
                    self._freq_buf = self._freq_buf[skip:]
                    if spec is not None and parity_ok:
                        self._mode = spec
                        self._state = "DECODE"
                        self._row_idx = 0
                        self._status = f"VIS {vis_code}: Decoding {spec.name} ({spec.width}x{spec.height})"
                        cb_start = self._on_start
                        cb_st = self._on_status
                    else:
                        self._state = "IDLE"
                        self._status = f"Ignored VIS {vis_code} (parity={'ok' if parity_ok else 'err'})"
                        cb_start = None
                        cb_st = self._on_status
                if cb_start and spec is not None:
                    cb_start(spec.name, spec.width, spec.height)
                if cb_st:
                    cb_st(self._status)
                continue

            if state == "DECODE":
                with self._lock:
                    spec = self._mode
                if spec is None:
                    with self._lock:
                        self._state = "IDLE"
                    return
                if not self._decode_next_row(spec):
                    return

    def _freq_to_u8(self, arr: np.ndarray, width: int) -> np.ndarray:
        if arr.size < 2:
            return np.zeros(width, dtype=np.uint8)
        xp = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
        xq = np.linspace(0.0, 1.0, width, dtype=np.float32)
        vals = np.interp(xq, xp, arr)
        return np.clip((vals - 1500.0) * (255.0 / 800.0), 0.0, 255.0).astype(np.uint8)

    def _decode_next_row(self, spec: SstvModeSpec) -> bool:
        sr = self._sr
        ms = sr / 1000.0

        if spec.kind == "martin":
            # Sync + porch + G + sep + B + sep + R + sep
            total_ms = spec.sync_ms + spec.porch_ms + 3 * spec.scan_ms + 3 * spec.sep_ms
            need = int(round(total_ms * ms))
            with self._lock:
                if self._freq_buf.size < need:
                    return False
                line = self._freq_buf[:need]
                self._freq_buf = self._freq_buf[need:]
                row_idx = self._row_idx
                self._row_idx += 1
                cb_row = self._on_row
                cb_st = self._on_status

            t0 = (spec.sync_ms + spec.porch_ms) * ms
            sc = spec.scan_ms * ms
            sp = spec.sep_ms * ms
            g = self._freq_to_u8(line[int(t0) : int(t0 + sc)], spec.width)
            t1 = t0 + sc + sp
            b = self._freq_to_u8(line[int(t1) : int(t1 + sc)], spec.width)
            t2 = t1 + sc + sp
            r = self._freq_to_u8(line[int(t2) : int(t2 + sc)], spec.width)
            rgb = np.stack((r, g, b), axis=-1)
            if cb_row:
                cb_row(row_idx, rgb)

        elif spec.kind == "scottie":
            # sep + G + sep + B + sync + porch + R
            total_ms = spec.sync_ms + spec.porch_ms + 3 * spec.scan_ms + 2 * spec.sep_ms
            need = int(round(total_ms * ms))
            with self._lock:
                if self._freq_buf.size < need:
                    return False
                line = self._freq_buf[:need]
                self._freq_buf = self._freq_buf[need:]
                row_idx = self._row_idx
                self._row_idx += 1
                cb_row = self._on_row
                cb_st = self._on_status

            sc = spec.scan_ms * ms
            sp = spec.sep_ms * ms
            t0 = sp
            g = self._freq_to_u8(line[int(t0) : int(t0 + sc)], spec.width)
            t1 = t0 + sc + sp
            b = self._freq_to_u8(line[int(t1) : int(t1 + sc)], spec.width)
            t2 = t1 + sc + (spec.sync_ms + spec.porch_ms) * ms
            r = self._freq_to_u8(line[int(t2) : int(t2 + sc)], spec.width)
            rgb = np.stack((r, g, b), axis=-1)
            if cb_row:
                cb_row(row_idx, rgb)

        elif spec.kind == "robot36":
            # 2-line YCrCb pair (even line: Y + Cr, odd line: Y + Cb)
            line_ms = 9.0 + 3.0 + 88.0 + 4.5 + 1.5 + 44.0  # 150 ms per line
            need = int(round(2.0 * line_ms * ms))
            with self._lock:
                if self._freq_buf.size < need:
                    return False
                pair = self._freq_buf[:need]
                self._freq_buf = self._freq_buf[need:]
                row_idx = self._row_idx
                self._row_idx += 2
                cb_row = self._on_row
                cb_st = self._on_status

            half = int(round(line_ms * ms))
            l0, l1 = pair[:half], pair[half:]
            y0 = self._freq_to_u8(l0[int(12.0 * ms) : int(100.0 * ms)], spec.width).astype(np.float32)
            cr = self._freq_to_u8(l0[int(106.0 * ms) : int(150.0 * ms)], spec.width).astype(np.float32) - 128.0
            y1 = self._freq_to_u8(l1[int(12.0 * ms) : int(100.0 * ms)], spec.width).astype(np.float32)
            cb = self._freq_to_u8(l1[int(106.0 * ms) : int(150.0 * ms)], spec.width).astype(np.float32) - 128.0

            for k, yv in enumerate((y0, y1)):
                r = np.clip(yv + 1.402 * cr, 0, 255).astype(np.uint8)
                g = np.clip(yv - 0.34414 * cb - 0.71414 * cr, 0, 255).astype(np.uint8)
                b = np.clip(yv + 1.772 * cb, 0, 255).astype(np.uint8)
                if cb_row and row_idx + k < spec.height:
                    cb_row(row_idx + k, np.stack((r, g, b), axis=-1))

        elif spec.kind == "pd120":
            # 2 lines per frame: sync(20) + porch(2.08) + Y0(121.6) + Cr(121.6) + Cb(121.6) + Y1(121.6)
            total_ms = 20.0 + 2.08 + 4 * 121.6
            need = int(round(total_ms * ms))
            with self._lock:
                if self._freq_buf.size < need:
                    return False
                frm = self._freq_buf[:need]
                self._freq_buf = self._freq_buf[need:]
                row_idx = self._row_idx
                self._row_idx += 2
                cb_row = self._on_row
                cb_st = self._on_status

            t0 = 22.08 * ms
            sc = 121.6 * ms
            y0 = self._freq_to_u8(frm[int(t0) : int(t0 + sc)], spec.width).astype(np.float32)
            cr = self._freq_to_u8(frm[int(t0 + sc) : int(t0 + 2 * sc)], spec.width).astype(np.float32) - 128.0
            cb = self._freq_to_u8(frm[int(t0 + 2 * sc) : int(t0 + 3 * sc)], spec.width).astype(np.float32) - 128.0
            y1 = self._freq_to_u8(frm[int(t0 + 3 * sc) : int(t0 + 4 * sc)], spec.width).astype(np.float32)

            for k, yv in enumerate((y0, y1)):
                r = np.clip(yv + 1.402 * cr, 0, 255).astype(np.uint8)
                g = np.clip(yv - 0.34414 * cb - 0.71414 * cr, 0, 255).astype(np.uint8)
                b = np.clip(yv + 1.772 * cb, 0, 255).astype(np.uint8)
                if cb_row and row_idx + k < spec.height:
                    cb_row(row_idx + k, np.stack((r, g, b), axis=-1))

        # Check completion
        done = False
        with self._lock:
            if self._row_idx >= spec.height:
                self._state = "IDLE"
                self._status = f"Finished {spec.name}! Waiting for next VIS..."
                done = True
        if done and cb_st:
            cb_st(self._status)
        return not done
