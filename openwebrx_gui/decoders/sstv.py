"""Local PC SSTV Decoder (Martin M1/M2, Scottie S1/S2, Robot 36, PD120).

Detects standard SSTV VIS headers automatically (1900 Hz leader -> 1200 Hz break
-> 8-bit VIS), aligns precisely on the VIS edge and horizontal 1200 Hz sync pulses
using a QRM-resilient per-line H-sync flywheel with exact fractional sample timing,
plus supports manual mode start and live RGB scanlines.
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
    """Real-time audio SSTV decoder with VIS auto-detect, fractional timing & H-sync flywheel."""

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

        # State machine: 'IDLE' | 'VIS_BITS' | 'DECODE'
        self._state = "IDLE"
        self._freq_buf = np.empty(0, dtype=np.float32)
        self._vis_samples_needed = 0

        # Active image decoding state (exact float64 cursor + H-sync flywheel)
        self._mode: Optional[SstvModeSpec] = None
        self._row_idx = 0
        self._cursor_frac = 0.0  # fractional sample position inside _freq_buf
        self._need_initial_sync = False
        self._manual_sync_acquire = False
        self._slant_per_line = 0.0  # learned clock-drift samples/line (flywheel integrator)
        self._status = "Waiting for VIS header..."

    def _init_filters(self) -> None:
        nyq = self._sr * 0.5
        # Center at 1750 Hz, ±900 Hz covers 850..2650 Hz (sync 1200 Hz .. white 2300 Hz)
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
        """Manually start decoding a specific SSTV mode immediately (locks onto next H-sync)."""
        spec = SSTV_MODES_BY_NAME.get(mode_name)
        if spec is None:
            return
        with self._lock:
            self._mode = spec
            self._state = "DECODE"
            self._row_idx = 0
            self._cursor_frac = 0.0
            self._need_initial_sync = True
            self._manual_sync_acquire = True
            self._slant_per_line = 0.0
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
        self._cursor_frac = 0.0
        self._need_initial_sync = False
        self._manual_sync_acquire = False
        self._slant_per_line = 0.0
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

    @staticmethod
    def _mode_line_timing(spec: SstvModeSpec) -> tuple[float, float, int]:
        """Return (frame_ms, sync_start_ms_in_frame, rows_per_frame)."""
        if spec.kind == "martin":
            # Sync(4.862) + porch(0.572) + G + sep + B + sep + R + sep
            frame_ms = spec.sync_ms + spec.porch_ms + 3.0 * spec.scan_ms + 3.0 * spec.sep_ms
            return frame_ms, 0.0, 1
        if spec.kind == "scottie":
            # sep(1.5) + G(138.24) + sep(1.5) + B(138.24) + SYNC(9.0) + porch(1.5) + R(138.24)
            frame_ms = spec.sync_ms + spec.porch_ms + 3.0 * spec.scan_ms + 2.0 * spec.sep_ms
            sync_start_ms = spec.sep_ms + spec.scan_ms + spec.sep_ms + spec.scan_ms
            return frame_ms, sync_start_ms, 1
        if spec.kind == "robot36":
            # 2-line YCrCb pair (150 ms per line; each line starts with 9 ms sync)
            line_ms = 9.0 + 3.0 + 88.0 + 4.5 + 1.5 + 44.0
            return 2.0 * line_ms, 0.0, 2
        # pd120: sync(20) + porch(2.08) + 4 * 121.6
        frame_ms = 20.0 + 2.08 + 4.0 * 121.6
        return frame_ms, 0.0, 2

    def _find_sync_pulse_start(
        self,
        buf: np.ndarray,
        expected_start: float,
        sync_ms: float,
        search_ms: float,
    ) -> Optional[tuple[float, float]]:
        """Matched-filter search for a 1200 Hz horizontal sync pulse around `expected_start`.

        Returns (detected_sync_start_sample, confidence_0_to_1) or None if no clean sync found.
        """
        sr = self._sr
        ms = sr / 1000.0
        w_sync = max(8, int(round(sync_ms * ms)))
        rad = max(4, int(round(search_ms * ms)))

        lo = max(0, int(math.floor(expected_start)) - rad)
        hi = min(buf.size - w_sync - 2, int(math.ceil(expected_start)) + rad)
        if hi <= lo:
            return None

        seg = buf[lo : hi + w_sync]
        # Soft sync-likelihood score in [0, 1]: peaks sharply at 1200 Hz (1080..1330 Hz),
        # stays 0 on picture video (>= 1450 Hz) and ignores out-of-band QRM spikes.
        is_sync = np.clip(1.0 - np.abs(seg - 1200.0) / 170.0, 0.0, 1.0).astype(np.float32)

        # Fast O(N) sliding window average over w_sync samples via cumulative sum
        csum = np.empty(is_sync.size + 1, dtype=np.float32)
        csum[0] = 0.0
        np.cumsum(is_sync, out=csum[1:])
        scores = (csum[w_sync:] - csum[:-w_sync]) / float(w_sync)
        if scores.size == 0:
            return None

        # Slight edge-contrast bonus when signal rises out of 1200 Hz right after sync end
        post_w = max(4, int(round(1.5 * ms)))
        if hi + w_sync + post_w <= buf.size:
            post_seg = buf[lo + w_sync : hi + w_sync + post_w]
            is_non_sync = np.clip((post_seg - 1340.0) / 180.0, 0.0, 1.0).astype(np.float32)
            pcsum = np.empty(is_non_sync.size + 1, dtype=np.float32)
            pcsum[0] = 0.0
            np.cumsum(is_non_sync, out=pcsum[1:])
            post_sc = (pcsum[post_w:] - pcsum[:-post_w]) / float(post_w)
            n_min = min(scores.size, post_sc.size)
            combined = scores[:n_min] * (0.75 + 0.25 * post_sc[:n_min])
        else:
            combined = scores

        best_i = int(np.argmax(combined))
        best_conf = float(scores[best_i])
        if best_conf < 0.52:
            return None

        # Sub-sample refinement: locate the exact 1200 -> 1500 Hz trailing edge
        # (1350 Hz midpoint crossing) of the sync pulse for zero-bias alignment
        # (works identically on Line 0 right after the 30 ms VIS stop bit and on Lines 1..N).
        approx_end = lo + best_i + w_sync
        e_rad = max(4, int(round(1.8 * ms)))
        e0 = max(0, approx_end - e_rad)
        e1 = min(buf.size, approx_end + e_rad + 1)
        edge_seg = buf[e0:e1]
        if edge_seg.size >= 3:
            # Find upward crossing of 1350 Hz closest to approx_end
            cross = np.flatnonzero((edge_seg[:-1] <= 1350.0) & (edge_seg[1:] > 1350.0))
            if cross.size > 0:
                target_rel = approx_end - e0
                c_idx = int(cross[np.argmin(np.abs(cross - target_rel))])
                y0 = float(edge_seg[c_idx])
                y1 = float(edge_seg[c_idx + 1])
                frac = (1350.0 - y0) / max(1e-6, (y1 - y0))
                exact_end = float(e0 + c_idx) + frac
                return exact_end - (sync_ms * ms), best_conf

        # Fallback if QRM obscures the trailing edge: plateau center
        top_mask = combined >= (combined[best_i] - 0.04)
        p0 = best_i
        while p0 > 0 and top_mask[p0 - 1]:
            p0 -= 1
        p1 = best_i
        while p1 + 1 < combined.size and top_mask[p1 + 1]:
            p1 += 1
        sub_idx = 0.5 * (p0 + p1)
        return float(lo) + sub_idx, best_conf

    def _step_state_machine(self) -> None:
        sr = self._sr
        while True:
            with self._lock:
                state = self._state
                buf = self._freq_buf

            if state == "IDLE":
                # Scan in 10 ms windows for 1900 Hz leader (>150 ms) followed by 1200 Hz VIS start bit (30 ms)
                step = max(1, int(0.010 * sr))
                if buf.size < int(0.65 * sr):
                    return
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
                        after = meds[idx + 1 : idx + 31]
                        if np.count_nonzero((after >= 1820.0) & (after <= 1980.0)) >= 20:
                            # 10 ms break between leader halves; continue!
                            leader_run = 20
                            continue
                        if idx + 2 < n_win and all(1110.0 <= float(meds[idx + k]) <= 1290.0 for k in range(3)):
                            found_idx = idx * step
                            break
                        leader_run = 0
                    else:
                        leader_run = 0

                if found_idx < 0:
                    keep = int(0.60 * sr)
                    with self._lock:
                        self._freq_buf = self._freq_buf[-keep:]
                    return

                # Refine exact 1900 Hz -> 1200 Hz falling edge of VIS start bit to sub-millisecond accuracy!
                edge_lo = max(0, found_idx - int(0.015 * sr))
                edge_hi = min(buf.size, found_idx + int(0.012 * sr))
                edge_seg = buf[edge_lo:edge_hi]
                below = np.flatnonzero(edge_seg < 1550.0)
                if below.size > 0:
                    found_idx = edge_lo + int(below[0])

                with self._lock:
                    self._freq_buf = self._freq_buf[found_idx:]
                    self._state = "VIS_BITS"
                    self._vis_samples_needed = int(0.35 * sr)  # 10 * 30 ms + margin
                continue

            if state == "VIS_BITS":
                if buf.size < self._vis_samples_needed:
                    return
                bit_len = 0.030 * sr
                bits = []
                for b in range(8):
                    c = int((1.5 + b) * bit_len)
                    w = int(0.008 * sr)
                    f_bit = float(np.median(buf[max(0, c - w) : min(buf.size, c + w)]))
                    bits.append(1 if f_bit < 1200.0 else 0)
                vis_code = 0
                for b in range(7):
                    vis_code |= (bits[b] << b)
                parity = sum(bits[:7]) % 2
                parity_ok = (parity == bits[7])

                spec = SSTV_MODES.get(vis_code)
                # Standard VIS is 300 ms (start 30ms + 8*30ms + stop 30ms).
                # Scottie S1/S2 additionally transmit a 9.0 ms "Starting Sync" pulse before line 0!
                skip_ms = 300.0 + (spec.sync_ms if (spec is not None and spec.kind == "scottie") else 0.0)
                skip_f = skip_ms * (sr / 1000.0)
                skip_i = int(math.floor(skip_f))
                with self._lock:
                    self._freq_buf = self._freq_buf[skip_i:]
                    self._cursor_frac = skip_f - skip_i
                    if spec is not None and parity_ok:
                        self._mode = spec
                        self._state = "DECODE"
                        self._row_idx = 0
                        self._need_initial_sync = True
                        self._manual_sync_acquire = False
                        self._slant_per_line = 0.0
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
        xp = np.arange(arr.size, dtype=np.float32)
        xq = np.linspace(0.0, float(arr.size - 1), width, dtype=np.float32)
        vals = np.interp(xq, xp, arr)
        return np.clip((vals - 1500.0) * (255.0 / 800.0), 0.0, 255.0).astype(np.uint8)

    def _slice_sub(self, buf: np.ndarray, start_f: float, length_f: float, width: int) -> np.ndarray:
        """Sample `width` pixels cleanly from fractional [start_f, start_f + length_f] in buf."""
        i0 = max(0, int(math.floor(start_f)))
        i1 = min(buf.size, int(math.ceil(start_f + length_f)) + 1)
        if i1 - i0 < 2:
            return np.zeros(width, dtype=np.uint8)
        seg = buf[i0:i1]
        xp = np.arange(i0, i1, dtype=np.float64)
        xq = start_f + (np.arange(width, dtype=np.float64) + 0.5) * (length_f / float(width))
        vals = np.interp(xq, xp, seg)
        return np.clip((vals - 1500.0) * (255.0 / 800.0), 0.0, 255.0).astype(np.uint8)

    def _decode_next_row(self, spec: SstvModeSpec) -> bool:
        sr = self._sr
        ms = sr / 1000.0
        frame_ms, sync_off_ms, rows_per_frame = self._mode_line_timing(spec)
        frame_samps = frame_ms * ms
        sync_off_samps = sync_off_ms * ms

        # Initial line-0 lock searches wider (±50 ms for VIS, full frame for manual mode);
        # subsequent lines track smoothly within ±4.0 ms (QRM-resilient flywheel).
        with self._lock:
            buf = self._freq_buf
            cursor = self._cursor_frac
            need_init = self._need_initial_sync
            manual_acq = self._manual_sync_acquire
            slant = self._slant_per_line
            row_idx = self._row_idx

        if manual_acq:
            # Wait for at least 1.5 full frames so we can find a clean H-sync at any phase
            # and still have a complete frame starting at (det_sync - sync_off_samps >= 0).
            search_center = sync_off_samps + 0.5 * frame_samps
            search_rad_ms = 0.52 * frame_ms
            min_needed = int(math.ceil(sync_off_samps + frame_samps + frame_samps + 12.0 * ms))
            if buf.size < min_needed:
                return False
            found = self._find_sync_pulse_start(buf, search_center, spec.sync_ms, search_rad_ms)
            if found is not None:
                det_sync, _conf = found
                new_cursor = det_sync - sync_off_samps
                if 0.0 <= new_cursor and (new_cursor + frame_samps) <= buf.size:
                    cursor = new_cursor
            manual_acq = False
            need_init = False
        else:
            init_search_ms = min(frame_ms * 0.45, 50.0) if need_init else 4.0
            extra_margin = int(math.ceil((init_search_ms + 8.0) * ms))
            min_needed = int(math.ceil(cursor + frame_samps)) + extra_margin
            if buf.size < min_needed:
                return False

            # 1. H-Sync phase lock & flywheel slant tracking
            if need_init:
                # Find the first clean horizontal sync pulse near expected position
                found = self._find_sync_pulse_start(buf, cursor + sync_off_samps, spec.sync_ms, init_search_ms)
                if found is not None:
                    det_sync, conf = found
                    new_cursor = det_sync - sync_off_samps
                    # Only shift forward or slightly back within available buffer
                    if 0.0 <= new_cursor and (new_cursor + frame_samps) <= buf.size:
                        cursor = new_cursor
                need_init = False
            else:
                # Per-line damped flywheel: tracks small clock drift smoothly while ignoring QRM bursts
                expected_sync = cursor + sync_off_samps
                found = self._find_sync_pulse_start(buf, expected_sync, spec.sync_ms, 4.0)
                if found is not None:
                    det_sync, conf = found
                    err = det_sync - expected_sync
                    max_err = 3.5 * ms
                    if abs(err) <= max_err:
                        # Proportional phase correction + slow integral slant tracker
                        kp = 0.35 if conf >= 0.72 else 0.18
                        ki = 0.025 if conf >= 0.72 else 0.008
                        cursor = max(0.0, cursor + kp * err)
                        slant = max(-1.5 * ms, min(1.5 * ms, slant + ki * err))

        # Verify we still have enough samples after phase nudge
        if (cursor + frame_samps) > buf.size:
            return False

        # 2. Extract RGB row(s) with exact sub-sample fractional positions
        rows_out: list[tuple[int, np.ndarray]] = []
        if spec.kind == "martin":
            t0 = cursor + (spec.sync_ms + spec.porch_ms) * ms
            sc = spec.scan_ms * ms
            sp = spec.sep_ms * ms
            g = self._slice_sub(buf, t0, sc, spec.width)
            b = self._slice_sub(buf, t0 + sc + sp, sc, spec.width)
            r = self._slice_sub(buf, t0 + 2.0 * (sc + sp), sc, spec.width)
            rows_out.append((row_idx, np.stack((r, g, b), axis=-1)))

        elif spec.kind == "scottie":
            sc = spec.scan_ms * ms
            sp = spec.sep_ms * ms
            t0 = cursor + sp
            g = self._slice_sub(buf, t0, sc, spec.width)
            b = self._slice_sub(buf, t0 + sc + sp, sc, spec.width)
            t2 = t0 + 2.0 * sc + sp + (spec.sync_ms + spec.porch_ms) * ms
            r = self._slice_sub(buf, t2, sc, spec.width)
            rows_out.append((row_idx, np.stack((r, g, b), axis=-1)))

        elif spec.kind == "robot36":
            line_s = 150.0 * ms
            y0 = self._slice_sub(buf, cursor + 12.0 * ms, 88.0 * ms, spec.width).astype(np.float32)
            cr = self._slice_sub(buf, cursor + 106.0 * ms, 44.0 * ms, spec.width).astype(np.float32) - 128.0
            y1 = self._slice_sub(buf, cursor + line_s + 12.0 * ms, 88.0 * ms, spec.width).astype(np.float32)
            cb = self._slice_sub(buf, cursor + line_s + 106.0 * ms, 44.0 * ms, spec.width).astype(np.float32) - 128.0
            for k, yv in enumerate((y0, y1)):
                if row_idx + k < spec.height:
                    r = np.clip(yv + 1.402 * cr, 0, 255).astype(np.uint8)
                    g = np.clip(yv - 0.34414 * cb - 0.71414 * cr, 0, 255).astype(np.uint8)
                    b = np.clip(yv + 1.772 * cb, 0, 255).astype(np.uint8)
                    rows_out.append((row_idx + k, np.stack((r, g, b), axis=-1)))

        elif spec.kind == "pd120":
            t0 = cursor + 22.08 * ms
            sc = 121.6 * ms
            y0 = self._slice_sub(buf, t0, sc, spec.width).astype(np.float32)
            cr = self._slice_sub(buf, t0 + sc, sc, spec.width).astype(np.float32) - 128.0
            cb = self._slice_sub(buf, t0 + 2.0 * sc, sc, spec.width).astype(np.float32) - 128.0
            y1 = self._slice_sub(buf, t0 + 3.0 * sc, sc, spec.width).astype(np.float32)
            for k, yv in enumerate((y0, y1)):
                if row_idx + k < spec.height:
                    r = np.clip(yv + 1.402 * cr, 0, 255).astype(np.uint8)
                    g = np.clip(yv - 0.34414 * cb - 0.71414 * cr, 0, 255).astype(np.uint8)
                    b = np.clip(yv + 1.772 * cb, 0, 255).astype(np.uint8)
                    rows_out.append((row_idx + k, np.stack((r, g, b), axis=-1)))

        # 3. Advance fractional cursor cleanly (zero rounding drift!) & trim consumed buffer
        next_cursor = cursor + frame_samps + slant
        # Keep a small look-back buffer (8 ms) so negative phase nudges on the next line always succeed
        keep_back = int(round(8.0 * ms))
        consume = max(0, int(math.floor(next_cursor)) - keep_back)
        rem_cursor = next_cursor - consume

        with self._lock:
            if consume > 0:
                self._freq_buf = self._freq_buf[consume:]
            self._cursor_frac = rem_cursor
            self._need_initial_sync = need_init
            self._manual_sync_acquire = manual_acq
            self._slant_per_line = slant
            self._row_idx += rows_per_frame
            done = self._row_idx >= spec.height
            if done:
                self._state = "IDLE"
                self._status = f"Finished {spec.name}! Waiting for next VIS..."
            cb_row = self._on_row
            cb_st = self._on_status

        if cb_row:
            for r_i, rgb in rows_out:
                cb_row(r_i, rgb)
        if done and cb_st:
            cb_st(self._status)
        return not done
