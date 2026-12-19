"""Bit-exact OpenWebRX+ IMA-ADPCM decoder for FFT and Audio streams.

Matches OpenWebRX+ `htdocs/lib/AudioEngine.js` (`ImaAdpcmCodec`) exactly,
including step update ordering, SYNC framing (1001 bytes/block), stereo
interleaving, and FFT padding (`COMPRESS_FFT_PAD_N = 10`).
"""

from __future__ import annotations

import struct
from array import array
import numpy as np

COMPRESS_FFT_PAD_N = 10

_IMA_INDEX_TABLE = (
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
)

_IMA_STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
)

_SYNC_BYTES = (83, 89, 78, 67)  # b"SYNC"


class ImaAdpcmCodec:
    """Stateful IMA-ADPCM decoder compatible with OpenWebRX+."""

    __slots__ = (
        "step_index",
        "predictor",
        "step",
        "ch2_step_index",
        "ch2_predictor",
        "ch2_step",
        "synchronized",
        "sync_counter",
        "phase",
        "sync_buffer",
        "sync_buffer_index",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.step_index: int = 0
        self.predictor: int = 0
        self.step: int = 0
        self.ch2_step_index: int = 0
        self.ch2_predictor: int = 0
        self.ch2_step: int = 0
        self.synchronized: int = 0
        self.sync_counter: int = 0
        self.phase: int = 0
        self.sync_buffer = bytearray(8)
        self.sync_buffer_index: int = 0

    def decode_fft(self, data: bytes) -> np.ndarray:
        """Reset codec, decode raw ADPCM FFT payload, strip pad, scale /100 dB."""
        index_table = _IMA_INDEX_TABLE
        step_table = _IMA_STEP_TABLE

        step_index = 0
        predictor = 0
        step = 0

        out = array("h")
        append = out.append

        for byte in data:
            # Low nibble
            nibble = byte & 0x0F
            step_index += index_table[nibble]
            if step_index < 0:
                step_index = 0
            elif step_index > 88:
                step_index = 88
            diff = step >> 3
            if nibble & 1:
                diff += step >> 2
            if nibble & 2:
                diff += step >> 1
            if nibble & 4:
                diff += step
            if nibble & 8:
                diff = -diff
            predictor += diff
            if predictor < -32768:
                predictor = -32768
            elif predictor > 32767:
                predictor = 32767
            step = step_table[step_index]
            append(predictor)

            # High nibble
            nibble = (byte >> 4) & 0x0F
            step_index += index_table[nibble]
            if step_index < 0:
                step_index = 0
            elif step_index > 88:
                step_index = 88
            diff = step >> 3
            if nibble & 1:
                diff += step >> 2
            if nibble & 2:
                diff += step >> 1
            if nibble & 4:
                diff += step
            if nibble & 8:
                diff = -diff
            predictor += diff
            if predictor < -32768:
                predictor = -32768
            elif predictor > 32767:
                predictor = 32767
            step = step_table[step_index]
            append(predictor)

        arr = np.frombuffer(out, dtype=np.int16)
        if arr.size <= COMPRESS_FFT_PAD_N:
            return np.empty(0, dtype=np.float32)
        return arr[COMPRESS_FFT_PAD_N:].astype(np.float32) * 0.01

    def decode_with_sync(self, data: bytes) -> np.ndarray:
        """Decode mono SYNC-framed ADPCM audio into float32 in [-1.0, 1.0]."""
        index_table = _IMA_INDEX_TABLE
        step_table = _IMA_STEP_TABLE
        sync_bytes = _SYNC_BYTES

        step_index = self.step_index
        predictor = self.predictor
        step = self.step
        synchronized = self.synchronized
        sync_counter = self.sync_counter
        phase = self.phase
        sync_buf = self.sync_buffer
        sync_buf_idx = self.sync_buffer_index

        out = array("h")
        append = out.append

        for byte in data:
            if phase == 0:
                if byte == sync_bytes[synchronized]:
                    synchronized += 1
                    if synchronized == 4:
                        sync_buf_idx = 0
                        phase = 1
                else:
                    synchronized = 0
            elif phase == 1:
                sync_buf[sync_buf_idx] = byte
                sync_buf_idx += 1
                if sync_buf_idx == 4:
                    step_index, predictor = struct.unpack_from("<hh", sync_buf, 0)
                    if step_index < 0:
                        step_index = 0
                    elif step_index > 88:
                        step_index = 88
                    step = step_table[step_index]
                    sync_counter = 1000
                    phase = 2
            else:
                # Low nibble
                nibble = byte & 0x0F
                step_index += index_table[nibble]
                if step_index < 0:
                    step_index = 0
                elif step_index > 88:
                    step_index = 88
                diff = step >> 3
                if nibble & 1:
                    diff += step >> 2
                if nibble & 2:
                    diff += step >> 1
                if nibble & 4:
                    diff += step
                if nibble & 8:
                    diff = -diff
                predictor += diff
                if predictor < -32768:
                    predictor = -32768
                elif predictor > 32767:
                    predictor = 32767
                step = step_table[step_index]
                append(predictor)

                # High nibble
                nibble = (byte >> 4) & 0x0F
                step_index += index_table[nibble]
                if step_index < 0:
                    step_index = 0
                elif step_index > 88:
                    step_index = 88
                diff = step >> 3
                if nibble & 1:
                    diff += step >> 2
                if nibble & 2:
                    diff += step >> 1
                if nibble & 4:
                    diff += step
                if nibble & 8:
                    diff = -diff
                predictor += diff
                if predictor < -32768:
                    predictor = -32768
                elif predictor > 32767:
                    predictor = 32767
                step = step_table[step_index]
                append(predictor)

                if sync_counter == 0:
                    synchronized = 0
                    phase = 0
                else:
                    sync_counter -= 1

        self.step_index = step_index
        self.predictor = predictor
        self.step = step
        self.synchronized = synchronized
        self.sync_counter = sync_counter
        self.phase = phase
        self.sync_buffer_index = sync_buf_idx

        if not out:
            return np.empty(0, dtype=np.float32)
        return (np.frombuffer(out, dtype=np.int16).astype(np.float32) + 0.5) * (1.0 / 32768.0)

    def decode_stereo_with_sync(self, data: bytes) -> tuple[np.ndarray, np.ndarray]:
        """Decode stereo SYNC-framed ADPCM audio into (left, right) float32 arrays."""
        index_table = _IMA_INDEX_TABLE
        step_table = _IMA_STEP_TABLE
        sync_bytes = _SYNC_BYTES

        si1 = self.step_index
        pr1 = self.predictor
        st1 = self.step
        si2 = self.ch2_step_index
        pr2 = self.ch2_predictor
        st2 = self.ch2_step
        synchronized = self.synchronized
        sync_counter = self.sync_counter
        phase = self.phase
        sync_buf = self.sync_buffer
        sync_buf_idx = self.sync_buffer_index

        out_l = array("h")
        out_r = array("h")
        app_l = out_l.append
        app_r = out_r.append

        n = len(data)
        idx = 0
        while idx < n:
            byte = data[idx]
            if phase == 0:
                if byte == sync_bytes[synchronized]:
                    synchronized += 1
                    if synchronized == 4:
                        sync_buf_idx = 0
                        phase = 1
                else:
                    synchronized = 0
                idx += 1
            elif phase == 1:
                sync_buf[sync_buf_idx] = byte
                sync_buf_idx += 1
                if sync_buf_idx == 8:
                    si1, pr1, si2, pr2 = struct.unpack_from("<hhhh", sync_buf, 0)
                    si1 = max(0, min(88, si1))
                    si2 = max(0, min(88, si2))
                    st1 = step_table[si1]
                    st2 = step_table[si2]
                    sync_counter = 1000
                    phase = 2
                idx += 1
            else:
                # Left channel (2 nibbles)
                for nibble in (byte & 0x0F, (byte >> 4) & 0x0F):
                    si1 = max(0, min(88, si1 + index_table[nibble]))
                    diff = st1 >> 3
                    if nibble & 1:
                        diff += st1 >> 2
                    if nibble & 2:
                        diff += st1 >> 1
                    if nibble & 4:
                        diff += st1
                    if nibble & 8:
                        diff = -diff
                    pr1 = max(-32768, min(32767, pr1 + diff))
                    st1 = step_table[si1]
                    app_l(pr1)

                idx += 1
                if idx >= n:
                    break
                byte2 = data[idx]
                for nibble in (byte2 & 0x0F, (byte2 >> 4) & 0x0F):
                    si2 = max(0, min(88, si2 + index_table[nibble]))
                    diff = st2 >> 3
                    if nibble & 1:
                        diff += st2 >> 2
                    if nibble & 2:
                        diff += st2 >> 1
                    if nibble & 4:
                        diff += st2
                    if nibble & 8:
                        diff = -diff
                    pr2 = max(-32768, min(32767, pr2 + diff))
                    st2 = step_table[si2]
                    app_r(pr2)

                idx += 1
                if sync_counter == 0:
                    synchronized = 0
                    phase = 0
                else:
                    sync_counter -= 1

        self.step_index = si1
        self.predictor = pr1
        self.step = st1
        self.ch2_step_index = si2
        self.ch2_predictor = pr2
        self.ch2_step = st2
        self.synchronized = synchronized
        self.sync_counter = sync_counter
        self.phase = phase
        self.sync_buffer_index = sync_buf_idx

        if not out_l:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty
        left = (np.frombuffer(out_l, dtype=np.int16).astype(np.float32) + 0.5) * (1.0 / 32768.0)
        right = (np.frombuffer(out_r, dtype=np.int16).astype(np.float32) + 0.5) * (1.0 / 32768.0)
        return left, right
