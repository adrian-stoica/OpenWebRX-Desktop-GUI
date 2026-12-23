"""Local PC Audio DSP Engine & Large Jitter Ring Buffer for OpenWebRX+ GUI.

All audio decoding, noise reduction, auto-notch, filtering, AGC, resampling,
and PortAudio playback run completely off the Qt GUI thread so waterfall
dragging/zooming and Wi-Fi jitter never cause audio dropouts.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import sounddevice as sd

from .cw_decoder import CWDecoder, CWTelemetry
from .decoders import AprsDecoder, DscDecoder, NavtexDecoder, PskDecoder, RttyDecoder, SstvDecoder, WefaxDecoder
from .filters import butter_sos, fir_filter_stateful, firwin_lowpass, sos_filter_stateful


@dataclass
class DSPParams:
    """Thread-safe snapshot of user-configurable PC audio DSP settings."""

    # Output & Buffer
    volume: float = 0.85
    muted: bool = False
    target_buffer_ms: int = 650  # 150..3000 ms

    # Impulse Noise Blanker (QRN static crashes)
    nb_enabled: bool = False
    nb_threshold: float = 5.0  # MAD multiplier (2.5..10.0)

    # Spectral MMSE-STSA / Wiener Noise Reduction
    nr_enabled: bool = True
    nr_strength: float = 0.65  # 0.0..1.0
    nr_floor_db: float = -18.0  # -36..-6 dB
    nr_freeze: bool = False

    # Auto-Notch (kills 5 kHz heterodynes / carrier whistles)
    autonotch_enabled: bool = True
    autonotch_sensitivity_db: float = 9.0  # dB above local median
    cw_mode_active: bool = False  # bypasses Auto-Notch so CW tones are preserved

    # Local Audio Bandpass + Tone
    bp_enabled: bool = True
    hp_hz: float = 180.0  # 50..600 Hz
    lp_hz: float = 3600.0  # 1200..5500 Hz
    warmth_enabled: bool = True  # gentle HF de-emphasis shelf

    # Local Soft-Knee AGC / Compressor
    agc_enabled: bool = True
    agc_target_db: float = -15.0  # dBFS target RMS

    # True Binaural ISB / Stereo Synchronous AM from OpenWebRX+ 48 kHz I/Q stream
    binaural_iq: bool = False


@dataclass
class AudioTelemetry:
    """Live telemetry returned to the GUI status bar."""

    buffer_ms: float = 0.0
    target_ms: float = 650.0
    underruns: int = 0
    overruns: int = 0
    input_rate: int = 12000
    output_rate: int = 48000
    rebuffering: bool = True
    rms_db: float = -80.0
    agc_gain_db: float = 0.0
    notch_count: int = 0
    recording: bool = False
    recording_path: str = ""


class _SpectralProcessor:
    """75% overlap-add STFT engine for MMSE-STSA/Wiener NR + Auto-Notch."""

    def __init__(self, sample_rate: int = 12000) -> None:
        self.sample_rate = sample_rate
        self.n_fft = 512 if sample_rate <= 16000 else 1024
        self.hop = self.n_fft // 4
        self.n_bins = self.n_fft // 2 + 1

        # Analysis & synthesis Hann windows (COLAs cleanly at 75% overlap: sum(w^2) = 1.5)
        self.window = np.hanning(self.n_fft).astype(np.float32)
        self.ola_norm = float(np.sum(self.window[:: self.hop] ** 2))

        self.in_buf = np.zeros(self.n_fft, dtype=np.float32)
        self.in_fill = 0
        self.ola_buf = np.zeros(self.n_fft, dtype=np.float32)

        # Noise PSD & Decision-Directed Ephraim-Malah state
        self.noise_psd: Optional[np.ndarray] = None
        self.prev_clean_psd = np.zeros(self.n_bins, dtype=np.float32)
        self.prev_gain = np.ones(self.n_bins, dtype=np.float32)

        # Auto-Notch persistence tracker (EMA of narrowband peak-to-median ratio)
        self.tone_score = np.zeros(self.n_bins, dtype=np.float32)
        self.active_notches = 0

    def reset(self, sample_rate: Optional[int] = None) -> None:
        if sample_rate is not None and sample_rate != self.sample_rate:
            self.__init__(sample_rate)
            return
        self.in_buf.fill(0.0)
        self.in_fill = 0
        self.ola_buf.fill(0.0)
        self.noise_psd = None
        self.prev_clean_psd.fill(0.0)
        self.prev_gain.fill(1.0)
        self.tone_score.fill(0.0)
        self.active_notches = 0

    def process(self, samples: np.ndarray, params: DSPParams) -> np.ndarray:
        if not params.nr_enabled and not params.autonotch_enabled:
            return samples

        n = samples.size
        if n == 0:
            return samples

        out = np.empty(n, dtype=np.float32)
        out_pos = 0
        src_pos = 0

        # Feed input into sliding n_fft window in hop-sized chunks
        while src_pos < n:
            need = self.hop - (self.in_fill % self.hop)
            if self.in_fill < self.n_fft:
                need = min(self.n_fft - self.in_fill, n - src_pos)
                self.in_buf[self.in_fill : self.in_fill + need] = samples[src_pos : src_pos + need]
                self.in_fill += need
                # Output pass-through silence/zeros during initial fill
                out[out_pos : out_pos + need] = 0.0
                out_pos += need
                src_pos += need
                if self.in_fill < self.n_fft:
                    break
                # Process first complete frame
                frame_out = self._process_frame(self.in_buf, params)
                self.ola_buf += frame_out
                continue

            rem_in_hop = self.hop - ((self.in_fill - self.n_fft) % self.hop)
            take = min(rem_in_hop, n - src_pos)
            # Shift in_buf left by `take`
            self.in_buf[:-take] = self.in_buf[take:]
            self.in_buf[-take:] = samples[src_pos : src_pos + take]

            # Emit `take` samples from OLA buffer
            out[out_pos : out_pos + take] = self.ola_buf[:take]
            self.ola_buf[:-take] = self.ola_buf[take:]
            self.ola_buf[-take:] = 0.0

            src_pos += take
            out_pos += take
            self.in_fill += take

            if (self.in_fill - self.n_fft) % self.hop == 0:
                frame_out = self._process_frame(self.in_buf, params)
                self.ola_buf += frame_out

        return out

    def _process_frame(self, frame: np.ndarray, params: DSPParams) -> np.ndarray:
        spec = np.fft.rfft(frame * self.window)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32) + 1e-12

        gain = np.ones(self.n_bins, dtype=np.float32)

        # 1. Decision-Directed Wiener / MMSE-STSA Noise Reduction
        if params.nr_enabled and params.nr_strength > 0.001:
            if self.noise_psd is None:
                self.noise_psd = mag2.copy()
                self.prev_clean_psd = mag2.copy()

            if not params.nr_freeze:
                # Asymmetric noise floor tracker:
                # Drops fairly quickly when signal falls into noise floor,
                # rises very slowly so speech / music doesn't raise noise estimate.
                ratio = mag2 / (self.noise_psd + 1e-12)
                # Fast decay when quieter than noise estimate, slow rise when near floor
                alpha_up = np.where(ratio < 2.2, 0.012, 0.0008).astype(np.float32)
                alpha_dn = 0.14
                alpha = np.where(mag2 < self.noise_psd, alpha_dn, alpha_up)
                self.noise_psd = (1.0 - alpha) * self.noise_psd + alpha * mag2
                np.maximum(self.noise_psd, 1e-11, out=self.noise_psd)

            # Over-subtraction factor scaled by strength (1.2 .. 4.2)
            over_sub = 1.2 + 3.0 * float(params.nr_strength)
            noise_est = self.noise_psd * over_sub

            # Posteriori SNR gamma, decision-directed a priori SNR xi
            gamma = mag2 / (noise_est + 1e-12)
            dd_alpha = 0.96
            xi = dd_alpha * (self.prev_clean_psd / (noise_est + 1e-12)) + (1.0 - dd_alpha) * np.maximum(gamma - 1.0, 0.0)

            # Wiener-like smooth gain with spectral floor (eliminates musical noise)
            g_wiener = xi / (1.0 + xi)
            # Blend according to strength so strength=0 -> 1.0
            g_nr = 1.0 - float(params.nr_strength) * (1.0 - g_wiener)
            g_nr = np.power(np.clip(g_nr, 1e-4, 1.0), 1.0 + 0.6 * float(params.nr_strength))

            floor_lin = 10.0 ** (float(params.nr_floor_db) / 20.0)
            np.clip(g_nr, floor_lin, 1.0, out=g_nr)

            # Light 3-bin frequency smoothing of gain to eliminate metallic ringing
            g_smooth = g_nr.copy()
            g_smooth[1:-1] = 0.2 * g_nr[:-2] + 0.6 * g_nr[1:-1] + 0.2 * g_nr[2:]

            # Temporal smoothing on gain
            g_smooth = 0.35 * self.prev_gain + 0.65 * g_smooth
            self.prev_gain = g_smooth

            gain *= g_smooth
            self.prev_clean_psd = (g_smooth * g_smooth) * mag2
        else:
            self.prev_clean_psd = mag2

        # 2. Automatic Multi-Tone Heterodyne Notch Filter (bypassed in CW mode)
        notch_count = 0
        if params.autonotch_enabled and not params.cw_mode_active:
            # Local neighborhood median across ~15 bins (~350 Hz window at 12 kHz)
            log_mag = 10.0 * np.log10(mag2)
            # Fast rolling median using stride_tricks
            pad = 7
            padded = np.pad(log_mag, (pad, pad), mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * pad + 1)
            local_med = np.median(windows, axis=1)

            prominence_db = log_mag - local_med
            # Only search above ~250 Hz so we don't notch fundamental speech bass
            min_bin = max(3, int(250.0 * self.n_fft / self.sample_rate))
            thresh_db = float(params.autonotch_sensitivity_db)

            is_spike = prominence_db > thresh_db
            is_spike[:min_bin] = False

            # Smooth persistence score: rises over ~120 ms for steady carriers,
            # decays quickly when whistle stops (speech formants don't stay locked
            # to a single bin long enough to trigger deeply).
            target = np.where(is_spike, np.clip((prominence_db - thresh_db + 3.0) / 18.0, 0.0, 1.0), 0.0).astype(np.float32)
            self.tone_score = np.where(
                target > self.tone_score,
                0.88 * self.tone_score + 0.12 * target,
                0.78 * self.tone_score + 0.22 * target,
            )

            # Dilate strong tone scores by ±1 bin to catch carrier skirts
            dilated = self.tone_score.copy()
            dilated[1:-1] = np.maximum(dilated[1:-1], 0.7 * np.maximum(self.tone_score[:-2], self.tone_score[2:]))

            active = dilated > 0.25
            notch_count = int(np.count_nonzero(self.tone_score > 0.35))
            if notch_count > 0:
                # Attenuate up to -35 dB
                atten_db = -35.0 * np.clip((dilated - 0.15) / 0.85, 0.0, 1.0)
                notch_gain = np.where(active, 10.0 ** (atten_db / 20.0), 1.0).astype(np.float32)
                gain *= notch_gain

        self.active_notches = notch_count

        cleaned = np.fft.irfft(spec * gain, n=self.n_fft).astype(np.float32)
        return (cleaned * self.window) / self.ola_norm


class _StatefulResampler:
    """Click-free integer upsampler using stateful FIR lowpass (12 kHz -> 48 kHz)."""

    def __init__(self, factor: int = 4) -> None:
        self.factor = max(1, int(factor))
        if self.factor > 1:
            numtaps = 65
            cutoff = 0.92 / self.factor
            self.taps = (firwin_lowpass(numtaps, cutoff, beta=6.5) * self.factor).astype(np.float32)
            self.zi_l = np.zeros(numtaps - 1, dtype=np.float32)
            self.zi_r = np.zeros(numtaps - 1, dtype=np.float32)
        else:
            self.taps = None
            self.zi_l = None
            self.zi_r = None

    def reset(self, factor: int) -> None:
        if factor != self.factor:
            self.__init__(factor)
            return
        if self.zi_l is not None:
            self.zi_l.fill(0.0)
            self.zi_r.fill(0.0)

    def process_mono(self, x: np.ndarray) -> np.ndarray:
        if self.factor == 1 or x.size == 0:
            return x
        up = np.zeros(x.size * self.factor, dtype=np.float32)
        up[:: self.factor] = x
        y, self.zi_l = fir_filter_stateful(self.taps, up, self.zi_l)
        return y

    def process_stereo(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.factor == 1 or left.size == 0:
            return left, right
        up_l = np.zeros(left.size * self.factor, dtype=np.float32)
        up_r = np.zeros(right.size * self.factor, dtype=np.float32)
        up_l[:: self.factor] = left
        up_r[:: self.factor] = right
        yl, self.zi_l = fir_filter_stateful(self.taps, up_l, self.zi_l)
        yr, self.zi_r = fir_filter_stateful(self.taps, up_r, self.zi_r)
        return yl, yr


class _BinauralIQDemodulator:
    """True Binaural ISB / Stereo Synchronous AM demodulator from complex 48 kHz I/Q.

    1. Smart carrier-tracking 2nd-order PLL locks onto AM carriers (within ±250 Hz)
       for zero-beat Stereo Synchronous AM; gracefully relaxes to 0 Hz when no carrier
       is present (CW / SSB / DSB binaural band listening).
    2. 75%-overlap Hann Complex STFT splits negative frequencies (LSB) into Left ear
       and positive frequencies (USB) into Right ear with >70 dB sideband isolation.
    """

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.n_fft = 1024 if self.sample_rate >= 24000 else 512
        self.hop = self.n_fft // 4

        self.window = np.hanning(self.n_fft).astype(np.float32)
        self.ola_norm = float(np.sum(self.window[:: self.hop] ** 2))

        self.in_buf = np.zeros(self.n_fft, dtype=np.complex64)
        self.in_fill = 0
        self.ola_l = np.zeros(self.n_fft, dtype=np.float32)
        self.ola_r = np.zeros(self.n_fft, dtype=np.float32)

        # 2nd-order PLL state (64-sample subblocks -> 750 Hz loop update rate at 48 kHz)
        self._blk_n = 64
        self._phase = 0.0
        self._freq = 0.0
        self._car_ratio = 0.0
        self._carrier_bins = np.r_[0:6, self.n_fft - 5 : self.n_fft]  # ±250 Hz around DC
        self._max_freq = 2.0 * math.pi * 250.0 / float(self.sample_rate)
        fs_blk = float(self.sample_rate) / float(self._blk_n)
        wn = 2.0 * math.pi * 8.0 / fs_blk
        zeta = 0.85
        self._alpha = 2.0 * zeta * wn
        self._beta = (wn * wn) / float(self._blk_n)

    def reset(self, sample_rate: Optional[int] = None) -> None:
        if sample_rate is not None and int(sample_rate) != self.sample_rate:
            self.__init__(int(sample_rate))
            return
        self.in_buf.fill(0.0j)
        self.in_fill = 0
        self.ola_l.fill(0.0)
        self.ola_r.fill(0.0)
        self._phase = 0.0
        self._freq = 0.0
        self._car_ratio = 0.0

    def reset_pll(self) -> None:
        """Reset carrier tracker on frequency retune without clearing STFT window."""
        self._phase = 0.0
        self._freq = 0.0
        self._car_ratio = 0.0

    def _carrier_lock(self, z: np.ndarray) -> np.ndarray:
        """Apply FFT-gated synchronous AM PLL (auto-relaxes to 0 Hz on carrierless CW/SSB)."""
        n = z.size
        out = np.empty(n, dtype=np.complex64)
        blk_n = self._blk_n
        phase = self._phase
        freq = self._freq
        locked_mode = self._car_ratio > 0.08
        alpha = self._alpha
        beta = self._beta
        max_freq = self._max_freq
        two_pi = 2.0 * math.pi
        pi = math.pi
        k_full = np.arange(blk_n, dtype=np.float32)

        pos = 0
        while pos < n:
            m = min(blk_n, n - pos)
            blk = z[pos : pos + m]
            k = k_full if m == blk_n else k_full[:m]
            ang = -(phase + freq * k)
            rot = np.cos(ang) + 1j * np.sin(ang)
            z_s = (blk * rot).astype(np.complex64)
            out[pos : pos + m] = z_s

            if locked_mode:
                c = np.mean(z_s)
                err = math.atan2(float(c.imag), float(c.real))
                freq += beta * err
                if freq > max_freq:
                    freq = max_freq
                elif freq < -max_freq:
                    freq = -max_freq
                phase += m * freq + alpha * err
            else:
                freq *= 0.992
                phase += m * freq

            if phase > pi or phase < -pi:
                phase = ((phase + pi) % two_pi) - pi
            pos += m

        self._phase = phase
        self._freq = freq
        return out

    def _split_frame(self, frame_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split one Hann-windowed complex frame into Left (LSB, f<0) and Right (USB, f>0)."""
        n_fft = self.n_fft
        half = n_fft // 2
        Z = np.fft.fft(frame_z * self.window)

        # FFT-gated AM carrier presence detector inside ±250 Hz (immune to CW/SSB tones!)
        mag2 = (Z.real * Z.real + Z.imag * Z.imag).astype(np.float32)
        tot_p = float(np.sum(mag2)) + 1e-12
        car_p = float(np.max(mag2[self._carrier_bins]))
        self._car_ratio = 0.80 * self._car_ratio + 0.20 * (car_p / tot_p)

        Z[0] = 0.0j  # exact DC carrier removal
        Z[1] *= 0.25
        Z[-1] *= 0.25

        Z_usb = np.zeros(n_fft, dtype=np.complex64)
        Z_usb[1:half] = Z[1:half]

        Z_lsb = np.zeros(n_fft, dtype=np.complex64)
        Z_lsb[half + 1 :] = Z[half + 1 :]

        scale = (2.0 / self.ola_norm) * self.window
        right_usb = (np.fft.ifft(Z_usb).real * scale).astype(np.float32)
        left_lsb = (np.fft.ifft(Z_lsb).real * scale).astype(np.float32)
        return left_lsb, right_usb

    def process(self, i_samples: np.ndarray, q_samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        if sample_rate != self.sample_rate:
            self.reset(sample_rate)
        n = min(i_samples.size, q_samples.size)
        if n == 0:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty

        z = (i_samples[:n].astype(np.float32) + 1j * q_samples[:n].astype(np.float32)).astype(np.complex64)
        z_sync = self._carrier_lock(z)

        out_l = np.empty(n, dtype=np.float32)
        out_r = np.empty(n, dtype=np.float32)
        out_pos = 0
        src_pos = 0

        while src_pos < n:
            if self.in_fill < self.n_fft:
                need = min(self.n_fft - self.in_fill, n - src_pos)
                self.in_buf[self.in_fill : self.in_fill + need] = z_sync[src_pos : src_pos + need]
                self.in_fill += need
                out_l[out_pos : out_pos + need] = 0.0
                out_r[out_pos : out_pos + need] = 0.0
                out_pos += need
                src_pos += need
                if self.in_fill < self.n_fft:
                    break
                fl, fr = self._split_frame(self.in_buf)
                self.ola_l += fl
                self.ola_r += fr
                continue

            rem_in_hop = self.hop - ((self.in_fill - self.n_fft) % self.hop)
            take = min(rem_in_hop, n - src_pos)
            self.in_buf[:-take] = self.in_buf[take:]
            self.in_buf[-take:] = z_sync[src_pos : src_pos + take]

            out_l[out_pos : out_pos + take] = self.ola_l[:take]
            out_r[out_pos : out_pos + take] = self.ola_r[:take]
            self.ola_l[:-take] = self.ola_l[take:]
            self.ola_l[-take:] = 0.0
            self.ola_r[:-take] = self.ola_r[take:]
            self.ola_r[-take:] = 0.0

            self.in_fill += take
            out_pos += take
            src_pos += take

            if (self.in_fill - self.n_fft) % self.hop == 0:
                fl, fr = self._split_frame(self.in_buf)
                self.ola_l += fl
                self.ola_r += fr

        return out_l, out_r


class AudioDSPEngine:
    """Decoupled PC DSP worker + large jitter ring buffer + PortAudio output."""

    OUTPUT_RATE = 48000
    RING_CAPACITY_SEC = 6.0

    def __init__(self, device: Optional[int] = None) -> None:
        self._params_lock = threading.Lock()
        self._params = DSPParams()

        self._device = device
        self._running = False
        self._in_queue: queue.Queue[tuple[np.ndarray, Optional[np.ndarray], int]] = queue.Queue(maxsize=256)
        self._worker_thread: Optional[threading.Thread] = None
        self._stream: Optional[sd.OutputStream] = None

        # Large stereo ring buffer (float32, shape [capacity, 2])
        self._ring_cap = int(self.OUTPUT_RATE * self.RING_CAPACITY_SEC)
        self._ring = np.zeros((self._ring_cap, 2), dtype=np.float32)
        self._ring_lock = threading.Lock()
        self._read_pos = 0
        self._write_pos = 0
        self._buffered = 0
        self._rebuffering = True
        self._fade_in_rem = 0

        # Telemetry counters
        self._underruns = 0
        self._overruns = 0
        self._last_in_rate = 12000
        self._last_rms_db = -80.0
        self._last_agc_db = 0.0
        self._last_notch_count = 0

        # DSP stage states (owned solely by worker thread)
        self._dsp_rate = 12000
        self._binaural = _BinauralIQDemodulator(48000)
        self._prev_binaural = False
        self._binaural_reset_req = False
        self._spectral_l = _SpectralProcessor(12000)
        self._spectral_r = _SpectralProcessor(12000)
        self._resampler = _StatefulResampler(4)
        self.cw = CWDecoder(12000)
        self.wefax = WefaxDecoder(12000)
        self.sstv = SstvDecoder(12000)
        self.rtty = RttyDecoder(12000)
        self.navtex = NavtexDecoder(12000)
        self.psk = PskDecoder(12000)
        self.aprs = AprsDecoder(12000)
        self.dsc = DscDecoder(12000)

        self._sos_bp: Optional[np.ndarray] = None
        self._zi_bp_l: Optional[np.ndarray] = None
        self._zi_bp_r: Optional[np.ndarray] = None
        self._last_bp_key: tuple[int, float, float] = (0, 0.0, 0.0)

        self._sos_warmth: Optional[np.ndarray] = None
        self._zi_warm_l: Optional[np.ndarray] = None
        self._zi_warm_r: Optional[np.ndarray] = None
        self._last_warm_rate = 0

        # AGC state
        self._agc_env = 0.05
        self._agc_hang = 0
        self._agc_gain = 1.0

        # WAV Recording state
        self._rec_lock = threading.Lock()
        self._rec_wav: Optional[wave.Wave_write] = None
        self._rec_path = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @staticmethod
    def list_output_devices() -> list[tuple[Optional[int], str]]:
        devices: list[tuple[Optional[int], str]] = [(None, "System Default")]
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev.get("max_output_channels", 0) >= 2:
                    hostapi = sd.query_hostapis(dev["hostapi"])["name"]
                    devices.append((idx, f"{dev['name']} ({hostapi})"))
        except Exception:
            pass
        return devices

    def get_params(self) -> DSPParams:
        with self._params_lock:
            return DSPParams(**self._params.__dict__)

    def update_params(self, **kwargs) -> None:
        with self._params_lock:
            for k, v in kwargs.items():
                if hasattr(self._params, k):
                    setattr(self._params, k, v)

    def reset_noise_profile(self) -> None:
        """Clear learned noise floor so it re-adapts immediately."""
        self._spectral_l.noise_psd = None
        self._spectral_r.noise_psd = None

    def reset_binaural(self) -> None:
        """Reset Binaural PLL carrier lock on frequency retune."""
        self._binaural_reset_req = True

    def clear_buffer(self) -> None:
        """Flush ring buffer & queued audio (e.g., on profile/mode switch)."""
        while True:
            try:
                self._in_queue.get_nowait()
            except queue.Empty:
                break
        with self._ring_lock:
            self._read_pos = 0
            self._write_pos = 0
            self._buffered = 0
            self._rebuffering = True
            self._fade_in_rem = int(0.015 * self.OUTPUT_RATE)

    def start(self, device: Optional[int] = None) -> None:
        if device is not None or self._device is not None:
            self._device = device
        if self._running:
            return
        self._running = True
        self.clear_buffer()

        self._worker_thread = threading.Thread(target=self._worker_loop, name="AudioDSPWorker", daemon=True)
        self._worker_thread.start()

        self._open_stream()

    def set_device(self, device: Optional[int]) -> None:
        self._device = device
        if self._running:
            self._close_stream()
            self._open_stream()

    def stop(self) -> None:
        self._running = False
        self.stop_recording()
        self._close_stream()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None

    def push_audio(self, mono: np.ndarray, sample_rate: int = 12000) -> None:
        if not self._running or mono.size == 0:
            return
        try:
            self._in_queue.put_nowait((mono, None, sample_rate))
        except queue.Full:
            self._overruns += 1

    def push_stereo_audio(self, left: np.ndarray, right: np.ndarray, sample_rate: int = 48000) -> None:
        if not self._running or left.size == 0:
            return
        try:
            self._in_queue.put_nowait((left, right, sample_rate))
        except queue.Full:
            self._overruns += 1

    def start_recording(self, directory: str, freq_hz: int = 0, mode: str = "") -> str:
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        freq_tag = f"_{freq_hz // 1000}kHz" if freq_hz > 0 else ""
        mode_tag = f"_{mode.upper()}" if mode else ""
        path = os.path.join(directory, f"owrx_{stamp}{freq_tag}{mode_tag}.wav")
        with self._rec_lock:
            if self._rec_wav is not None:
                self._rec_wav.close()
            wf = wave.open(path, "wb")
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.OUTPUT_RATE)
            self._rec_wav = wf
            self._rec_path = path
        return path

    def stop_recording(self) -> str:
        with self._rec_lock:
            path = self._rec_path
            if self._rec_wav is not None:
                try:
                    self._rec_wav.close()
                except Exception:
                    pass
                self._rec_wav = None
            self._rec_path = ""
        return path

    def get_telemetry(self) -> AudioTelemetry:
        with self._ring_lock:
            buf_ms = (self._buffered / self.OUTPUT_RATE) * 1000.0
            rebuf = self._rebuffering
        with self._params_lock:
            target_ms = float(self._params.target_buffer_ms)
        with self._rec_lock:
            rec = self._rec_wav is not None
            rec_path = self._rec_path
        return AudioTelemetry(
            buffer_ms=buf_ms,
            target_ms=target_ms,
            underruns=self._underruns,
            overruns=self._overruns,
            input_rate=self._last_in_rate,
            output_rate=self.OUTPUT_RATE,
            rebuffering=rebuf,
            rms_db=self._last_rms_db,
            agc_gain_db=self._last_agc_db,
            notch_count=self._last_notch_count,
            recording=rec,
            recording_path=rec_path,
        )

    # ------------------------------------------------------------------
    # PortAudio Stream & Callback
    # ------------------------------------------------------------------
    def _open_stream(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=self.OUTPUT_RATE,
            channels=2,
            dtype="float32",
            blocksize=1024,  # ~21.3 ms hardware callback period -> rock solid on Windows
            device=self._device,
            callback=self._audio_callback,
            latency="high",
        )
        self._stream.start()

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        with self._params_lock:
            vol = 0.0 if self._params.muted else float(self._params.volume)
            target_frames = int((self._params.target_buffer_ms / 1000.0) * self.OUTPUT_RATE)

        with self._ring_lock:
            if self._rebuffering:
                if self._buffered < target_frames:
                    outdata.fill(0.0)
                    return
                self._rebuffering = False
                self._fade_in_rem = int(0.015 * self.OUTPUT_RATE)

            if self._buffered < frames:
                # Underrun: play what we have with smooth fade-out and enter rebuffering
                avail = self._buffered
                if avail > 0:
                    self._ring_read_locked(outdata[:avail], avail)
                    fade = np.linspace(1.0, 0.0, avail, dtype=np.float32)[:, None]
                    outdata[:avail] *= fade * vol
                outdata[avail:].fill(0.0)
                self._underruns += 1
                self._rebuffering = True
                return

            self._ring_read_locked(outdata, frames)

            if self._fade_in_rem > 0:
                n_fade = min(frames, self._fade_in_rem)
                start_val = 1.0 - (self._fade_in_rem / max(1.0, 0.015 * self.OUTPUT_RATE))
                end_val = 1.0 - ((self._fade_in_rem - n_fade) / max(1.0, 0.015 * self.OUTPUT_RATE))
                ramp = np.linspace(start_val, end_val, n_fade, dtype=np.float32)[:, None]
                outdata[:n_fade] *= ramp
                self._fade_in_rem -= n_fade

        if vol != 1.0:
            outdata *= vol

    def _ring_read_locked(self, dst: np.ndarray, frames: int) -> None:
        end = self._read_pos + frames
        if end <= self._ring_cap:
            dst[:] = self._ring[self._read_pos : end]
            self._read_pos = end % self._ring_cap
        else:
            first = self._ring_cap - self._read_pos
            dst[:first] = self._ring[self._read_pos :]
            rem = frames - first
            dst[first:] = self._ring[:rem]
            self._read_pos = rem
        self._buffered -= frames

    def _ring_write(self, stereo: np.ndarray) -> None:
        frames = stereo.shape[0]
        if frames == 0:
            return
        with self._ring_lock:
            free = self._ring_cap - self._buffered
            if frames > free:
                # Drop oldest samples to keep fresh live stream
                drop = frames - free
                self._read_pos = (self._read_pos + drop) % self._ring_cap
                self._buffered -= drop
                self._overruns += 1

            end = self._write_pos + frames
            if end <= self._ring_cap:
                self._ring[self._write_pos : end] = stereo
                self._write_pos = end % self._ring_cap
            else:
                first = self._ring_cap - self._write_pos
                self._ring[self._write_pos :] = stereo[:first]
                rem = frames - first
                self._ring[:rem] = stereo[first:]
                self._write_pos = rem
            self._buffered += frames

    # ------------------------------------------------------------------
    # DSP Worker Thread
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while self._running:
            try:
                left, right, rate = self._in_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            params = self.get_params()
            self._last_in_rate = rate

            if rate != self._dsp_rate:
                self._dsp_rate = rate
                self._spectral_l.reset(rate)
                self._spectral_r.reset(rate)
                factor = max(1, round(self.OUTPUT_RATE / max(1, rate)))
                self._resampler.reset(factor)
                self._last_bp_key = (0, 0.0, 0.0)
                self._last_warm_rate = 0

            is_stereo = right is not None

            # 0. True Binaural ISB / Stereo Synchronous AM demodulation from 48 kHz complex I/Q
            if params.binaural_iq and is_stereo:
                if not self._prev_binaural:
                    self._binaural.reset(rate)
                    self._prev_binaural = True
                    self._binaural_reset_req = False
                elif self._binaural_reset_req:
                    self._binaural.reset_pll()
                    self._binaural_reset_req = False
                left, right = self._binaural.process(left, right, rate)
            else:
                self._prev_binaural = False

            # 1. Impulse Noise Blanker
            if params.nb_enabled:
                left = self._apply_noise_blanker(left, params.nb_threshold)
                if is_stereo:
                    right = self._apply_noise_blanker(right, params.nb_threshold)

            # 1b. Local Digital Decoder taps (BEFORE Spectral NR & Auto-Notch!)
            # Each decoder returns immediately when disabled (zero idle overhead).
            dec_mono = (0.5 * (left + right)) if is_stereo else left
            self.cw.process(dec_mono, rate)
            self.wefax.process(dec_mono, rate)
            self.sstv.process(dec_mono, rate)
            self.rtty.process(dec_mono, rate)
            self.navtex.process(dec_mono, rate)
            self.psk.process(dec_mono, rate)
            self.aprs.process(dec_mono, rate)
            self.dsc.process(dec_mono, rate)

            # 2. Spectral MMSE-STSA NR + Auto-Notch
            left = self._spectral_l.process(left, params)
            self._last_notch_count = self._spectral_l.active_notches
            if is_stereo:
                right = self._spectral_r.process(right, params)

            # 3. Local Bandpass Filter (only when sample rate allows voice shaping)
            if params.bp_enabled:
                left, right = self._apply_bandpass(left, right, rate, params)

            # 4. Warmth / Gentle De-Emphasis
            if params.warmth_enabled:
                left, right = self._apply_warmth(left, right, rate)

            # 5. Soft-Knee AGC + Limiter
            if params.agc_enabled:
                left, right = self._apply_agc(left, right, rate, params)
            else:
                self._last_agc_db = 0.0
                np.tanh(left, out=left)
                if is_stereo:
                    np.tanh(right, out=right)

            # Update output RMS telemetry
            rms = float(np.sqrt(np.mean(left * left) + 1e-12))
            self._last_rms_db = max(-90.0, 20.0 * math.log10(rms))

            # 6. Upsample cleanly to 48 kHz
            if is_stereo:
                yl, yr = self._resampler.process_stereo(left, right)
                stereo = np.column_stack((yl, yr))
            else:
                y = self._resampler.process_mono(left)
                stereo = np.column_stack((y, y))

            # 7. Gentle drift-rate compensation so buffer stays near target_buffer_ms
            stereo = self._apply_drift_control(stereo, params.target_buffer_ms)

            # 8. Optional local WAV recording
            with self._rec_lock:
                if self._rec_wav is not None:
                    pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype("<i2")
                    try:
                        self._rec_wav.writeframes(pcm.tobytes())
                    except Exception:
                        pass

            self._ring_write(stereo)

    @staticmethod
    def _apply_noise_blanker(x: np.ndarray, threshold: float) -> np.ndarray:
        if x.size < 16:
            return x
        abs_x = np.abs(x)
        med = float(np.median(abs_x))
        mad = float(np.median(np.abs(abs_x - med))) * 1.4826 + 1e-5
        limit = med + threshold * mad
        spikes = abs_x > limit
        if not np.any(spikes):
            return x

        # Dilate by ±1 sample to catch impulse tails
        mask = spikes.copy()
        mask[1:] |= spikes[:-1]
        mask[:-1] |= spikes[1:]
        good = np.flatnonzero(~mask)
        if good.size < 2:
            return x
        out = x.copy()
        bad = np.flatnonzero(mask)
        out[bad] = np.interp(bad, good, x[good]).astype(np.float32)
        return out

    def _apply_bandpass(
        self,
        left: np.ndarray,
        right: Optional[np.ndarray],
        rate: int,
        params: DSPParams,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        nyq = rate * 0.5
        hp = max(30.0, min(params.hp_hz, nyq * 0.45))
        lp = max(hp + 200.0, min(params.lp_hz, nyq * 0.94))
        key = (rate, round(hp, 1), round(lp, 1))
        if key != self._last_bp_key:
            sos_hp = butter_sos(4, hp / nyq, btype="highpass")
            sos_lp = butter_sos(6, lp / nyq, btype="lowpass")
            self._sos_bp = np.vstack((sos_hp, sos_lp))
            self._zi_bp_l = np.zeros((self._sos_bp.shape[0], 2), dtype=np.float64)
            self._zi_bp_r = np.zeros((self._sos_bp.shape[0], 2), dtype=np.float64)
            self._last_bp_key = key

        yl, self._zi_bp_l = sos_filter_stateful(self._sos_bp, left, self._zi_bp_l)
        yl = yl.astype(np.float32)
        if right is not None:
            yr, self._zi_bp_r = sos_filter_stateful(self._sos_bp, right, self._zi_bp_r)
            return yl, yr.astype(np.float32)
        return yl, None

    def _apply_warmth(
        self, left: np.ndarray, right: Optional[np.ndarray], rate: int
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        if rate != self._last_warm_rate:
            nyq = rate * 0.5
            cutoff = min(1900.0, nyq * 0.85) / nyq
            self._sos_warmth = butter_sos(1, cutoff, btype="lowpass")
            self._zi_warm_l = np.zeros((1, 2), dtype=np.float64)
            self._zi_warm_r = np.zeros((1, 2), dtype=np.float64)
            self._last_warm_rate = rate

        wl, self._zi_warm_l = sos_filter_stateful(self._sos_warmth, left, self._zi_warm_l)
        yl = (0.55 * left + 0.45 * wl).astype(np.float32)
        if right is not None:
            wr, self._zi_warm_r = sos_filter_stateful(self._sos_warmth, right, self._zi_warm_r)
            return yl, (0.55 * right + 0.45 * wr).astype(np.float32)
        return yl, None

    def _apply_agc(
        self,
        left: np.ndarray,
        right: Optional[np.ndarray],
        rate: int,
        params: DSPParams,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        # Block RMS envelope follower with hang time (linked stereo RMS preserves L/R balance)
        if right is not None:
            block_rms = float(np.sqrt(0.5 * (np.mean(left * left) + np.mean(right * right)) + 1e-10))
        else:
            block_rms = float(np.sqrt(np.mean(left * left) + 1e-10))
        dt = left.size / max(1.0, float(rate))

        if block_rms > self._agc_env:
            # Fast attack (~25 ms)
            coeff = 1.0 - math.exp(-dt / 0.025)
            self._agc_env += coeff * (block_rms - self._agc_env)
            self._agc_hang = int(0.22 * rate)
        else:
            if self._agc_hang > 0:
                self._agc_hang = max(0, self._agc_hang - left.size)
            else:
                # Slow smooth release (~450 ms)
                coeff = 1.0 - math.exp(-dt / 0.45)
                self._agc_env += coeff * (block_rms - self._agc_env)

        target_lin = 10.0 ** (params.agc_target_db / 20.0)
        desired_gain = target_lin / max(self._agc_env, 1e-4)
        desired_gain = max(0.2, min(desired_gain, 8.0))  # up to +18 dB boost

        # Linearly ramp gain across block to prevent zipper noise
        ramp = np.linspace(self._agc_gain, desired_gain, left.size, dtype=np.float32)
        self._agc_gain = desired_gain
        self._last_agc_db = 20.0 * math.log10(max(desired_gain, 1e-6))

        yl = np.tanh(left * ramp * 0.92).astype(np.float32)
        if right is not None:
            yr = np.tanh(right * ramp * 0.92).astype(np.float32)
            return yl, yr
        return yl, None

    def _apply_drift_control(self, stereo: np.ndarray, target_ms: int) -> np.ndarray:
        """Micro-resample (±0.35%) when buffer drifts far above target to keep latency bounded."""
        with self._ring_lock:
            buf_ms = (self._buffered / self.OUTPUT_RATE) * 1000.0
            rebuf = self._rebuffering

        if rebuf or stereo.shape[0] < 64:
            return stereo

        high_thresh = target_ms + max(350.0, target_ms * 0.45)
        if buf_ms > high_thresh:
            # Slightly speed up playback (~0.5% — completely imperceptible pitch shift)
            n = stereo.shape[0]
            new_n = max(32, int(n * 0.995))
            if new_n < n:
                xp = np.linspace(0.0, 1.0, n, dtype=np.float32)
                xnew = np.linspace(0.0, 1.0, new_n, dtype=np.float32)
                out = np.empty((new_n, 2), dtype=np.float32)
                out[:, 0] = np.interp(xnew, xp, stereo[:, 0])
                out[:, 1] = np.interp(xnew, xp, stereo[:, 1])
                return out
        return stereo
