"""OpenWebRX+ WebSocket protocol client running in a dedicated asyncio thread.

Decodes FFT frames for the GUI and routes audio frames directly into
AudioDSPEngine (completely bypassing the Qt main event loop).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QObject, Signal
import websockets

from .adpcm import ImaAdpcmCodec
from .dsp import AudioDSPEngine


class OpenWebRXClient(QObject):
    """Background WebSocket client implementing the OpenWebRX+ v1.2.x protocol."""

    connected_changed = Signal(bool, str)
    server_version = Signal(str)
    receiver_details = Signal(dict)
    config_received = Signal(dict)
    profiles_received = Signal(list)
    bookmarks_received = Signal(list, str)  # (items, source: 'server' | 'dial')
    bands_received = Signal(list)
    modes_received = Signal(list)
    smeter_received = Signal(float)
    cpu_received = Signal(float)
    temp_received = Signal(float)
    clients_received = Signal(int)
    fft_received = Signal(object)  # np.ndarray float32 dB
    metadata_received = Signal(dict)  # DMR/D-STAR/YSF/NXDN/P25/M17/DRM/DAB live metadata
    secondary_demod_received = Signal(dict)  # Server-side digital decodes (WSJT-X, HFDL, AIS, ACARS, etc.)
    log_message = Signal(str, bool)  # (msg, is_error)
    anti_ban_notice = Signal(str)
    net_kbps = Signal(float)

    def __init__(self, dsp: AudioDSPEngine, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._dsp = dsp
        self._url = ""
        self._magic_key = ""

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ws: Optional[Any] = None
        self._stop_event = threading.Event()
        self._send_queue: Optional[asyncio.Queue[str]] = None

        self._fft_codec = ImaAdpcmCodec()
        self._audio_codec = ImaAdpcmCodec()
        self._fft_compression = "adpcm"
        self._audio_compression = "adpcm"
        self._fft_size = 4096
        self._output_rate = 12000
        self._hd_output_rate = 48000

        # Network throughput tracker
        self._bytes_window = 0
        self._bytes_ts = time.monotonic()

        # Client-side OpenWebRX+ Anti-Ban Guard (mirrors owrx/connection.py robotAlert)
        self._profile_lock = threading.Lock()
        self._last_profile_ts = 0.0
        self._robot_alert = 0.0
        self._pending_profile_id: Optional[str] = None
        self._profile_timer_task: Optional[asyncio.Task] = None
        self._banned_abort = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def connect_to(self, host_or_url: str, magic_key: str = "") -> None:
        self.disconnect_from()
        self._url = self._normalize_ws_url(host_or_url)
        self._magic_key = magic_key
        self._stop_event.clear()

        self._thread = threading.Thread(target=self._run_loop, name="OpenWebRXWS", daemon=True)
        self._thread.start()

    def disconnect_from(self) -> None:
        self._stop_event.set()
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._close_ws(), self._loop)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    @staticmethod
    def _normalize_ws_url(raw: str) -> str:
        s = raw.strip()
        if not s:
            return "ws://192.168.1.100:8073/ws/"
        if s.startswith("https://"):
            s = "wss://" + s[8:]
        elif s.startswith("http://"):
            s = "ws://" + s[7:]
        elif not (s.startswith("ws://") or s.startswith("wss://")):
            s = "ws://" + s
        s = s.rstrip("/")
        if not s.endswith("/ws"):
            s += "/ws"
        return s + "/"

    # ------------------------------------------------------------------
    # Outgoing commands (safe to call from Qt GUI thread)
    # ------------------------------------------------------------------
    def _send_json(self, payload: dict) -> None:
        if self._loop and self._loop.is_running() and self._send_queue is not None:
            text = json.dumps(payload)
            self._loop.call_soon_threadsafe(self._send_queue.put_nowait, text)

    def start_dsp(self) -> None:
        self._send_json({"type": "dspcontrol", "action": "start"})

    def set_dsp_params(self, **params) -> None:
        clean = {k: v for k, v in params.items() if v is not None}
        if clean:
            self._send_json({"type": "dspcontrol", "params": clean})

    def select_profile(self, profile_id: str) -> None:
        """Select SDR profile with built-in OpenWebRX+ Anti-Ban rate guard.

        OpenWebRX+ bans clients for 12h when robotAlert >= 30 (each switch within
        10s adds (10 - dt); waiting >= 10s resets robotAlert to 0). We mirror that
        score with a conservative ceiling (20.0): quick 1-2 switches go immediately,
        while rapid bursts coalesce to the latest profile and wait for cooldown.
        """
        now = time.monotonic()
        with self._profile_lock:
            dt = (now - self._last_profile_ts) if self._last_profile_ts > 0.0 else 999.0
            score = 10.0 - dt
            projected = 0.0 if score < 0.0 else (self._robot_alert + score)

            if projected >= 20.0:
                # Delay & coalesce until 10.3s after last profile switch so server resets robotAlert to 0
                delay = max(0.2, 10.3 - dt)
                self._pending_profile_id = profile_id
                notice = f"Anti-Ban Guard: switching profile in {delay:.1f}s..."
                self.anti_ban_notice.emit(notice)
                self.log_message.emit(
                    f"Anti-Ban Guard: switching profile in {delay:.1f}s (preventing OpenWebRX+ bot ban)...",
                    False,
                )
                if self._loop and self._loop.is_running():
                    self._loop.call_soon_threadsafe(self._schedule_delayed_profile, delay)
                return

            # Safe to send immediately
            self._pending_profile_id = None
            self._robot_alert = projected
            self._last_profile_ts = now

        self._send_profile_now(profile_id)

    def _send_profile_now(self, profile_id: str) -> None:
        self._audio_codec.reset()
        self._dsp.clear_buffer()
        self._send_json({
            "type": "selectprofile",
            "params": {"profile": profile_id, "key": self._magic_key},
        })

    def _schedule_delayed_profile(self, delay: float) -> None:
        if self._profile_timer_task and not self._profile_timer_task.done():
            self._profile_timer_task.cancel()
        if self._loop and self._loop.is_running():
            self._profile_timer_task = self._loop.create_task(self._delayed_profile_worker(delay))

    async def _delayed_profile_worker(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        with self._profile_lock:
            pid = self._pending_profile_id
            self._pending_profile_id = None
            if not pid:
                return
            self._robot_alert = 0.0
            self._last_profile_ts = time.monotonic()
        self._send_profile_now(pid)

    def set_center_frequency(self, freq_hz: int) -> None:
        self._send_json({
            "type": "setfrequency",
            "params": {"frequency": int(freq_hz), "key": self._magic_key},
        })

    def set_magic_key(self, key: str) -> None:
        self._magic_key = key

    # ------------------------------------------------------------------
    # Asyncio Thread
    # ------------------------------------------------------------------
    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._session_loop())
        finally:
            self._loop.close()
            self._loop = None

    async def _close_ws(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass

    async def _session_loop(self) -> None:
        backoff = 2.0
        self._banned_abort = False
        while not self._stop_event.is_set():
            self._send_queue = asyncio.Queue()
            self._audio_codec.reset()
            self._fft_codec.reset()
            with self._profile_lock:
                self._last_profile_ts = time.monotonic()
                self._robot_alert = 0.0
                self._pending_profile_id = None
            conn_start = time.monotonic()
            self.log_message.emit(f"Connecting to {self._url} ...", False)
            try:
                async with websockets.connect(
                    self._url,
                    max_size=4 * 1024 * 1024,
                    ping_interval=None,
                    ping_timeout=None,
                    open_timeout=10,
                    proxy=None,
                    compression=None,
                ) as ws:
                    self._ws = ws
                    self.connected_changed.emit(True, self._url)

                    # Exact OpenWebRX+ handshake
                    await ws.send("SERVER DE CLIENT client=openwebrx.js type=receiver")
                    await ws.send(json.dumps({
                        "type": "connectionproperties",
                        "params": {
                            "output_rate": self._output_rate,
                            "hd_output_rate": self._hd_output_rate,
                        },
                    }))

                    sender_task = asyncio.create_task(self._sender(ws))
                    try:
                        while not self._stop_event.is_set():
                            try:
                                message = await asyncio.wait_for(ws.recv(), timeout=25.0)
                            except asyncio.TimeoutError:
                                raise TimeoutError("No data received from OpenWebRX+ for 25s")
                            self._handle_message(message)
                            if (time.monotonic() - conn_start) >= 5.0:
                                backoff = 2.0
                    finally:
                        sender_task.cancel()
                        try:
                            await sender_task
                        except asyncio.CancelledError:
                            pass
                        if self._profile_timer_task and not self._profile_timer_task.done():
                            self._profile_timer_task.cancel()
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.log_message.emit(f"WebSocket error: {exc}", True)
            finally:
                self._ws = None
                self.connected_changed.emit(False, self._url)

            if self._stop_event.is_set() or self._banned_abort:
                break
            # Keep reconnect interval >= 3s on fast drops so we never trigger server robotScore
            if (time.monotonic() - conn_start) < 3.0:
                backoff = max(backoff, 4.0)
            self.log_message.emit(f"Reconnecting in {backoff:.0f}s...", False)
            for _ in range(int(backoff * 10)):
                if self._stop_event.is_set():
                    break
                await asyncio.sleep(0.1)
            backoff = min(backoff * 2.0, 30.0)

    async def _sender(self, ws: Any) -> None:
        assert self._send_queue is not None
        while not self._stop_event.is_set():
            msg = await self._send_queue.get()
            await ws.send(msg)

    # ------------------------------------------------------------------
    # Message Decoding
    # ------------------------------------------------------------------
    def _track_bytes(self, n: int) -> None:
        self._bytes_window += n
        now = time.monotonic()
        dt = now - self._bytes_ts
        if dt >= 1.0:
            kbps = (self._bytes_window * 8.0) / (dt * 1000.0)
            self.net_kbps.emit(kbps)
            self._bytes_window = 0
            self._bytes_ts = now

    def _handle_message(self, message: str | bytes) -> None:
        if isinstance(message, str):
            self._track_bytes(len(message))
            self._handle_text(message)
        else:
            self._track_bytes(len(message))
            self._handle_binary(message)

    def _handle_text(self, text: str) -> None:
        if text.startswith("CLIENT DE SERVER"):
            parts = dict(
                p.split("=", 1) for p in text[17:].split() if "=" in p
            )
            ver = parts.get("version", "unknown")
            self.server_version.emit(ver)
            self.log_message.emit(f"Server acknowledged: OpenWebRX+ {ver}", False)
            return

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return

        msg_type = data.get("type")
        val = data.get("value")

        if msg_type == "config" and isinstance(val, dict):
            if "audio_compression" in val:
                self._audio_compression = val["audio_compression"]
                self._audio_codec.reset()
            if "fft_compression" in val:
                self._fft_compression = val["fft_compression"]
            if "fft_size" in val:
                try:
                    self._fft_size = max(256, int(val["fft_size"]))
                except (TypeError, ValueError):
                    pass
            self.config_received.emit(val)
        elif msg_type == "receiver_details" and isinstance(val, dict):
            self.receiver_details.emit(val)
        elif msg_type == "profiles" and isinstance(val, list):
            self.profiles_received.emit(val)
        elif msg_type == "bookmarks" and isinstance(val, list):
            self.bookmarks_received.emit(val, "server")
        elif msg_type == "dial_frequencies" and isinstance(val, list):
            converted = [
                {
                    "name": d.get("mode", "").upper(),
                    "modulation": d.get("mode", ""),
                    "frequency": d.get("frequency", 0),
                    "underlying": d.get("underlying", ""),
                }
                for d in val
            ]
            self.bookmarks_received.emit(converted, "dial")
        elif msg_type == "bands" and isinstance(val, list):
            self.bands_received.emit(val)
        elif msg_type == "modes" and isinstance(val, list):
            self.modes_received.emit(val)
        elif msg_type == "smeter" and val is not None:
            try:
                self.smeter_received.emit(float(val))
            except (TypeError, ValueError):
                pass
        elif msg_type == "cpuusage" and val is not None:
            try:
                self.cpu_received.emit(float(val))
            except (TypeError, ValueError):
                pass
        elif msg_type == "temperature" and val is not None:
            try:
                self.temp_received.emit(float(val))
            except (TypeError, ValueError):
                pass
        elif msg_type == "clients" and val is not None:
            try:
                self.clients_received.emit(int(val))
            except (TypeError, ValueError):
                pass
        elif msg_type == "metadata" and isinstance(val, dict):
            self.metadata_received.emit(val)
        elif msg_type == "secondary_demod":
            if isinstance(val, dict):
                self.secondary_demod_received.emit(val)
            elif isinstance(val, str) and val.strip():
                self.secondary_demod_received.emit({"mode": "SERVER", "msg": val.strip()})
        elif msg_type in ("sdr_error", "demodulator_error", "log_message"):
            self.log_message.emit(str(val), msg_type != "log_message")
        elif msg_type == "backoff":
            reason = str(data.get("reason", ""))
            self.log_message.emit(f"Server busy / backoff: {reason}", True)
            if "ban" in reason.lower():
                self._banned_abort = True
                self._stop_event.set()
                self.log_message.emit("Auto-reconnect paused because server reported client ban.", True)

    def _handle_binary(self, raw: bytes) -> None:
        if len(raw) < 2:
            return
        pkt_type = raw[0]
        payload = raw[1:]

        if pkt_type == 1:
            # Main FFT data (OpenWebRX+ may concatenate 2+ FFT frames in a single WebSocket packet!)
            if self._fft_compression == "none":
                frame_bytes = self._fft_size * 4
                if frame_bytes > 0 and len(payload) >= frame_bytes and len(payload) % frame_bytes == 0:
                    for off in range(0, len(payload), frame_bytes):
                        arr = np.frombuffer(payload[off : off + frame_bytes], dtype="<f4").copy()
                        if arr.size > 0:
                            self.fft_received.emit(arr)
                else:
                    arr = np.frombuffer(payload, dtype="<f4").copy()
                    if arr.size > 0:
                        self.fft_received.emit(arr)
            else:
                # Each ADPCM FFT frame is (fft_size + COMPRESS_FFT_PAD_N) // 2 bytes (e.g. 2053 for 4096 bins)
                frame_bytes = (self._fft_size + 10) // 2
                if frame_bytes > 0 and len(payload) >= frame_bytes and len(payload) % frame_bytes == 0:
                    for off in range(0, len(payload), frame_bytes):
                        arr = self._fft_codec.decode_fft(payload[off : off + frame_bytes])
                        if arr.size > 0:
                            self.fft_received.emit(arr)
                else:
                    arr = self._fft_codec.decode_fft(payload)
                    if arr.size > 0:
                        self.fft_received.emit(arr)
        elif pkt_type == 2:
            # Standard mono audio (12000 Hz)
            if self._audio_compression == "adpcm":
                samples = self._audio_codec.decode_with_sync(payload)
            else:
                samples = (np.frombuffer(payload, dtype="<i2").astype(np.float32) + 0.5) * (1.0 / 32768.0)
            if samples.size > 0:
                self._dsp.push_audio(samples, self._output_rate)
        elif pkt_type == 4:
            # HD mono audio (48000 Hz)
            if self._audio_compression == "adpcm":
                samples = self._audio_codec.decode_with_sync(payload)
            else:
                samples = (np.frombuffer(payload, dtype="<i2").astype(np.float32) + 0.5) * (1.0 / 32768.0)
            if samples.size > 0:
                self._dsp.push_audio(samples, self._hd_output_rate)
        elif pkt_type == 6:
            # HD stereo audio (48000 Hz)
            if self._audio_compression == "adpcm":
                left, right = self._audio_codec.decode_stereo_with_sync(payload)
            else:
                interleaved = (np.frombuffer(payload, dtype="<i2").astype(np.float32) + 0.5) * (1.0 / 32768.0)
                left = interleaved[0::2]
                right = interleaved[1::2]
            if left.size > 0:
                self._dsp.push_stereo_audio(left, right, self._hd_output_rate)
