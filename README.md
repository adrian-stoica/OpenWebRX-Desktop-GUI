# OpenWebRX+ Desktop GUI

Windows desktop client for **OpenWebRX+** receivers (PySide6, pure NumPy, PortAudio). Connects directly over WebSocket and handles audio buffering, noise reduction, filtering, and digital mode decoding locally on the PC.

Works with your own local OpenWebRX+ instance (e.g. `http://192.168.1.100:8073`) or public receivers listed on **[Receiverbook — OpenWebRX Directory](https://www.receiverbook.de/?type=openwebrx&band=)**.

![OpenWebRX+ Desktop GUI — 40m FT8 & Shortwave Waterfall with Local PC Audio DSP](assets/screenshot.jpg)

## Features

### Receiver & Waterfall
- **60 FPS HiDPI waterfall & spectrum:** zero-rebuild 3-level peak-preserving `RGB32` mipmap ring buffer (instant zoom/pan with dynamic tall-window row scaling), 1024-step LUTs with 8 colormaps (`SDR# Classic`, `SDR# Dark HD`, `Default`, `Google Turbo`, `Viridis`, `Inferno`, `Deep Ocean`, `Grayscale`), `Contrast` (gamma) and asymmetric `Smooth` (attack/decay) controls, sub-pixel anti-aliased spectrum with vertical frequency grid and `Peak Hold`.
- **Tuning & passband:** `SAM / AM / LSB / USB / CW / FT8 / FM / WFM` (with live **FM Broadcast RDS** station/RadioText/RT+ ribbon and fixed `±75 kHz` filter), **Binaural ISB (`L: LSB | R: USB`)**, dynamic **Digital Voice / Broadcast** selector (`DMR`, `D-STAR`, `YSF`, `NXDN`, `P25`, `M17`, `FreeDV`, `DRM`, `DAB` — shown only when supported by the connected server, with live `metadata` bar), draggable passband edges, bandwidth presets (`2.4k–6k`), direct frequency entry (`7.320` MHz or `4625` kHz), steps from `10 Hz` to `100 kHz` including `3.125 / 6.25 / 12.5 kHz` (with PMR446 raster support), multi-SDR profile selector, S-meter, squelch, server telemetry, and a `Map` shortcut (`<server>/map`).
- **SNR Auto-Scanner & page-turn tuning:** start scanning up/down via `◀ Scan` / `Scan ▶` or **2 rapid scroll bursts** (same direction boosts speed `10 → 15 → 18 steps/s`, opposite scroll / click / `Esc` stops). Sweeps live audio and passband across the spectrum, locks onto signals above the adjustable local `SNR` threshold (`6–26 dB`) without jarring waterfall resets, and turns frequency pages seamlessly at band or zoom edges during both scanning and fine tuning.
- **EiBi & bandplan bookmarks:** clickable labels with station/distance tooltips (includes optional [`EiBi_Bookmarks_Updater/`](EiBi_Bookmarks_Updater/) server-side hourly updater script for OpenWebRX / OpenWebRX+).
- **Desktop ergonomics:** compact resizable right sidebar with collapsible sections (width and fold state saved in `config.json`) and Windows single-instance protection (re-opening brings the existing window to front).
- **Anti-Ban Guard:** throttles rapid profile switches and reconnects to avoid triggering OpenWebRX+ bot bans on public or local servers.

### Local PC Audio DSP (dedicated worker thread)
- **True Binaural ISB / Stereo Synchronous AM:** uses the OpenWebRX+ 48 kHz `iq` stream with a local FFT-gated synchronous AM PLL (`±250 Hz`) and complex STFT sideband splitter routing LSB to the Left ear and USB to the Right ear (>50–66 dB AM sideband separation, >114 dB on CW/SSB).
- **Jitter ring buffer:** `150–3000 ms` (default `650 ms`) with drift compensation to absorb Wi-Fi jitter.
- **Spectral Noise Reduction (MMSE-STSA / Wiener):** STFT 512 with 75% overlap-add, adjustable strength/floor, and **Freeze Noise**.
- **Auto-Notch:** attenuates steady heterodyne whistles up to `-35 dB` (automatically bypassed in CW/digital modes).
- **Impulse Noise Blanker (QRN),** **Butterworth HP/LP + Warmth**, **Linked Stereo Soft-Knee AGC**, and local **48 kHz stereo WAV recording** (`recordings/`).

### Digital Mode Decoders
- **Local PC decoders (zero extra server CPU):**
  - **CW (Morse):** Auto-Pitch AFC (`400–1200 Hz`) and adaptive Auto-WPM (`5–50 WPM`).
  - **WEFAX (HF Weather FAX):** `120 / 60 LPM`, IOC 576, auto/manual phasing, slant correction, PNG export, DDH47 presets.
  - **SSTV:** VIS auto-detection + manual start (`Martin M1/M2`, `Scottie S1/S2`, `Robot 36`, `PD120`), live RGB, PNG export.
  - **RTTY (Baudot ITA2):** `45.45/170`, `50/450` (DDH47), `50/85` (DDH47 LW `147.3 kHz`), `50/850`, adjustable center tone and polarity (`REV`).
  - **NAVTEX / SITOR-B:** `100 baud / 170 Hz`, CCIR-476 4-of-7 FEC with DX/RX interleaving (`518 / 490 kHz` presets).
  - **PSK31 / PSK63:** DBPSK with Auto-Pitch AFC, Early-Late clock recovery, and G3PLX Varicode.
  - **APRS / Packet (1200 baud Bell 202 AFSK):** NRZI, HDLC unstuffing, CRC-16-CCITT AX.25 verification (`144.800` / `145.825 MHz` NFM).
  - **Maritime DSC (ITU-R M.493):** `100 baud / 170 Hz` 10-bit self-checking FEC + ECC (`2187.5 / 4207.5 / 8414.5 / 12577 kHz` USB).
- **Dynamic Server Decoders (`Server Dec`):** displays only server-side modes available on the connected OpenWebRX+ server (`FT8`, `FT4`, `WSPR`, `JT65`, `JT9`, `FST4`, `Q65`, `JS8Call`, `HFDL`, `ACARS`, `VDL2`, `ADS-B`, `AIS`, `POCSAG`, `Radiosonde`, `ISM`, `Meshtastic/LoRa`, `Skimmers`) with UTC cycle bar, CQ filter, and automatic grid/coordinate distance calculation.

## Install (Windows 10/11 64-bit)

Download **`OpenWebRX-GUI-Setup.exe`** from [Releases](https://github.com/adrian-stoica/OpenWebRX-Desktop-GUI/releases). Installs per-user (`%LOCALAPPDATA%\Programs\OpenWebRX-GUI`, no admin rights needed) with Start Menu/Desktop shortcuts and an uninstaller.

Settings (`config.json`) and recordings/images (`recordings/`) are saved next to `OpenWebRX-GUI.exe`.

## Run & Build from Source

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Build `--onedir` binary and Windows installer (requires `pyinstaller` and [NSIS](https://nsis.sourceforge.io/)):

```powershell
.\.venv\Scripts\pip.exe install pyinstaller
.\.venv\Scripts\pyinstaller.exe --noconfirm --clean OpenWebRX-GUI.spec
makensis installer\OpenWebRX-GUI.nsi
```

## Controls & Shortcuts

- **Scroll wheel** on waterfall — step frequency up / down (auto-turns pages at screen edges)
- **2 rapid scroll bursts** — start SNR Auto-Scan in that direction (repeat in same direction to boost `10 → 15 → 18 steps/s`; scroll opposite direction, click, or press `Esc` to stop)
- **Scroll** over the yellow passband bar — shift filter left / right (`50 Hz` PBT); **Shift / Ctrl + Scroll** — widen / narrow filter (`50 Hz`)
- **Ctrl + Scroll** *(or **Shift + Scroll**)* — zoom in / out
- **Left-drag** on waterfall — pan; **Left-click** — tune to frequency
- `←` / `→` — tune down / up one step
- `Shift + ←` / `Shift + →` — side-step center frequency (±25%)
- `M` — Mute / Unmute
- `A` — Auto-level waterfall

## License

MIT — YO3IWA
