# OpenWebRX+ Desktop GUI (Windows) — Local PC Audio DSP

Aplicație nativă Windows (Qt6 / PySide6 + NumPy pur + PortAudio) pentru conectare directă prin WebSocket la serverul tău **OpenWebRX+** (ex. `http://192.168.1.100:8073`), cu **procesare audio completă pe PC**, **buffer anti-jitter mare**, **filtre avansate de zgomot** și **decodoare digitale locale** pentru unde scurte (SW) și benzi HAM.

## Caracteristici principale

- **Interfață completă OpenWebRX+:**
  - Waterfall live la **60 FPS** (ring buffer zero-copy cu istoric brut FFT — zoom, pan, schimbarea temei și `Min/Max dB` se actualizează instant pe toată imaginea; scroll sub-pixel și spectru interpolate lin la 60 FPS), teme Default, Google Turbo, Viridis, Inferno, Deep Ocean, Grayscale.
  - Bară de **bookmark-uri EiBi & bandplan** cu tooltip (stație, frecvență, locație emițător și distanță) + click direct pentru acord.
  - Filtru passband galben interactiv (tragi de margini pentru `low_cut` / `high_cut`), preset-uri rapide (`2.4k`, `3.2k`, `4.5k`, `6k`, `8k`), moduri `SAM / AM / LSB / USB / CW / FM / WFM`.
  - Toate profilurile de pe server, pas de acord (`10 Hz – 25 kHz`), navigare `< / >` (click stânga: pas, click dreapta: *side-stepping* ±25% bandă), tastare directă de frecvență (`7.320` MHz sau `4625` kHz).
  - S-meter, Squelch, telemetrie server (CPU, temperatură, clienți, bitrate), înregistrare audio locală **WAV 48 kHz** în `recordings/`.

- **Procesare Audio Locală pe PC (fir dedicat, separat de GUI):**
  - **Jitter Ring Buffer mare (150 ms – 3000 ms, implicit 650 ms)** cu compensare lină de drift de ceas și fade-in/out — elimină complet sacadările („săritul de CD”) când tragi de waterfall sau la variații de Wi-Fi.
  - **PC Spectral NR (MMSE-STSA / Wiener Decision-Directed):** STFT 512 cu 75% overlap-add, estimare asimetrică a zgomotului de fond + opțiune **Freeze Noise** (poți bloca profilul de zgomot) — mult mai natural și fără efectul metalic al NR-ului de pe Pi.
  - **Auto-Notch (Anti-Whistle):** detectează și atenuează automat fluierăturile / bătăile heterodine de la posturile vecine (ex. purtătoarele la ±5 kHz pe SW) cu până la -35 dB.
  - **Noise Blanker (QRN):** elimină impulsurile scurte de paraziți atmosferici / comutații electrice.
  - **Filtru Audio Local Butterworth (HP + LP) & Warmth/De-emphasis:** taie brumul sub 180 Hz și fâșâitul peste 3600 Hz.
  - **Local Soft-Knee AGC + Limiter:** nivelează variațiile de *fading* (QSB) pe unde scurte.
  - **Decodor CW (Morse) local tip fldigi:** Auto-Pitch (AFC 400–1200 Hz cu opțiune manuală), Auto-WPM adaptiv (5–50 WPM), detector în cuadratură cu filtru Bessel 55 Hz, prag adaptiv QSB, LED live de manipulare și bypass automat pentru Auto-Notch.
  - **Panou `Digi Local` (5 decodoare digitale 100% locale pe PC, 0% CPU extra pe Raspberry Pi):**
    - **WEFAX (HF Weather FAX):** 120 / 60 LPM, IOC 576, auto-fazare pe bara neagră + reglaj manual de fază și *slant* (±300 ppm), export PNG în `recordings/` și preseturi directe pentru **DDH47 Hamburg** (`3855 / 7880 / 13882.5 kHz`, cu offset automat `-1.9 kHz` în USB).
    - **SSTV (Color RGB live):** detecție automată de antet **VIS** + pornire manuală pentru **Martin M1/M2**, **Scottie S1/S2**, **Robot 36** și **PD120**, export PNG și preseturi `14.230 USB`, `7.171 LSB`, `3.730 LSB`.
    - **RTTY (Baudot ITA2):** `45.45 / 170 Hz` (HAM), `50 / 450 Hz` (**DDH47 Meteo** `4583 / 7646 / 10100.8 kHz`), `50 / 850 Hz`, ton central ajustabil și inversare polaritate (`REV`).
    - **NAVTEX / SITOR-B:** `100 baud / 170 Hz`, codificare **CCIR-476** (4-din-7) cu corecție de erori **FEC** (interleaving DX/RX + sincronizare și la mijlocul mesajului) și preseturi `518 kHz` / `490 kHz`.
    - **PSK31 / PSK63:** DBPSK cu **Auto-Pitch AFC** (400–2500 Hz) + blocare fină de purtătoare, recuperare de ceas *Early-Late*, squelch de coerență de fază și tabel complet Varicode G3PLX.
    - Selectarea unui preset schimbă automat profilul potrivit de pe Raspberry Pi, setează modul USB/LSB, passband-ul optim, dezactivează squelch-ul și aplică bypass automat pe Auto-Notch.
  - **Decodor FT8 / FT4 / WSPR / JT65 / JT9 (prin WSJT-X 2.7 de pe Raspberry Pi):** tabel tip WSJT-X cu oră UTC, SNR dB, DT, frecvență, mesaj, locator + distanță calculată automat în km, țară, evidențiere verde pentru `CQ`, filtru *CQ only*, bară de ciclu UTC și butoane rapide de bandă (`80m / 40m / 30m / 20m / 15m / 10m`).
  - **Buton `Map`:** deschide direct harta receptorului (`<adresa server>/map`) în browser.

## Pornire rapidă & Instalare

- **Cu installer Windows:** rulează **`OpenWebRX-GUI-Setup.exe`** (instalează aplicația în `%LOCALAPPDATA%\Programs\OpenWebRX-GUI`, creează scurtături în Start Menu / Desktop și include dezinstalare din Windows).
- **Portabil (nearhivat):** dublu-click pe **`OpenWebRX-GUI.exe`** (păstrează folderul **`_internal/`** lângă executabil pentru pornire instantă). Setările (`config.json`) și înregistrările (`recordings/`) se salvează automat lângă executabil.

## Rulare și compilare din surse

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Pentru compilarea executabilului (`--onedir`) și a installer-ului Windows (necesită `pyinstaller` și [NSIS](https://nsis.sourceforge.io/)):

```powershell
.\.venv\Scripts\pip.exe install pyinstaller
.\.venv\Scripts\pyinstaller.exe --noconfirm --clean OpenWebRX-GUI.spec
makensis installer\OpenWebRX-GUI.nsi
```

## Scurtături de tastatură
- `←` / `→` — acord jos / sus cu un pas
- `Shift + ←` / `Shift + →` — mută frecvența centrală (*side-stepping* ±25%)
- `M` — Mute / Unmute
- `A` — Auto-Level waterfall
- **Rotița mouse-ului** pe waterfall — Acord jos / sus cu pasul selectat
- **Ctrl + Rotița mouse-ului** *(sau **Shift + Rotița**)* pe waterfall — Zoom in / out
- **Click stânga + drag** pe waterfall — Pan (mută zona mărită); click stânga simplu acordă pe frecvența apăsată
