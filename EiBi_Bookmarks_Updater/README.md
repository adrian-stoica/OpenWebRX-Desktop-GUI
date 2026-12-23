# EiBi Bookmarks Updater (for OpenWebRX / OpenWebRX+)

Standalone hourly updater for Linux / Raspberry Pi OpenWebRX servers. Downloads the seasonal [EiBi](http://www.eibispace.de/) shortwave schedule (cached locally for 24h) and refreshes bookmarks every UTC hour so only stations actively broadcasting in the current hour are shown.

- **Zero dependencies:** Python 3 standard library only.
- **No server restarts on hourly updates:** OpenWebRX / OpenWebRX+ detects file modification time (`mtime`) and reloads bookmarks automatically.
- **Preserves custom bookmarks:** On OpenWebRX+, writes to a dedicated `/etc/openwebrx/bookmarks.d/eibi_hourly.json`. On stock OpenWebRX, writes to `/var/lib/openwebrx/bookmarks.json` while keeping all non-`[EiBi]` user bookmarks untouched.
- **Accurate UTC filtering:** handles midnight-wrapping schedules (e.g. `2200-0200`), weekday spans (`Mo-Fr`, `Sa,Su`, `1-5`, `135`), seasonal date bounds, and frequency deduplication with preferred target regions.

## Install on Server (Raspberry Pi / Linux)

Copy this folder to your server and run:

```bash
cd EiBi_Bookmarks_Updater
sudo bash install.sh
```

## Configuration

Edit `/etc/eibi-bookmarks-updater.conf` to customize:

- `TARGET_REGIONS` — optional filter (e.g. `Eu,EEu,SEu,CEu,WEu,NEu,ME,NAf,All`), or empty for all regions
- `PREFERRED_TARGETS` — tie-breaking priority when multiple stations share a frequency
- `MIN_KHZ` / `MAX_KHZ` — frequency span (default `100`–`30000` kHz)
- `DEFAULT_AM_MOD` — `am` or `sam`
- `INCLUDE_TIME_IN_NAME` — `true` to append `(HHMM-HHMM)` to bookmark labels

## Useful Commands

```bash
# Preview active stations without writing
sudo eibi-bookmarks-updater --dry-run

# Simulate a specific UTC hour (e.g. 20:00 UTC)
sudo eibi-bookmarks-updater --utc-hour 20 --dry-run

# Force immediate update & fresh CSV download
sudo eibi-bookmarks-updater --force-download

# Check hourly timer and logs
systemctl list-timers eibi-bookmarks-updater.timer
journalctl -u eibi-bookmarks-updater.service -n 20
```

## Uninstall

```bash
sudo bash uninstall.sh
```
