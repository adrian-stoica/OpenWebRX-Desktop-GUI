#!/usr/bin/env bash
set -euo pipefail

# EiBi Hourly Bookmarks Updater Uninstaller
# Run with: sudo bash uninstall.sh

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERR] Please run as root: sudo bash uninstall.sh" >&2
  exit 1
fi

echo "[1/3] Stopping and removing hourly schedule..."
if command -v systemctl >/dev/null 2>&1 && [[ -d "/run/systemd/system" ]]; then
  systemctl disable --now eibi-bookmarks-updater.timer 2>/dev/null || true
  rm -f /etc/systemd/system/eibi-bookmarks-updater.timer /etc/systemd/system/eibi-bookmarks-updater.service
  systemctl daemon-reload
fi
rm -f /etc/cron.d/eibi-bookmarks-updater

echo "[2/3] Removing installed binary and cache..."
rm -f /usr/local/bin/eibi-bookmarks-updater
rm -rf /var/cache/eibi-bookmarks-updater

echo "[3/3] Cleaning up generated EiBi bookmarks (preserving custom bookmarks)..."
rm -f /etc/openwebrx/bookmarks.d/eibi_hourly.json

if [[ -f "/var/lib/openwebrx/bookmarks.json" && -s "/var/lib/openwebrx/bookmarks.json" ]]; then
  python3 - <<'PY'
import json
from pathlib import Path
p = Path("/var/lib/openwebrx/bookmarks.json")
try:
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        kept = [b for b in data if not (isinstance(b, dict) and "[EiBi]" in str(b.get("description", "")))]
        if len(kept) != len(data):
            p.write_text(json.dumps(kept, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Removed {len(data) - len(kept)} [EiBi] entries from {p} (kept {len(kept)} custom).")
except Exception as exc:
    print(f"Skipped {p}: {exc}")
PY
fi

echo "[OK] Uninstalled. Config left at /etc/eibi-bookmarks-updater.conf (delete manually if desired)."
