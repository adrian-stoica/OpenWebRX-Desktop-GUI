#!/usr/bin/env bash
set -euo pipefail

# EiBi Hourly Bookmarks Updater Installer for OpenWebRX / OpenWebRX+
# Run with: sudo bash install.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_PATH="/usr/local/bin/eibi-bookmarks-updater"
CONF_PATH="/etc/eibi-bookmarks-updater.conf"
CACHE_DIR="/var/cache/eibi-bookmarks-updater"
SERVICE_PATH="/etc/systemd/system/eibi-bookmarks-updater.service"
TIMER_PATH="/etc/systemd/system/eibi-bookmarks-updater.timer"
CRON_PATH="/etc/cron.d/eibi-bookmarks-updater"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERR] Please run as root: sudo bash install.sh" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERR] python3 is required but was not found on PATH." >&2
  exit 1
fi

echo "[1/5] Installing eibi-bookmarks-updater to ${BIN_PATH}..."
install -m 0755 "${SCRIPT_DIR}/eibi_bookmarks_updater.py" "${BIN_PATH}"
mkdir -p "${CACHE_DIR}"

if [[ ! -f "${CONF_PATH}" ]]; then
  echo "[2/5] Installing default config to ${CONF_PATH}..."
  install -m 0644 "${SCRIPT_DIR}/eibi-bookmarks-updater.conf" "${CONF_PATH}"
else
  echo "[2/5] Keeping existing config at ${CONF_PATH}"
fi

# Detect whether OpenWebRX+ bookmarks.d exists so we know if a one-time reload is needed
NEW_BMD_FILE=0
if [[ -d "/etc/openwebrx/bookmarks.d" && ! -f "/etc/openwebrx/bookmarks.d/eibi_hourly.json" ]]; then
  NEW_BMD_FILE=1
fi

echo "[3/5] Running initial EiBi bookmark sync..."
"${BIN_PATH}" --config "${CONF_PATH}" --force-download

echo "[4/5] Scheduling hourly updates..."
if command -v systemctl >/dev/null 2>&1 && [[ -d "/run/systemd/system" ]]; then
  cat > "${SERVICE_PATH}" <<'EOF'
[Unit]
Description=Update OpenWebRX bookmarks with currently active EiBi stations
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/bin/eibi-bookmarks-updater --config /etc/eibi-bookmarks-updater.conf
Nice=10
IOSchedulingClass=idle
EOF

  cat > "${TIMER_PATH}" <<'EOF'
[Unit]
Description=Run EiBi Hourly Bookmarks Updater every hour at HH:00:05 UTC

[Timer]
OnCalendar=*-*-* *:00:05
Persistent=true
AccuracySec=10s

[Install]
WantedBy=timers.target
EOF

  systemctl daemon-reload
  systemctl enable --now eibi-bookmarks-updater.timer
  echo "      Enabled systemd timer: eibi-bookmarks-updater.timer"
else
  cat > "${CRON_PATH}" <<'EOF'
SHELL=/bin/sh
PATH=/usr/local/sbin:/usr/local/bin:/sbin:/bin:/usr/sbin:/usr/bin
0 * * * * root /usr/local/bin/eibi-bookmarks-updater --config /etc/eibi-bookmarks-updater.conf >/dev/null 2>&1
EOF
  chmod 0644 "${CRON_PATH}"
  echo "      Installed hourly cron job: ${CRON_PATH}"
fi

echo "[5/5] Finalizing OpenWebRX integration..."
if [[ "${NEW_BMD_FILE}" -eq 1 ]] && command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet openwebrx; then
  echo "      Restarting openwebrx once so it registers /etc/openwebrx/bookmarks.d/eibi_hourly.json..."
  systemctl restart openwebrx
fi

# Helpful note if OpenWebRX+ built-in eibi_bookmarks_range is also active
if [[ -f "/var/lib/openwebrx/settings.json" ]]; then
  if python3 -c 'import json; d=json.load(open("/var/lib/openwebrx/settings.json")); exit(0 if int(d.get("eibi_bookmarks_range", 0)) > 0 else 1)' 2>/dev/null; then
    echo ""
    echo "[NOTE] OpenWebRX+ built-in 'eibi_bookmarks_range' is currently > 0 in /var/lib/openwebrx/settings.json."
    echo "       To avoid duplicate EiBi bookmarks, you can set 'EiBi bookmarks range' to 0 in OpenWebRX+ Web Settings."
  fi
fi

echo ""
echo "[OK] EiBi Bookmarks Updater installed successfully!"
echo "     Config : ${CONF_PATH}"
echo "     Test   : sudo ${BIN_PATH} --dry-run"
echo "     Timer  : systemctl list-timers eibi-bookmarks-updater.timer"
echo "     Logs   : journalctl -u eibi-bookmarks-updater.service -n 20"
