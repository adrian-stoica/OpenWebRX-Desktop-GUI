#!/usr/bin/env python3
"""Hourly EiBi Active Bookmarks Updater for OpenWebRX / OpenWebRX+.

Downloads the current seasonal EiBi shortwave schedule CSV (cached locally for
24h), filters ONLY stations scheduled to broadcast during the current UTC hour,
and updates OpenWebRX bookmarks atomically — removing stations that are off-air
while preserving any manual/custom bookmarks.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Optional
import urllib.error
import urllib.request

try:
    import grp
    import pwd
except ImportError:  # Windows local testing fallback
    grp = None  # type: ignore[assignment]
    pwd = None  # type: ignore[assignment]

DEFAULT_CONFIG_PATH = "/etc/eibi-bookmarks-updater.conf"
DEFAULT_CACHE_DIR = "/var/cache/eibi-bookmarks-updater"
EIBI_TAG = "[EiBi]"
USER_AGENT = "EiBi-Bookmarks-Updater/1.0 (OpenWebRX)"

# Standard EiBi day-of-week abbreviations (0=Mon .. 6=Sun)
DAY_ABBR: dict[str, int] = {
    "Mo": 0, "Tu": 1, "We": 2, "Th": 3, "Fr": 4, "Sa": 5, "Su": 6,
}

# EiBi month abbreviations for seasonal start/stop dates (e.g. 27Oct, 29Mar)
MONTH_ABBR: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Common EiBi numeric/special day patterns
SPECIAL_DAYS: dict[str, set[int]] = {
    "": {0, 1, 2, 3, 4, 5, 6},
    "1-7": {0, 1, 2, 3, 4, 5, 6},
    "daily": {0, 1, 2, 3, 4, 5, 6},
    "irr": {0, 1, 2, 3, 4, 5, 6},
    "USB": {0, 1, 2, 3, 4, 5, 6},
    "LSB": {0, 1, 2, 3, 4, 5, 6},
    "CW": {0, 1, 2, 3, 4, 5, 6},
    "AM": {0, 1, 2, 3, 4, 5, 6},
    "DRM": {0, 1, 2, 3, 4, 5, 6},
}

DAY_SPAN_RE = re.compile(r"(Mo|Tu|We|Th|Fr|Sa|Su)-(Mo|Tu|We|Th|Fr|Sa|Su)")
NUM_SPAN_RE = re.compile(r"([1-7])-([1-7])")
TIME_RE = re.compile(r"^(\d{4})-(\d{4})$")
DATE_DDMM_RE = re.compile(r"^(\d{2})(\d{2})$")
DATE_DDMON_RE = re.compile(r"^(\d{1,2})([A-Za-z]{3})$")


def load_kv_config(path: str) -> dict[str, str]:
    """Read simple KEY=VALUE config file (shell-compatible)."""
    cfg: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return cfg
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
            v = v[1:-1]
        cfg[k] = v
    return cfg


def candidate_eibi_urls(now_utc: datetime, custom_url: str = "") -> list[str]:
    """Return ordered list of EiBi seasonal CSV URLs to try (handles A/B transitions)."""
    if custom_url:
        return [custom_url]
    y = now_utc.year
    m = now_utc.month
    # EiBi Summer (A) = late March..late October, Winter (B) = late October..late March
    if 4 <= m <= 10:
        seasons = [f"a{y % 100:02d}", f"b{(y - 1) % 100:02d}", f"b{y % 100:02d}"]
    elif m >= 11:
        seasons = [f"b{y % 100:02d}", f"a{y % 100:02d}"]
    else:  # Jan..Mar
        seasons = [f"b{(y - 1) % 100:02d}", f"a{y % 100:02d}", f"a{(y - 1) % 100:02d}"]
    return [f"http://www.eibispace.de/dx/sked-{s}.csv" for s in seasons]


def fetch_eibi_csv(
    cache_dir: Path,
    now_utc: datetime,
    max_age_hours: float = 24.0,
    force_download: bool = False,
    custom_url: str = "",
) -> Path:
    """Return path to cached EiBi CSV, downloading fresh copy when stale or missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "eibi_schedule.csv"

    if not force_download and cache_file.is_file():
        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
        if age_hours < max_age_hours and cache_file.stat().st_size > 10_000:
            logging.info("Using cached EiBi CSV (%s, %.1fh old)", cache_file, age_hours)
            return cache_file

    urls = candidate_eibi_urls(now_utc, custom_url)
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            logging.info("Downloading EiBi schedule: %s", url)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) < 10_000 or b";" not in data[:400]:
                raise ValueError(f"Unexpected response size/format from {url} ({len(data)} bytes)")
            tmp = cache_dir / ".eibi_schedule.csv.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, cache_file)
            logging.info("Saved EiBi CSV (%d bytes) from %s", len(data), url)
            return cache_file
        except Exception as exc:
            logging.warning("Failed to fetch %s: %s", url, exc)
            last_err = exc

    if cache_file.is_file() and cache_file.stat().st_size > 10_000:
        logging.warning("Download failed; falling back to existing cache %s", cache_file)
        return cache_file
    raise RuntimeError(f"Could not download EiBi CSV from any URL: {last_err}")


def parse_days(days_str: str) -> set[int]:
    """Parse EiBi Days field into set of Python weekdays (0=Mon .. 6=Sun)."""
    s = days_str.strip()
    if s in SPECIAL_DAYS:
        return set(SPECIAL_DAYS[s])

    # Ignore monthly/ordinal prefixes like "1.Mo" -> extract "Mo"
    result: set[int] = set()

    # 1. Word day spans (e.g. Mo-Fr, Sa-Mo)
    def _consume_word_span(m: re.Match[str]) -> str:
        d1 = DAY_ABBR[m.group(1)]
        d2 = DAY_ABBR[m.group(2)]
        cur = d1
        while True:
            result.add(cur)
            if cur == d2:
                break
            cur = (cur + 1) % 7
        return ""

    rem = DAY_SPAN_RE.sub(_consume_word_span, s)

    # 2. Individual word days (e.g. Mo,We,Fr or SaSu)
    for abbr, idx in DAY_ABBR.items():
        if abbr in rem:
            result.add(idx)
            rem = rem.replace(abbr, "")

    # 3. Numeric day spans (1=Mon .. 7=Sun, e.g. 1-5)
    def _consume_num_span(m: re.Match[str]) -> str:
        d1 = int(m.group(1)) - 1
        d2 = int(m.group(2)) - 1
        cur = d1
        while True:
            result.add(cur)
            if cur == d2:
                break
            cur = (cur + 1) % 7
        return ""

    rem = NUM_SPAN_RE.sub(_consume_num_span, rem)

    # 4. Individual digits (e.g. 135, 246, 67)
    for ch in rem:
        if "1" <= ch <= "7":
            result.add(int(ch) - 1)

    # Unrecognized non-day note (e.g. Ramadan/holiday tag): treat as active to avoid false drops
    return result if result else {0, 1, 2, 3, 4, 5, 6}


def parse_eibi_date(raw: str, now_utc: datetime) -> Optional[int]:
    """Parse EiBi Start/Stop date into YYYYMMDD integer, or None if unbounded."""
    s = re.sub(r"\[.*?\]", "", raw).strip()
    if not s:
        return None
    m = DATE_DDMM_RE.match(s)
    if m:
        day, month = int(m.group(1)), int(m.group(2))
    else:
        m2 = DATE_DDMON_RE.match(s)
        if not m2:
            return None
        day = int(m2.group(1))
        month = MONTH_ABBR.get(m2.group(2).lower(), 0)
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    year = now_utc.year
    if now_utc.month >= 11 and month < now_utc.month:
        year += 1
    elif now_utc.month <= 3 and month > now_utc.month:
        year -= 1
    return year * 10000 + month * 100 + day


def guess_modulation(freq_hz: int, name: str, lang: str, days: str, default_am: str) -> str:
    """Map EiBi station metadata to OpenWebRX modulation identifier."""
    nl = name.lower()
    ll = lang.strip().upper()
    dl = days.strip().upper()

    if ll == "-CW":
        return "cw"
    if ll == "-HF" or "hfdl" in nl:
        return "usb"
    if ll == "-TY" or "rtty" in nl:
        return "usb"
    if dl == "USB" or " usb" in nl or "volmet" in nl or "ldoc" in nl or "fax" in nl or "fsk" in nl:
        return "usb"
    if dl == "LSB" or " lsb" in nl:
        return "lsb"
    if "drm" in nl or "digital" in nl:
        return "drm"
    return default_am


def to_minutes(hhmm: int) -> int:
    return (hhmm // 100) * 60 + (hhmm % 100)


def is_active_in_window(
    time1: int,
    time2: int,
    days_set: set[int],
    date1: Optional[int],
    date2: Optional[int],
    now_utc: datetime,
    window_minutes: int,
) -> tuple[bool, int]:
    """Return (is_active, duration_minutes) for the UTC window starting at now_utc."""
    today_ymd = now_utc.year * 10000 + now_utc.month * 100 + now_utc.day
    if date1 is not None and date1 > today_ymd:
        return False, 0
    if date2 is not None and date2 < today_ymd:
        return False, 0

    w_start = now_utc.hour * 60 + now_utc.minute
    w_end = w_start + max(1, window_minutes)
    today_wd = now_utc.weekday()
    yest_wd = (today_wd - 1) % 7

    m1 = to_minutes(time1)
    m2 = to_minutes(time2)

    if m1 == 0 and m2 == 1440:
        return (today_wd in days_set), 1440

    if m2 > m1:
        # Normal same-day broadcast [m1, m2)
        if today_wd in days_set and m1 < w_end and m2 > w_start:
            return True, m2 - m1
        return False, 0

    # Midnight-wrapping broadcast (e.g. 2200-0200):
    # Evening segment [m1, 1440) belongs to today_wd;
    # Morning segment [0, m2) belongs to broadcasts started on yest_wd.
    dur = (1440 - m1) + m2
    if today_wd in days_set and m1 < w_end and 1440 > w_start:
        return True, dur
    if yest_wd in days_set and 0 < w_end and m2 > w_start:
        return True, dur
    return False, 0


def parse_and_filter_eibi(
    csv_path: Path,
    now_utc: datetime,
    window_minutes: int = 60,
    min_khz: float = 100.0,
    max_khz: float = 30000.0,
    default_am: str = "am",
    allowed_targets: Optional[set[str]] = None,
    preferred_targets: Optional[list[str]] = None,
    include_time_in_name: bool = False,
) -> list[dict[str, Any]]:
    """Parse EiBi CSV and return deduplicated OpenWebRX bookmarks active in this UTC window."""
    pref_rank: dict[str, int] = {}
    if preferred_targets:
        for i, tgt in enumerate(preferred_targets):
            pref_rank[tgt.strip().lower()] = i

    # Best entry per frequency (Hz): (score_tuple, bookmark_dict)
    by_freq: dict[int, tuple[tuple[int, int, int], dict[str, Any]]] = {}

    raw_bytes = csv_path.read_bytes()
    text = raw_bytes.decode("cp1252", errors="replace")

    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line_no == 1 and line.lower().startswith("khz"):
            continue
        cols = line.split(";")
        if len(cols) < 8:
            continue

        try:
            freq_khz = float(cols[0].strip())
        except ValueError:
            continue
        if freq_khz < min_khz or freq_khz > max_khz:
            continue

        tm = TIME_RE.match(cols[1].strip())
        if not tm:
            continue
        time1, time2 = int(tm.group(1)), int(tm.group(2))

        days_raw = cols[2].strip()
        itu = cols[3].strip()
        station = cols[4].strip()
        lang = cols[5].strip()
        target = cols[6].strip()
        remarks = cols[7].strip() if len(cols) > 7 else ""
        date1_raw = cols[9].strip() if len(cols) > 9 else ""
        date2_raw = cols[10].strip() if len(cols) > 10 else ""

        if not station:
            continue

        if allowed_targets:
            tgt_l = target.lower()
            if tgt_l not in allowed_targets:
                continue

        days_set = parse_days(days_raw)
        date1 = parse_eibi_date(date1_raw, now_utc)
        date2 = parse_eibi_date(date2_raw, now_utc)

        active, duration = is_active_in_window(
            time1, time2, days_set, date1, date2, now_utc, window_minutes
        )
        if not active:
            continue

        freq_hz = int(round(freq_khz * 1000.0))
        mod = guess_modulation(freq_hz, station, lang, days_raw, default_am)
        slot_str = f"{time1:04d}-{time2:04d} UTC"

        bm_name = f"{station} ({time1:04d}-{time2:04d})" if include_time_in_name else station

        desc_parts = [EIBI_TAG, slot_str]
        if lang and not lang.startswith("-"):
            desc_parts.append(f"Lang: {lang}")
        if target:
            desc_parts.append(f"Target: {target}")
        if itu:
            src_lbl = f"{itu}/{remarks}" if remarks else itu
            desc_parts.append(f"From: {src_lbl}")
        description = " | ".join(desc_parts)

        bm = {
            "name": bm_name,
            "frequency": freq_hz,
            "modulation": mod,
            "description": description,
        }

        # Tie-breaker when multiple broadcasters share the exact same frequency in this hour:
        # 1) Preferred target region (lower rank is better)
        # 2) Broadcast stations (AM/SAM/DRM) over utility markers
        # 3) Longer active broadcast window
        tgt_rank = pref_rank.get(target.lower(), 999)
        is_util = 1 if lang.startswith("-") else 0
        score = (tgt_rank, is_util, -duration)

        prev = by_freq.get(freq_hz)
        if prev is None or score < prev[0]:
            by_freq[freq_hz] = (score, bm)

    result = [item[1] for _, item in sorted(by_freq.items(), key=lambda kv: kv[0])]
    return result


def is_eibi_bookmark(bm: Any) -> bool:
    if not isinstance(bm, dict):
        return False
    desc = str(bm.get("description", ""))
    return EIBI_TAG in desc


def atomic_write_bookmarks(
    target_path: Path,
    eibi_bookmarks: list[dict[str, Any]],
    preserve_custom: bool = True,
    owner_user: str = "openwebrx",
) -> tuple[int, int, int]:
    """Write updated bookmarks atomically. Returns (kept_custom, removed_old_eibi, written_eibi)."""
    custom_bookmarks: list[dict[str, Any]] = []
    removed_eibi = 0

    if preserve_custom and target_path.is_file() and target_path.stat().st_size > 0:
        try:
            existing = json.loads(target_path.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                for item in existing:
                    if is_eibi_bookmark(item):
                        removed_eibi += 1
                    else:
                        custom_bookmarks.append(item)
        except Exception as exc:
            logging.warning("Could not parse existing %s (%s); starting fresh.", target_path, exc)

    # Put EiBi entries first so custom user bookmarks override them on identical frequencies
    combined = eibi_bookmarks + custom_bookmarks

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".eibi_bm_", suffix=".json", dir=str(target_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(combined, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.chmod(tmp_name, 0o644)
        # Match openwebrx ownership if running as root and user exists
        if hasattr(os, "geteuid") and os.geteuid() == 0 and owner_user and pwd and grp:
            try:
                uid = pwd.getpwnam(owner_user).pw_uid
                gid = grp.getgrnam(owner_user).gr_gid
                os.chown(tmp_name, uid, gid)
            except KeyError:
                pass
        os.replace(tmp_name, target_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    return len(custom_bookmarks), removed_eibi, len(eibi_bookmarks)


def detect_default_target() -> tuple[str, bool]:
    """Auto-detect OpenWebRX+ bookmarks.d vs stock OpenWebRX bookmarks.json."""
    bmd = Path("/etc/openwebrx/bookmarks.d")
    if bmd.is_dir():
        return str(bmd / "eibi_hourly.json"), False
    return "/var/lib/openwebrx/bookmarks.json", True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Update OpenWebRX / OpenWebRX+ bookmarks hourly with currently active EiBi stations."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Config file path")
    parser.add_argument("--target", default="", help="Override target bookmarks JSON file")
    parser.add_argument("--cache-dir", default="", help="Override EiBi CSV cache directory")
    parser.add_argument("--min-khz", type=float, default=None, help="Minimum frequency in kHz")
    parser.add_argument("--max-khz", type=float, default=None, help="Maximum frequency in kHz")
    parser.add_argument("--window-minutes", type=int, default=None, help="Active window length in minutes (default: 60)")
    parser.add_argument("--utc-hour", type=int, default=None, help="Simulate a specific UTC hour (0-23) for testing")
    parser.add_argument("--force-download", action="store_true", help="Force fresh download of EiBi CSV")
    parser.add_argument("--dry-run", action="store_true", help="Parse and print summary without modifying bookmarks")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    cfg = load_kv_config(args.config)

    auto_target, auto_preserve = detect_default_target()
    target_str = args.target or cfg.get("TARGET_FILE", "") or auto_target
    target_path = Path(target_str)

    # Preserve manual bookmarks automatically when writing to /var/lib/openwebrx/bookmarks.json
    preserve_cfg = cfg.get("PRESERVE_CUSTOM", "").lower()
    if preserve_cfg in ("1", "true", "yes"):
        preserve_custom = True
    elif preserve_cfg in ("0", "false", "no"):
        preserve_custom = False
    else:
        preserve_custom = auto_preserve or (target_path.name == "bookmarks.json")

    cache_dir = Path(args.cache_dir or cfg.get("CACHE_DIR", DEFAULT_CACHE_DIR))
    cache_age = float(cfg.get("CACHE_MAX_AGE_HOURS", "24"))
    min_khz = args.min_khz if args.min_khz is not None else float(cfg.get("MIN_KHZ", "100"))
    max_khz = args.max_khz if args.max_khz is not None else float(cfg.get("MAX_KHZ", "30000"))
    window_min = args.window_minutes if args.window_minutes is not None else int(cfg.get("WINDOW_MINUTES", "60"))
    default_am = cfg.get("DEFAULT_AM_MOD", "am").strip().lower() or "am"
    custom_url = cfg.get("EIBI_URL", "").strip()
    owner_user = cfg.get("OWNER_USER", "openwebrx").strip()
    include_time = cfg.get("INCLUDE_TIME_IN_NAME", "false").strip().lower() in ("1", "true", "yes")

    raw_allowed = cfg.get("TARGET_REGIONS", "").strip()
    allowed_targets = {t.strip().lower() for t in raw_allowed.split(",") if t.strip()} if raw_allowed else None

    raw_pref = cfg.get("PREFERRED_TARGETS", "Eu,EEu,SEu,CEu,WEu,NEu,All,ME,NAf").strip()
    preferred_targets = [t.strip() for t in raw_pref.split(",") if t.strip()] if raw_pref else None

    now_utc = datetime.now(timezone.utc)
    if args.utc_hour is not None:
        now_utc = now_utc.replace(hour=max(0, min(23, args.utc_hour)), minute=0, second=0, microsecond=0)
    else:
        # Align to current UTC hour start when window is 60 min (e.g. 16:00..17:00 UTC)
        if window_min >= 60:
            now_utc = now_utc.replace(minute=0, second=0, microsecond=0)

    end_utc = now_utc + timedelta(minutes=window_min)
    logging.info(
        "Updating EiBi bookmarks for %s - %s UTC (%s)",
        now_utc.strftime("%Y-%m-%d %H:%M"),
        end_utc.strftime("%H:%M"),
        now_utc.strftime("%a"),
    )

    csv_path = fetch_eibi_csv(
        cache_dir=cache_dir,
        now_utc=now_utc,
        max_age_hours=cache_age,
        force_download=args.force_download,
        custom_url=custom_url,
    )

    bookmarks = parse_and_filter_eibi(
        csv_path=csv_path,
        now_utc=now_utc,
        window_minutes=window_min,
        min_khz=min_khz,
        max_khz=max_khz,
        default_am=default_am,
        allowed_targets=allowed_targets,
        preferred_targets=preferred_targets,
        include_time_in_name=include_time,
    )

    if args.dry_run:
        logging.info("[DRY-RUN] Found %d active EiBi bookmarks for %s", len(bookmarks), target_path)
        for bm in bookmarks[:15]:
            logging.info("  %8.1f kHz  %-4s  %s  (%s)", bm["frequency"] / 1000.0, bm["modulation"], bm["name"], bm["description"])
        return 0

    kept_custom, removed_old, written_eibi = atomic_write_bookmarks(
        target_path=target_path,
        eibi_bookmarks=bookmarks,
        preserve_custom=preserve_custom,
        owner_user=owner_user,
    )
    logging.info(
        "Updated %s: %d active EiBi stations written (replaced %d old EiBi, preserved %d custom).",
        target_path,
        written_eibi,
        removed_old,
        kept_custom,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        logging.error("Fatal error: %s", exc)
        raise SystemExit(1)
