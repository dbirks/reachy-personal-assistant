#!/usr/bin/env python3
"""Read-only Reachy Mini hardware & audio diagnostic probe.

Stdlib-only so it runs before bot/.venv exists. Strictly read-only:
never writes to serial ports, never starts/stops daemons, never moves motors.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REACHY_AUDIO_RE = re.compile(r"reachy", re.IGNORECASE)
RATE_RE = re.compile(r"(\d+)\s*Hz")
CHANNELS_RE = re.compile(r"(\d+)\s*ch")
DAEMON_URLS = [
    "http://127.0.0.1:8000/api/daemon/status",
    "http://127.0.0.1:8080/api/daemon/status",
]


def parse_pactl_short(text: str) -> list[dict]:
    """Parse `pactl list short sinks|sources` tab-separated output.

    Handles both 4-column (index name spec state) and 5-column
    (index name driver spec state) layouts defensively.
    """
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        entry: dict = {}
        try:
            entry["index"] = int(fields[0])
        except ValueError:
            continue
        entry["name"] = fields[1]
        entry["state"] = fields[-1]
        spec_field = next((f for f in fields if "Hz" in f), "")
        rate = RATE_RE.search(spec_field)
        chans = CHANNELS_RE.search(spec_field)
        entry["sample_rate"] = int(rate.group(1)) if rate else None
        entry["channels"] = int(chans.group(1)) if chans else None
        entry["spec"] = spec_field or None
        entry["is_reachy"] = bool(REACHY_AUDIO_RE.search(entry["name"]))
        entries.append(entry)
    return entries


def read_sysfs_ids(interface_path: Path) -> dict | None:
    """Read USB vendor/product ids for a serial device's sysfs path.

    /sys/class/tty/ttyACM0/device may point at a USB *interface* directory;
    the ids live on the parent *device* directory. Checks both.
    """
    for candidate in (interface_path, interface_path.parent):
        vid_f = candidate / "idVendor"
        pid_f = candidate / "idProduct"
        if vid_f.exists() and pid_f.exists():
            try:
                return {
                    "id_vendor": vid_f.read_text().strip(),
                    "id_product": pid_f.read_text().strip(),
                    "product": (candidate / "product").read_text().strip()
                    if (candidate / "product").exists()
                    else None,
                }
            except OSError:
                return None
    return None


def collect_serial_ports(dev_root: str = "/dev", sys_root: str = "/sys") -> list[dict]:
    ports = []
    pattern = os.path.join(dev_root, "tty*")
    for dev in sorted(glob.glob(pattern)):
        base = os.path.basename(dev)
        if not (base.startswith("ttyACM") or base.startswith("ttyUSB")):
            continue
        r_ok = os.access(dev, os.R_OK)
        w_ok = os.access(dev, os.W_OK)
        ids = None
        sysfs_dev = Path(sys_root) / "class" / "tty" / base / "device"
        try:
            if sysfs_dev.exists():
                ids = read_sysfs_ids(sysfs_dev.resolve())
        except OSError:
            ids = None
        ports.append({"path": dev, "readable": r_ok, "writable": w_ok, **({"usb": ids} if ids else {})})
    return ports


def collect_video_devices(dev_root: str = "/dev", sys_root: str = "/sys") -> list[dict]:
    devices = []
    v4l_dir = Path(sys_root) / "class" / "video4linux"
    for name_f in sorted(v4l_dir.glob("video*/name")):
        dev_name = name_f.parent.name  # e.g. video2
        dev_path = os.path.join(dev_root, dev_name)
        try:
            label = name_f.read_text().strip()
        except OSError:
            label = None
        devices.append({
            "path": dev_path,
            "exists": os.path.exists(dev_path),
            "readable": os.access(dev_path, os.R_OK) if os.path.exists(dev_path) else False,
            "writable": os.access(dev_path, os.W_OK) if os.path.exists(dev_path) else False,
            "name": label,
            "is_reachy": bool(REACHY_AUDIO_RE.search(label or "")),
        })
    return devices


def check_daemon(urls: list[str] | None = None, timeout: float = 1.0) -> dict:
    """Read-only probe of local Reachy daemon endpoints. Never raises."""
    results = []
    for url in (urls or DAEMON_URLS):
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read(4096).decode("utf-8", "replace")
                results.append({"url": url, "reachable": True, "status": resp.status, "body_preview": body[:200]})
        except Exception as exc:  # noqa: BLE001 - probe must never fail
            results.append({"url": url, "reachable": False, "error": type(exc).__name__})
    any_up = any(r["reachable"] for r in results)
    return {"daemon_running": any_up, "endpoints": results}


def check_groups() -> dict:
    """Report current group memberships relevant to serial/video access."""
    wanted = {"uucp", "dialout", "video", "audio"}
    groups = set()
    try:
        out = subprocess.run(["id", "-Gn"], capture_output=True, text=True, timeout=5)
        groups = set(out.stdout.split())
    except (OSError, subprocess.TimeoutExpired):
        pass
    missing = sorted(wanted - groups)
    return {"groups": sorted(groups), "missing_relevant": missing}


def build_report(dev_root: str = "/dev", sys_root: str = "/sys",
                 pactl_sinks: str = "", pactl_sources: str = "",
                 daemon: dict | None = None, groups: dict | None = None) -> dict:
    sinks = parse_pactl_short(pactl_sinks)
    sources = parse_pactl_short(pactl_sources)
    report = {
        "serial_ports": collect_serial_ports(dev_root, sys_root),
        "video_devices": collect_video_devices(dev_root, sys_root),
        "audio": {
            "sinks": sinks,
            "sources": sources,
            "reachy_sinks": [s for s in sinks if s["is_reachy"]],
            "reachy_sources": [s for s in sources if s["is_reachy"]],
        },
        "daemon": daemon if daemon is not None else check_daemon(),
        "groups": groups if groups is not None else check_groups(),
    }
    return report


def _run_pactl(kind: str) -> str:
    if shutil.which("pactl") is None:
        return ""
    try:
        out = subprocess.run(["pactl", "list", "short", kind],
                             capture_output=True, text=True, timeout=5)
        return out.stdout if out.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def format_summary(report: dict) -> str:
    lines = ["Reachy Mini hardware probe (read-only)", "=" * 40]
    for p in report["serial_ports"]:
        usb = p.get("usb") or {}
        lines.append(f"serial: {p['path']} r={p['readable']} w={p['writable']} "
                     f"vid={usb.get('id_vendor', '?')} pid={usb.get('id_product', '?')} "
                     f"product={usb.get('product', '?')}")
    if not report["serial_ports"]:
        lines.append("serial: none found")
    for v in report["video_devices"]:
        tag = " <- Reachy" if v["is_reachy"] else ""
        lines.append(f"video: {v['path']} name={v['name']!r} exists={v['exists']}{tag}")
    for s in report["audio"]["reachy_sinks"]:
        lines.append(f"audio sink (Reachy): {s['name']} {s['spec']} state={s['state']}")
    for s in report["audio"]["reachy_sources"]:
        lines.append(f"audio source (Reachy): {s['name']} {s['spec']} state={s['state']}")
    d = report["daemon"]
    lines.append(f"daemon: running={d['daemon_running']}")
    g = report["groups"]
    lines.append(f"groups: missing_relevant={g['missing_relevant']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only Reachy Mini hardware probe")
    ap.add_argument("--out-json", metavar="PATH", help="write full JSON report to PATH")
    ap.add_argument("--pretty", action="store_true", help="print pretty JSON instead of summary")
    args = ap.parse_args(argv)

    report = build_report(
        pactl_sinks=_run_pactl("sinks"),
        pactl_sources=_run_pactl("sources"),
    )
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    if args.pretty:
        print(json.dumps(report, indent=2))
    else:
        print(format_summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
