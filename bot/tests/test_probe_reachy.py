"""Unit tests for bot/scripts/probe_reachy.py — no hardware required."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import probe_reachy as probe  # noqa: E402

PACTL_SINKS_5COL = (
    "52\talsa_output.pci-0000_00_1f.3.analog-stereo\tPipeWire\ts32le 2ch 48000Hz\tSUSPENDED\n"
    "322\talsa_output.usb-Pollen_Robotics_Reachy_Mini_Audio_100025004254700849-00.analog-stereo"
    "\tPipeWire\ts16le 2ch 16000Hz\tSUSPENDED\n"
)
PACTL_SOURCES_4COL = (
    "53\talsa_input.pci-0000_00_1f.3.analog-stereo\ts32le 2ch 48000Hz\tRUNNING\n"
    "323\talsa_input.usb-Pollen_Robotics_Reachy_Mini_Audio_100025004254700849-00.analog-stereo"
    "\ts16le 2ch 16000Hz\tRUNNING\n"
)


class TestPactlParsing(unittest.TestCase):
    def test_five_column_sinks(self):
        sinks = probe.parse_pactl_short(PACTL_SINKS_5COL)
        self.assertEqual(len(sinks), 2)
        reachy = [s for s in sinks if s["is_reachy"]]
        self.assertEqual(len(reachy), 1)
        s = reachy[0]
        self.assertEqual(s["index"], 322)
        self.assertIn("Pollen_Robotics_Reachy_Mini_Audio", s["name"])
        self.assertEqual(s["sample_rate"], 16000)
        self.assertEqual(s["channels"], 2)
        self.assertEqual(s["state"], "SUSPENDED")

    def test_four_column_sources(self):
        sources = probe.parse_pactl_short(PACTL_SOURCES_4COL)
        self.assertEqual(len(sources), 2)
        reachy = [s for s in sources if s["is_reachy"]]
        self.assertEqual(len(reachy), 1)
        self.assertEqual(reachy[0]["sample_rate"], 16000)

    def test_empty_and_garbage(self):
        self.assertEqual(probe.parse_pactl_short(""), [])
        self.assertEqual(probe.parse_pactl_short("# comment\nbadline\n"), [])


class TestSysfsParsing(unittest.TestCase):
    def test_ids_from_parent_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev = root / "3-2.2:1.0"  # interface dir
            dev.mkdir()
            parent = root  # interface_path.parent
            (parent / "idVendor").write_text("1a86\n")
            (parent / "idProduct").write_text("55d3\n")
            (parent / "product").write_text("USB Single Serial\n")
            ids = probe.read_sysfs_ids(dev)
            self.assertEqual(ids["id_vendor"], "1a86")
            self.assertEqual(ids["id_product"], "55d3")
            self.assertEqual(ids["product"], "USB Single Serial")

    def test_ids_on_interface_itself(self):
        with tempfile.TemporaryDirectory() as td:
            dev = Path(td) / "iface"
            dev.mkdir()
            (dev / "idVendor").write_text("abcd")
            (dev / "idProduct").write_text("1234")
            ids = probe.read_sysfs_ids(dev)
            self.assertEqual(ids["id_vendor"], "abcd")
            self.assertIsNone(ids["product"])

    def test_missing_ids_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(probe.read_sysfs_ids(Path(td)))


class TestDeviceCollection(unittest.TestCase):
    def test_serial_and_video_with_fixtures(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev = root / "dev"
            dev.mkdir()
            (dev / "ttyACM0").write_text("")
            (dev / "ttyS0").write_text("")  # not ACM/USB -> excluded
            sysfs = root / "sys"
            tty_dir = sysfs / "class" / "tty" / "ttyACM0"
            tty_dir.mkdir(parents=True)
            iface = tty_dir / "device"
            iface.mkdir()
            (iface / "idVendor").write_text("1a86")
            (iface / "idProduct").write_text("55d3")
            (iface / "product").write_text("Reachy Serial")
            v4l = sysfs / "class" / "video4linux"
            (v4l / "video2").mkdir(parents=True)
            (v4l / "video2" / "name").write_text("Reachy Mini Camera: Reachy Mini\n")
            (v4l / "video0").mkdir()
            (v4l / "video0" / "name").write_text("Laptop Webcam Module (2nd Gen):")
            (dev / "video0").write_text("")
            (dev / "video2").write_text("")

            ports = probe.collect_serial_ports(str(dev), str(sysfs))
            self.assertEqual(len(ports), 1)
            self.assertTrue(ports[0]["path"].endswith("ttyACM0"))
            self.assertEqual(ports[0]["usb"]["id_vendor"], "1a86")

            vids = probe.collect_video_devices(str(dev), str(sysfs))
            reachy = [v for v in vids if v["is_reachy"]]
            self.assertEqual(len(reachy), 1)
            self.assertIn("video2", reachy[0]["path"])
            self.assertTrue(reachy[0]["exists"])


class TestReportAndOutput(unittest.TestCase):
    def test_build_report_json_roundtrip(self):
        daemon = {"daemon_running": False, "endpoints": [{"url": "x", "reachable": False, "error": "URLError"}]}
        groups = {"groups": ["audio", "uucp"], "missing_relevant": ["dialout", "video"]}
        report = probe.build_report(
            dev_root="/nonexistent-dev", sys_root="/nonexistent-sys",
            pactl_sinks=PACTL_SINKS_5COL, pactl_sources=PACTL_SOURCES_4COL,
            daemon=daemon, groups=groups,
        )
        text = json.dumps(report)
        parsed = json.loads(text)
        self.assertEqual(len(parsed["audio"]["reachy_sinks"]), 1)
        self.assertEqual(parsed["audio"]["reachy_sinks"][0]["sample_rate"], 16000)
        self.assertEqual(parsed["audio"]["reachy_sources"][0]["sample_rate"], 16000)
        self.assertFalse(parsed["daemon"]["daemon_running"])
        self.assertEqual(parsed["groups"]["missing_relevant"], ["dialout", "video"])
        self.assertEqual(parsed["serial_ports"], [])
        self.assertEqual(parsed["video_devices"], [])

    def test_summary_mentions_reachy(self):
        report = probe.build_report(
            dev_root="/nonexistent-dev", sys_root="/nonexistent-sys",
            pactl_sinks=PACTL_SINKS_5COL, pactl_sources=PACTL_SOURCES_4COL,
            daemon={"daemon_running": False, "endpoints": []},
            groups={"groups": [], "missing_relevant": ["uucp", "dialout", "video", "audio"]},
        )
        summary = probe.format_summary(report)
        self.assertIn("Reachy", summary)
        self.assertIn("16000", summary)
        self.assertIn("daemon:", summary)

    def test_check_daemon_never_raises(self):
        result = probe.check_daemon(urls=["http://127.0.0.1:1/api/daemon/status"], timeout=0.5)
        self.assertFalse(result["daemon_running"])
        self.assertFalse(result["endpoints"][0]["reachable"])


if __name__ == "__main__":
    unittest.main()