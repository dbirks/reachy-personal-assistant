"""Tests for wake-name, gaze, and sticky engagement gating."""
from __future__ import annotations

import math
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from attention.attention_gate import AttentionGateProcessor, contains_wake_name
from attention.doa_source import DoAReading, ReachyDoAProvider, StaticDoAProvider
from attention.gaze_source import (
    GazeReading,
    ReachyDaemonGazeProvider,
    StaticGazeProvider,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RecordingGate(AttentionGateProcessor):
    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("enable_direct_mode", True)
        super().__init__(**kwargs)
        self.sent = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM) -> None:
        self.sent.append((frame, direction))


def transcript(text: str, interim: bool = False):
    cls = InterimTranscriptionFrame if interim else TranscriptionFrame
    return cls(text=text, user_id="user", timestamp="")


async def feed(gate: RecordingGate, frame, clock: FakeClock, advance: float = 0.0):
    clock.advance(advance)
    await gate.process_frame(frame, FrameDirection.DOWNSTREAM)


class FakeResponse:
    def __init__(self, payload, status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code

    def json(self):
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError("HTTP error")


class FakeHttpClient:
    def __init__(self, response) -> None:
        self.response = response
        self.calls = []

    def get(self, url: str, timeout: float):
        self.calls.append((url, timeout))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class TestAttentionGate(unittest.IsolatedAsyncioTestCase):
    async def test_open_forwards_transcripts_and_system_frames(self):
        clock = FakeClock()
        gate = RecordingGate(mode="open", clock=clock)
        await feed(gate, StartFrame(), clock)
        await feed(gate, transcript("background chatter"), clock)
        await feed(gate, transcript("hello", interim=True), clock)
        self.assertEqual(len(gate.sent), 3)
        self.assertIsInstance(gate.sent[0][0], StartFrame)
        self.assertEqual(gate.get_stats()["accepted_count"], 2)
        self.assertTrue(gate.get_stats()["is_engaged"])

    async def test_wake_name_matching_uses_word_boundaries(self):
        self.assertTrue(contains_wake_name("Hey Reachy, what time is it?"))
        self.assertTrue(contains_wake_name("Riki, please"))
        self.assertFalse(contains_wake_name("reachyas are here"))
        self.assertFalse(contains_wake_name("background chatter"))

    async def test_wake_name_matching_handles_punctuation_and_asr_variants(self):
        # ASR split "Reachy" as "Reach, you" — the "reach you" alias must hit.
        self.assertTrue(contains_wake_name("Reach, you can hear me?"))
        self.assertTrue(contains_wake_name("Hey Ritchie, what's up?"))
        self.assertTrue(contains_wake_name("Richy, come here"))
        self.assertTrue(contains_wake_name("Reechy, are you there?"))
        # Ordinary speech containing "reach" must not trip the gate.
        self.assertFalse(contains_wake_name("Can you reach that shelf?"))

    async def test_wake_or_gaze_sticky_window_and_expiry(self):
        clock = FakeClock()
        gaze = StaticGazeProvider()
        gate = RecordingGate(mode="wake_or_gaze", gaze_provider=gaze, clock=clock)
        await feed(gate, transcript("kids are talking"), clock)
        self.assertEqual(len(gate.sent), 0)
        await feed(gate, transcript("Hey Reachy, what time is it?"), clock)
        await feed(gate, transcript("And tomorrow?"), clock, advance=19.0)
        self.assertEqual(len(gate.sent), 2)
        await feed(gate, transcript("And tomorrow?"), clock, advance=21.0)
        self.assertEqual(len(gate.sent), 2)
        gaze.set_looking(True)
        await feed(gate, transcript("What about lunch?"), clock)
        self.assertEqual(len(gate.sent), 3)
        stats = gate.get_stats()
        self.assertEqual(stats["accepted_count"], 3)
        self.assertEqual(stats["dropped_count"], 2)
        self.assertGreaterEqual(stats["wake_hits"], 1)
        self.assertGreaterEqual(stats["gaze_hits"], 1)
        self.assertGreaterEqual(stats["window_hits"], 1)

    async def test_wake_only_and_phonetic_name(self):
        clock = FakeClock()
        gate = RecordingGate(mode="wake_only", clock=clock)
        await feed(gate, transcript("Riki"), clock)
        await feed(gate, transcript("follow up"), clock, advance=1.0)
        await feed(gate, transcript("unrelated"), clock, advance=21.0)
        self.assertEqual(len(gate.sent), 2)

    async def test_conference_requires_gaze_and_more_than_one_word(self):
        clock = FakeClock()
        gaze = StaticGazeProvider()
        gate = RecordingGate(mode="conference", gaze_provider=gaze, clock=clock)
        await feed(gate, transcript("yes"), clock)
        gaze.set_looking(True)
        await feed(gate, transcript("yes"), clock)
        self.assertEqual(len(gate.sent), 0)
        await feed(gate, transcript("hello there"), clock)
        self.assertEqual(len(gate.sent), 1)
        await feed(gate, transcript("Riki"), clock, advance=30.0)
        self.assertEqual(len(gate.sent), 2)

    async def test_interim_transcripts_are_gated_too(self):
        clock = FakeClock()
        gate = RecordingGate(mode="wake_or_gaze", clock=clock)
        await feed(gate, transcript("background", interim=True), clock)
        await feed(gate, transcript("Reachy", interim=True), clock)
        self.assertEqual(len(gate.sent), 1)
        self.assertIsInstance(gate.sent[0][0], InterimTranscriptionFrame)

    async def test_doa_rejects_side_speech_and_confirms_frontal_gaze(self):
        clock = FakeClock()
        doa = StaticDoAProvider()
        doa.set_doa(0.0, True)
        gate = RecordingGate(
            mode="wake_or_gaze", doa_provider=doa, clock=clock
        )
        await feed(gate, transcript("kids are talking"), clock)
        self.assertEqual(gate.sent, [])
        self.assertEqual(gate.get_stats()["doa_rejected_count"], 1)

        gaze = StaticGazeProvider()
        gaze.set_looking(True)
        doa.set_doa(math.pi / 2, True)
        gate = RecordingGate(
            mode="conference",
            gaze_provider=gaze,
            doa_provider=doa,
            clock=clock,
        )
        await feed(gate, transcript("yes"), clock)
        self.assertEqual(len(gate.sent), 1)
        self.assertEqual(gate.get_stats()["doa_rejected_count"], 0)

    async def test_doa_does_not_override_wake_or_engagement_window(self):
        clock = FakeClock()
        doa = StaticDoAProvider()
        doa.set_doa(0.0, True)
        gate = RecordingGate(
            mode="wake_or_gaze", doa_provider=doa, clock=clock
        )
        await feed(gate, transcript("Reachy"), clock)
        await feed(gate, transcript("background"), clock, advance=1.0)
        self.assertEqual(len(gate.sent), 2)
        self.assertEqual(gate.get_stats()["doa_rejected_count"], 0)


class TestReachyDaemonGazeProvider(unittest.TestCase):
    def test_parses_face_target_and_throttles_refresh(self):
        clock = FakeClock()
        client = FakeHttpClient(FakeResponse({
            "face_target": {
                "detected": True, "x": 0.1, "y": -0.2,
                "roll": 0.0, "ts": 123.5,
            }
        }))
        provider = ReachyDaemonGazeProvider(
            host="localhost", port=9000, http_client=client, clock=clock
        )
        reading = provider.current_gaze()
        self.assertTrue(reading.face_detected)
        self.assertTrue(reading.looking_at_robot)
        self.assertEqual((reading.x, reading.y, reading.timestamp), (0.1, -0.2, 123.5))
        self.assertEqual(client.calls[0], ("http://localhost:9000/api/daemon/status", 0.5))
        clock.advance(0.1)
        provider.current_gaze()
        self.assertEqual(len(client.calls), 1)
        clock.advance(0.5)
        provider.current_gaze()
        self.assertEqual(len(client.calls), 2)

    def test_central_box_and_safe_failure(self):
        client = FakeHttpClient(FakeResponse({
            "face_target": {"detected": True, "x": 0.8, "y": 0.0}
        }))
        provider = ReachyDaemonGazeProvider(http_client=client)
        reading = provider.current_gaze()
        self.assertTrue(reading.face_detected)
        self.assertFalse(reading.looking_at_robot)

        client = FakeHttpClient(OSError("daemon unavailable"))
        provider = ReachyDaemonGazeProvider(http_client=client)
        self.assertEqual(provider.current_gaze(), GazeReading())

        client = FakeHttpClient(FakeResponse({
            "face_target": {"detected": True, "x": 0.6, "y": 0.0}
        }))
        provider = ReachyDaemonGazeProvider(http_client=client, max_offset=0.7)
        self.assertTrue(provider.current_gaze().looking_at_robot)


class TestReachyDoAProvider(unittest.TestCase):
    def test_frontal_angle_uses_sdk_forward_axis(self):
        reader = Mock()
        reader.get_DoA.return_value = (math.pi / 2, True)
        provider = ReachyDoAProvider(doa_reader=reader, clock=lambda: 123.0)
        reading = provider.current_doa()
        self.assertTrue(reading.speech_detected)
        self.assertTrue(reading.is_frontal)
        self.assertEqual(reading.timestamp, 123.0)

        reader.get_DoA.return_value = (0.0, True)
        self.assertFalse(provider.current_doa().is_frontal)
        reader.get_DoA.return_value = (math.pi / 2, False)
        self.assertFalse(provider.current_doa().is_frontal)

    def test_callable_reader_and_failure_cleanup(self):
        provider = ReachyDoAProvider(doa_reader=lambda: (math.pi / 2, True))
        self.assertTrue(provider.current_doa().is_frontal)

        reader = Mock()
        reader.get_DoA.side_effect = OSError("USB unavailable")
        provider = ReachyDoAProvider(doa_reader=reader)
        self.assertEqual(provider.current_doa(), DoAReading())
        reader.close.assert_called_once_with()

    def test_reachy_doa_provider_holds_recent_speech_for_stt_lag(self):
        clock = FakeClock()
        clock.now = 10.0
        reader = Mock()
        reader.get_DoA.side_effect = lambda: (
            math.pi / 2,
            clock.now < 10.5,
        )
        provider = ReachyDoAProvider(doa_reader=reader, clock=clock)

        self.assertTrue(provider.current_doa().speech_detected)
        clock.now = 10.8
        self.assertFalse(provider.current_doa().speech_detected)
        held = provider.recent_speech_doa()
        self.assertTrue(held.speech_detected)
        self.assertTrue(held.is_frontal)
        self.assertEqual(held.timestamp, 10.0)

        clock.now = 13.0
        expired = provider.recent_speech_doa()
        self.assertFalse(expired.speech_detected)

    def test_reachy_doa_provider_serializes_concurrent_reads(self):
        reader = Mock()
        guard = threading.Lock()
        active = 0
        max_active = 0

        def get_doa():
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.002)
            with guard:
                active -= 1
            return math.pi / 2, True

        reader.get_DoA.side_effect = get_doa
        provider = ReachyDoAProvider(doa_reader=reader, clock=lambda: 123.0)
        self.assertIsNotNone(provider._lock)
        with ThreadPoolExecutor(max_workers=8) as executor:
            readings = list(
                executor.map(lambda _: provider.current_doa(), range(8))
            )
        self.assertTrue(all(reading.speech_detected for reading in readings))
        self.assertEqual(max_active, 1)
        self.assertEqual(reader.get_DoA.call_count, 8)


if __name__ == "__main__":
    unittest.main()
