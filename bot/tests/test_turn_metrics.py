"""Unit tests for bot/telemetry/turn_metrics.py — turn telemetry & latency math."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSStoppedFrame,
    TTSAudioRawFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat_euphon_vad_r.frames import EuphonEventFrame

from telemetry.turn_metrics import (
    LATENCY_METRICS,
    TurnMetricsCollector,
    TurnRecord,
    TurnTelemetryProcessor,
    percentile,
)

USER_TEXT = "top secret user words"
ASSISTANT_TEXT = "top secret assistant words"


class FakeClock:
    """Manually advanced monotonic clock for deterministic timestamps."""

    def __init__(self, start: float = 0.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


def make_processor(clock: FakeClock, include_text: bool = False, profile: str = "default"):
    collector = TurnMetricsCollector(profile=profile, clock=clock, include_text=include_text)
    return collector, TurnTelemetryProcessor(collector=collector)


async def feed(processor, frame, clock: FakeClock, delta: float = 0.0):
    clock.advance(delta)
    await processor.process_frame(frame, FrameDirection.DOWNSTREAM)


def transcription(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="user-1", timestamp="")


def tts_audio() -> TTSAudioRawFrame:
    return TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=16000, num_channels=1)


class TestPercentile(unittest.TestCase):
    def test_empty_returns_none(self):
        self.assertIsNone(percentile([], 50))
        self.assertIsNone(percentile([], 95))

    def test_single_value(self):
        self.assertEqual(percentile([5.0], 50), 5.0)
        self.assertEqual(percentile([5.0], 95), 5.0)

    def test_linear_interpolation(self):
        self.assertEqual(percentile([10.0, 20.0], 50), 15.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 95), 38.5)
        self.assertEqual(percentile([100.0, 200.0, 300.0, 400.0], 50), 250.0)

    def test_bounds_are_clamped(self):
        self.assertEqual(percentile([1.0, 2.0, 3.0], 0), 1.0)
        self.assertEqual(percentile([1.0, 2.0, 3.0], 100), 3.0)


class TestTurnRecordLatencies(unittest.TestCase):
    def test_missing_timestamps_yield_none(self):
        record = TurnRecord(turn_id=1, profile="default")
        for name in LATENCY_METRICS:
            self.assertIsNone(getattr(record, name), name)

    def test_latency_math(self):
        record = TurnRecord(
            turn_id=1,
            profile="default",
            user_speech_end_ts=1.0,
            stt_final_ts=1.2,
            llm_first_token_ts=1.5,
            tts_first_audio_ts=1.7,
            bot_start_speaking_ts=1.8,
            barge_in_detected_ts=2.0,
            barge_in_stop_ts=2.2,
        )
        self.assertAlmostEqual(record.user_end_to_stt_final_ms, 200.0)
        self.assertAlmostEqual(record.user_end_to_llm_ttft_ms, 500.0)
        self.assertAlmostEqual(record.user_end_to_tts_first_audio_ms, 700.0)
        self.assertAlmostEqual(record.user_end_to_bot_speaking_ms, 800.0)
        self.assertAlmostEqual(record.barge_in_stop_ms, 200.0)


class TestCompleteTurn(unittest.IsolatedAsyncioTestCase):
    async def test_exact_latencies_for_normal_turn(self):
        clock = FakeClock()
        collector, processor = make_processor(clock)
        await feed(processor, UserStartedSpeakingFrame(), clock, 0.0)  # t=0.0
        await feed(processor, UserStoppedSpeakingFrame(), clock, 0.5)  # t=0.5
        await feed(processor, InterimTranscriptionFrame(text="hel", user_id="u", timestamp=""), clock, 0.1)
        await feed(processor, transcription(USER_TEXT), clock, 0.1)  # t=0.7
        await feed(processor, LLMFullResponseStartFrame(), clock, 0.05)  # t=0.75
        await feed(processor, LLMTextFrame(text="Hi!"), clock, 0.25)  # t=1.0
        await feed(processor, tts_audio(), clock, 0.2)  # t=1.2
        await feed(processor, BotStartedSpeakingFrame(), clock, 0.1)  # t=1.3
        await feed(processor, LLMFullResponseEndFrame(), clock, 0.05)  # t=1.35
        await feed(processor, TTSStoppedFrame(), clock, 0.65)  # t=2.0
        await feed(processor, BotStoppedSpeakingFrame(), clock, 0.1)  # t=2.1
        collector.finalize_turn()

        self.assertEqual(len(collector.records), 1)
        record = collector.records[0]
        self.assertAlmostEqual(record.user_end_to_stt_final_ms, 200.0)
        self.assertAlmostEqual(record.user_end_to_llm_ttft_ms, 500.0)
        self.assertAlmostEqual(record.user_end_to_tts_first_audio_ms, 700.0)
        self.assertAlmostEqual(record.user_end_to_bot_speaking_ms, 800.0)
        self.assertEqual(record.user_chars, len(USER_TEXT))
        self.assertEqual(record.assistant_chars, 3)
        self.assertIsNone(record.user_text)
        self.assertIsNone(record.barge_in_stop_ms)


class TestBargeIn(unittest.IsolatedAsyncioTestCase):
    async def test_barge_in_stop_ms_exact(self):
        clock = FakeClock()
        collector, processor = make_processor(clock)
        # Turn 1: normal exchange up to bot speaking.
        await feed(processor, UserStartedSpeakingFrame(), clock, 0.0)  # t=0.0
        await feed(processor, UserStoppedSpeakingFrame(), clock, 0.4)  # t=0.4
        await feed(processor, transcription("hello"), clock, 0.2)  # t=0.6
        await feed(processor, LLMFullResponseStartFrame(), clock, 0.1)
        await feed(processor, LLMTextFrame(text="Sure"), clock, 0.2)  # t=0.9
        await feed(processor, tts_audio(), clock, 0.1)  # t=1.0
        await feed(processor, BotStartedSpeakingFrame(), clock, 0.1)  # t=1.1
        # User barges in: next turn starts, then interruption, then bot stops.
        await feed(processor, UserStartedSpeakingFrame(), clock, 0.4)  # t=1.5
        await feed(processor, InterruptionFrame(), clock, 0.05)  # t=1.55
        await feed(processor, BotStoppedSpeakingFrame(), clock, 0.2)  # t=1.75
        collector.finalize_turn()

        interrupted = collector.records[0]
        self.assertIsNotNone(interrupted.barge_in_detected_ts)
        self.assertAlmostEqual(interrupted.barge_in_stop_ms, 200.0)
        self.assertAlmostEqual(interrupted.bot_stop_speaking_ts, 1.75)
        # The barge-in user speech opened a fresh turn (now finalized too).
        self.assertEqual(len(collector.records), 2)
        self.assertEqual(collector.records[1].turn_id, 2)
        self.assertIsNone(collector.records[1].user_speech_end_ts)


class TestEuphonEvents(unittest.IsolatedAsyncioTestCase):
    async def test_euphon_events_recorded_accurately(self):
        clock = FakeClock()
        collector, processor = make_processor(clock)
        await feed(processor, UserStartedSpeakingFrame(), clock, 0.0)  # t=0.0
        await feed(processor, EuphonEventFrame(event="backchannel", time=0.2), clock, 0.2)
        await feed(processor, EuphonEventFrame(event="user_backchannel", time=0.3, data={"score": 0.9}), clock, 0.1)
        await feed(processor, EuphonEventFrame(event="barge_in", time=0.6), clock, 0.3)
        await feed(processor, EuphonEventFrame(event="end_of_turn", time=1.0), clock, 0.4)
        collector.finalize_turn()

        record = collector.records[0]
        names = [event["event"] for event in record.euphon_events]
        self.assertEqual(names, ["backchannel", "user_backchannel", "barge_in", "end_of_turn"])
        times = [event["time"] for event in record.euphon_events]
        self.assertAlmostEqual(times[0], 0.2)
        self.assertAlmostEqual(times[3], 1.0)
        self.assertEqual(record.euphon_events[1]["data"], {"score": 0.9})
        summary = collector.summarize()
        self.assertEqual(summary["backchannel_events"], 2)


class TestSummarizeMultiTurn(unittest.IsolatedAsyncioTestCase):
    async def _run_turn(self, processor, clock, stt_delay: float):
        await feed(processor, UserStartedSpeakingFrame(), clock, 0.0)
        await feed(processor, UserStoppedSpeakingFrame(), clock, 0.5)
        await feed(processor, transcription("hi"), clock, stt_delay)

    async def test_exact_p50_p95_and_counts(self):
        clock = FakeClock()
        collector, processor = make_processor(clock)
        for delay in (0.1, 0.2, 0.3, 0.4):
            await self._run_turn(processor, clock, delay)
            collector.finalize_turn()
        # One extra turn that gets interrupted while the bot speaks.
        await feed(processor, BotStartedSpeakingFrame(), clock, 0.5)
        await feed(processor, InterruptionFrame(), clock, 0.1)
        collector.finalize_turn()

        summary = collector.summarize()
        self.assertEqual(summary["trials"], 5)
        self.assertEqual(summary["interruptions"], 1)
        self.assertEqual(summary["profile"], "default")
        stats = summary["latency_ms"]["user_end_to_stt_final_ms"]
        self.assertEqual(stats["count"], 4)
        self.assertAlmostEqual(stats["mean"], 250.0)
        self.assertAlmostEqual(stats["p50"], 250.0)
        self.assertAlmostEqual(stats["p95"], 385.0)
        self.assertAlmostEqual(stats["min"], 100.0)
        self.assertAlmostEqual(stats["max"], 400.0)
        # Metrics without data report zeros/None instead of crashing.
        empty = summary["latency_ms"]["barge_in_stop_ms"]
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["p50"])


class TestExport(unittest.IsolatedAsyncioTestCase):
    async def _run_one_turn(self, include_text: bool):
        clock = FakeClock()
        collector, processor = make_processor(clock, include_text=include_text)
        await feed(processor, UserStartedSpeakingFrame(), clock, 0.0)
        await feed(processor, UserStoppedSpeakingFrame(), clock, 0.5)
        await feed(processor, transcription(USER_TEXT), clock, 0.2)
        await feed(processor, LLMFullResponseStartFrame(), clock, 0.1)
        await feed(processor, LLMTextFrame(text=ASSISTANT_TEXT), clock, 0.3)
        await feed(processor, tts_audio(), clock, 0.2)
        await feed(processor, BotStartedSpeakingFrame(), clock, 0.1)
        await feed(processor, LLMFullResponseEndFrame(), clock, 0.1)
        await feed(processor, TTSStoppedFrame(), clock, 0.5)
        await feed(processor, BotStoppedSpeakingFrame(), clock, 0.1)
        collector.finalize_turn()
        return collector

    async def test_json_export_sanitized(self):
        collector = await self._run_one_turn(include_text=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = collector.export_json(Path(tmp) / "metrics.json")
            self.assertTrue(path.exists())
            content = path.read_text(encoding="utf-8")
            self.assertNotIn(USER_TEXT, content)
            self.assertNotIn(ASSISTANT_TEXT, content)
            payload = json.loads(content)
            self.assertEqual(payload["summary"]["trials"], 1)
            self.assertEqual(len(payload["turns"]), 1)
            self.assertEqual(payload["turns"][0]["user_chars"], len(USER_TEXT))
            self.assertNotIn("user_text", payload["turns"][0])

    async def test_csv_export_sanitized(self):
        collector = await self._run_one_turn(include_text=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = collector.export_csv(Path(tmp) / "metrics.csv")
            self.assertTrue(path.exists())
            content = path.read_text(encoding="utf-8")
            self.assertNotIn(USER_TEXT, content)
            self.assertNotIn(ASSISTANT_TEXT, content)
            with open(path, newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertIn("turn_id", rows[0])
            self.assertNotIn("user_text", rows[0])
            self.assertEqual(len(rows), 2)

    async def test_include_text_true_stores_and_exports_text(self):
        collector = await self._run_one_turn(include_text=True)
        record = collector.records[0]
        self.assertEqual(record.user_text, USER_TEXT)
        self.assertEqual(record.assistant_text, ASSISTANT_TEXT)
        with tempfile.TemporaryDirectory() as tmp:
            path = collector.export_json(Path(tmp) / "metrics.json")
            self.assertIn(USER_TEXT, path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
