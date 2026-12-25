"""Offline contract tests for the acoustic turn-taking harness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evals.turn_harness import (
    SAMPLE_RATE,
    LocalSmartTurnEvaluator,
    TwoTrackAudio,
    load_scenarios,
    run_suite,
    save_report,
    synthesize_scenario_tracks,
)


SCENARIOS_PATH = Path(__file__).parents[1] / "evals" / "scenarios.yaml"


class TurnHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = load_scenarios(SCENARIOS_PATH)

    def test_all_ten_scenarios_have_valid_timelines(self) -> None:
        self.assertEqual(len(self.scenarios), 10)
        self.assertEqual(
            {scenario["name"] for scenario in self.scenarios},
            {
                "thinking_pause", "hesitation_self_correction",
                "listener_backchannel", "hard_barge_in", "ambient_noise",
                "long_story_clause_pauses", "background_tool_while_chatting",
                "explicit_cancel_and_timeout", "rapid_alternating_qa",
                "idle_and_reconnect",
            },
        )
        allowed = {
            "user_speech", "user_pause", "assistant_speech", "user_backchannel",
            "user_barge_in", "ambient_noise",
        }
        for scenario in self.scenarios:
            self.assertIsInstance(scenario["expectations"], dict)
            for segment in scenario["segments"]:
                self.assertIn(segment["type"], allowed)
                self.assertLess(segment["start_ms"], segment["end_ms"])
                self.assertLessEqual(segment["end_ms"], scenario["duration_ms"])

    def test_synthesis_is_aligned_int16_with_active_and_silent_regions(self) -> None:
        scenario = next(item for item in self.scenarios if item["name"] == "thinking_pause")
        audio = synthesize_scenario_tracks(scenario)
        self.assertEqual(audio.sample_rate, SAMPLE_RATE)
        self.assertEqual(len(audio.user_pcm), len(audio.assistant_pcm))
        self.assertEqual(len(audio.user_pcm) % 2, 0)
        user = np.frombuffer(audio.user_pcm, dtype="<i2")
        assistant = np.frombuffer(audio.assistant_pcm, dtype="<i2")
        self.assertEqual(len(user), len(assistant))
        for segment in scenario["segments"]:
            start = round(segment["start_ms"] * SAMPLE_RATE / 1000)
            end = round(segment["end_ms"] * SAMPLE_RATE / 1000)
            if segment["type"] == "user_speech":
                self.assertTrue(np.any(user[start:end] != 0))
            elif segment["type"] == "user_pause":
                self.assertTrue(np.all(user[start:end] == 0))
        listener = next(item for item in self.scenarios if item["name"] == "listener_backchannel")
        listener_audio = synthesize_scenario_tracks(listener)
        assistant_pcm = np.frombuffer(listener_audio.assistant_pcm, dtype="<i2")
        self.assertTrue(np.any(assistant_pcm != 0))

    def test_smart_turn_sets_sample_rate_before_append_audio(self) -> None:
        class Analyzer:
            def __init__(self) -> None:
                self.sample_rate = None
                self.chunks = 0

            def set_sample_rate(self, sample_rate: int) -> None:
                self.sample_rate = sample_rate

            def append_audio(self, chunk: bytes, *, is_speech: bool):
                if self.sample_rate is None:
                    raise ZeroDivisionError("sample rate was not initialized")
                self.chunks += 1
                return SimpleNamespace(name="INCOMPLETE")

        analyzer = Analyzer()
        audio = TwoTrackAudio(bytes(640), bytes(640))
        result = LocalSmartTurnEvaluator(analyzer=analyzer).evaluate(audio)
        self.assertEqual(analyzer.sample_rate, SAMPLE_RATE)
        self.assertGreater(analyzer.chunks, 0)
        self.assertEqual(result.speech_segments, ())

    def test_suite_is_deterministic_and_writes_sanitized_reports(self) -> None:
        first = run_suite(SCENARIOS_PATH, detectors=("mock_baseline",))
        second = run_suite(SCENARIOS_PATH, detectors=("mock_baseline",))
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(len(first.results), 10)
        metrics = first.aggregate["mock_baseline"]
        for key in (
            "premature_endpoint_rate", "valid_interruption_recall",
            "incorrect_interruption_on_backchannels", "false_self_trigger_rate",
            "p50_stop_latency_ms", "p95_stop_latency_ms",
        ):
            self.assertIsInstance(metrics[key], (int, float))
        # Keep temporary artifacts inside the test directory, never directly in /tmp.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            paths = save_report(first, temporary)
            payload = json.loads(paths["json"].read_text(encoding="utf-8"))
            markdown = paths["markdown"].read_text(encoding="utf-8")
        self.assertEqual(len(payload["results"]), 10)
        self.assertIn("mock_baseline", payload["aggregate"])
        self.assertNotIn("user_pcm", payload)
        self.assertIn("# Acoustic turn-taking evaluation", markdown)
        self.assertIn("thinking_pause", markdown)


if __name__ == "__main__":
    unittest.main()
