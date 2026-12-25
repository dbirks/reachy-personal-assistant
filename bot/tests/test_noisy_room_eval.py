"""Offline regression tests for noisy-room dataset and attention evaluation."""
from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from evals.dataset_builder import (
    OPEN_DATASETS, generate_noise_bed, load_or_synthesize_noise, mix_at_snr,
)
from evals.noisy_room_eval import (
    load_scenarios, run_evaluation, save_report,
)


SCENARIOS_PATH = Path(__file__).parents[1] / "evals" / "noisy_scenarios.yaml"


class NoisyRoomEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = load_scenarios(SCENARIOS_PATH)

    def test_open_dataset_catalog_is_public_and_role_specific(self) -> None:
        self.assertEqual(set(OPEN_DATASETS), {
            "esc50", "demand", "musan", "librispeech_dev_clean",
        })
        for dataset in OPEN_DATASETS.values():
            self.assertTrue(dataset["url"].startswith("https://"))
            self.assertTrue(dataset["license"])
            self.assertTrue(dataset["roles"])
        self.assertIn("crying_baby", OPEN_DATASETS["esc50"]["roles"])
        self.assertIn("OMEETING", OPEN_DATASETS["demand"]["roles"])

    def test_mix_at_snr_hits_target_without_int16_wraparound(self) -> None:
        rng = np.random.default_rng(42)
        t = np.arange(16000) / 16000
        signal = (0.18 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
        noise = (rng.normal(0, 0.08, len(t)) * 32767).astype("<i2")
        mixed = np.frombuffer(
            mix_at_snr(signal.tobytes(), noise.tobytes(), 5), dtype="<i2")
        self.assertEqual(len(mixed), len(signal))
        self.assertLessEqual(int(np.max(np.abs(mixed.astype(np.int32)))), 32767)
        estimated_noise = mixed.astype(np.float64) - signal.astype(np.float64)
        signal_rms = np.sqrt(np.mean(signal.astype(np.float64) ** 2))
        noise_rms = np.sqrt(np.mean(estimated_noise ** 2))
        actual_snr = 20 * np.log10(signal_rms / noise_rms)
        self.assertAlmostEqual(actual_snr, 5, delta=1.0)
        loud = mix_at_snr(
            np.full(1000, 32767, dtype="<i2").tobytes(),
            np.full(1000, 32767, dtype="<i2").tobytes(), 0)
        self.assertLessEqual(int(np.max(np.abs(
            np.frombuffer(loud, dtype="<i2").astype(np.int32)))), 32767)

    def test_noise_beds_have_expected_energy_and_spectrum(self) -> None:
        beds = {
            kind: np.frombuffer(generate_noise_bed(kind, 0.75, seed=7), dtype="<i2")
            for kind in ("quiet", "kids_home", "conference_babble")
        }
        for kind, samples in beds.items():
            self.assertEqual(samples.dtype, np.dtype("<i2"))
            self.assertEqual(len(samples), 12000)
            self.assertTrue(np.any(samples != 0), kind)
        rms = {kind: float(np.sqrt(np.mean(samples.astype(float) ** 2)))
               for kind, samples in beds.items()}
        self.assertGreater(rms["kids_home"], rms["quiet"] * 2)
        self.assertGreater(rms["conference_babble"], rms["quiet"] * 5)
        # High-pitched squeaks give the kids bed a higher spectral centroid.
        def centroid(samples: np.ndarray) -> float:
            spectrum = np.abs(np.fft.rfft(samples.astype(float)))
            frequencies = np.fft.rfftfreq(len(samples), 1 / 16000)
            return float(np.sum(spectrum * frequencies) / max(1e-9, np.sum(spectrum)))
        self.assertGreater(centroid(beds["kids_home"]), centroid(beds["quiet"]))

    def test_cache_loader_uses_wav_and_falls_back_offline(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            cache = Path(temporary)
            cached = np.arange(1600, dtype="<i2").tobytes()
            with wave.open(str(cache / "kids_home.wav"), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(cached)
            loaded = load_or_synthesize_noise("kids_home", cache, 0.1, seed=3)
            self.assertEqual(loaded, cached)
            fallback = load_or_synthesize_noise("quiet", cache, 0.1, seed=3)
            self.assertEqual(fallback, generate_noise_bed("quiet", 0.1, seed=3))

    def test_scenario_catalog_covers_all_regimes_and_required_labels(self) -> None:
        self.assertGreaterEqual(len(self.scenarios), 12)
        self.assertEqual({item["regime"] for item in self.scenarios}, {
            "quiet", "kids_home", "conference_babble",
        })
        required = {"id", "regime", "snr_db", "utterance", "addressed",
                    "gaze_at_robot", "prior_engaged", "expect_respond"}
        for scenario in self.scenarios:
            self.assertTrue(required.issubset(scenario))
            self.assertIn(scenario["snr_db"], (None, 15, 10, 5, 0))

    def test_offline_evaluation_separates_gated_modes_from_open(self) -> None:
        report = run_evaluation(SCENARIOS_PATH)
        self.assertEqual(len(report["results"]), len(self.scenarios) * 9)
        overall = report["overall"]
        for regime in ("kids_home", "conference_babble"):
            open_rate = report["by_regime"]["open|energy"][regime]["false_wake_rate"]
            for mode in ("wake_or_gaze", "conference"):
                gated_rate = report["by_regime"][f"{mode}|energy"][regime]["false_wake_rate"]
                self.assertGreaterEqual(open_rate - gated_rate, 0.5)
        self.assertGreater(overall["wake_or_gaze|energy"]["hill_climb_score"],
                           overall["open|energy"]["hill_climb_score"])
        decisions = {(row["attention_mode"], row["scenario_id"]): row["predicted_respond"]
                     for row in report["results"] if row["vad_profile"] == "energy"}
        self.assertFalse(decisions[("conference", "conference_stray_yeah")])
        self.assertTrue(decisions[("wake_or_gaze", "parent_timer_kids_background")])
        self.assertTrue(decisions[("open", "quiet_direct_question")])
        self.assertFalse(decisions[("wake_or_gaze", "quiet_direct_question")])
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            paths = save_report(report, temporary)
            self.assertEqual(json.loads(paths["json"].read_text())["scenario_count"], 15)
            self.assertIn("Hill-climb", paths["markdown"].read_text())


if __name__ == "__main__":
    unittest.main()
