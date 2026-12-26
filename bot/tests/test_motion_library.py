"""Hardware-independent tests for the official motion-library wrappers."""

from __future__ import annotations

import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from reachy_mini.utils import create_head_pose

from services import motion_library as library
from services.dance_emotion_moves import DanceQueueMove, EmotionQueueMove, GotoQueueMove
from services.moves import REST_ANTENNAS


class FakeRecordedMoves:
    """Small recorded-move container with the SDK's public interface."""

    def __init__(self, names):
        self.moves = {name: object() for name in names}

    def list_moves(self):
        return list(self.moves)

    def get(self, name):
        if name not in self.moves:
            raise ValueError(name)
        return SimpleNamespace(duration=1.25)


class MotionLibraryTests(unittest.TestCase):
    def test_installed_dance_list_is_sorted_and_complete(self):
        dances = library.list_available_dances()
        self.assertEqual(len(dances), 20)
        self.assertEqual(dances, sorted(dances))
        self.assertIn("groovy_sway_and_roll", dances)

    def test_dance_resolution_random_exact_and_normalization(self):
        available = ["groovy_sway_and_roll", "side_to_side_sway", "simple_nod"]
        with patch.object(library, "list_available_dances", return_value=available):
            self.assertIn(
                library.resolve_dance_name(None, rng=random.Random(4)),
                set(library.CURATED_FUN_DANCES),
            )
            self.assertEqual(
                library.resolve_dance_name("Groovy Sway And Roll"),
                "groovy_sway_and_roll",
            )
            self.assertEqual(
                library.resolve_dance_name("SIDE-to-SIDE sway"),
                "side_to_side_sway",
            )
            self.assertEqual(library.resolve_dance_name("simple"), "simple_nod")
            self.assertIsNone(library.resolve_dance_name("sway"))
            self.assertIsNone(library.resolve_dance_name("not-a-dance"))

    def test_build_dance_move_and_unavailable_fallback(self):
        with patch.object(
            library, "list_available_dances", return_value=["groovy_sway_and_roll"]
        ):
            built = library.build_dance_move("groovy-sway-and-roll")
            self.assertIsNotNone(built)
            self.assertEqual(built[0], "groovy_sway_and_roll")
            self.assertIsInstance(built[1], DanceQueueMove)
        with patch.object(library, "list_available_dances", return_value=[]):
            self.assertIsNone(library.build_dance_move("anything"))

    def test_emotion_aliases_and_exact_names(self):
        available = [
            "sleep1",
            "wake-mini-up",
            "laughing1",
            "cheerful1",
            "mini-deep-sleep",
        ]
        for alias, expected in (
            ("sleep", "sleep1"),
            ("wake", "wake-mini-up"),
            ("wake up", "wake-mini-up"),
            ("laugh", "laughing1"),
            ("happy", "cheerful1"),
            ("deep sleep", "mini-deep-sleep"),
            ("sleep1", "sleep1"),
        ):
            with self.subTest(alias=alias):
                self.assertEqual(
                    library.resolve_emotion_name(alias, available), expected
                )
        self.assertIsNone(library.resolve_emotion_name("unknown", available))

    def test_emotion_move_accepts_injected_recordings(self):
        recorded = FakeRecordedMoves(["sleep1", "cheerful1"])
        built = library.build_emotion_move("sleep", recorded_moves=recorded)
        self.assertIsNotNone(built)
        self.assertEqual(built[0], "sleep1")
        self.assertIsInstance(built[1], EmotionQueueMove)
        self.assertEqual(built[1].duration, 1.25)
        self.assertIsNone(
            library.build_emotion_move("happy", recorded_moves=FakeRecordedMoves([]))
        )

    def test_offline_loader_never_constructs_recorded_moves(self):
        with (
            patch.object(library, "_recorded_moves_cache", None),
            patch.object(library, "_recorded_moves_cache_attempted", False),
            patch(
                "huggingface_hub.snapshot_download",
                side_effect=RuntimeError("offline"),
            ) as snapshot,
            patch("reachy_mini.motion.recorded_move.RecordedMoves") as constructor,
        ):
            self.assertIsNone(library.get_recorded_emotions())
            snapshot.assert_called_once_with(
                library.EMOTIONS_DATASET_ID,
                repo_type="dataset",
                local_files_only=True,
                token=False,
            )
            constructor.assert_not_called()

    def test_loader_caches_success_and_contains_constructor_failure(self):
        fake = object()
        with (
            patch.object(library, "_recorded_moves_cache", None),
            patch.object(library, "_recorded_moves_cache_attempted", False),
            patch("huggingface_hub.snapshot_download", return_value="/cache"),
            patch(
                "reachy_mini.motion.recorded_move.RecordedMoves", return_value=fake
            ) as constructor,
        ):
            self.assertIs(library.get_recorded_emotions(), fake)
            self.assertIs(library.get_recorded_emotions(), fake)
            constructor.assert_called_once_with(library.EMOTIONS_DATASET_ID)

        with (
            patch.object(library, "_recorded_moves_cache", None),
            patch.object(library, "_recorded_moves_cache_attempted", False),
            patch("huggingface_hub.snapshot_download", return_value="/cache"),
            patch(
                "reachy_mini.motion.recorded_move.RecordedMoves",
                side_effect=RuntimeError("bad cache"),
            ),
        ):
            self.assertIsNone(library.get_recorded_emotions())

    def test_peekaboo_poses_are_bounded_and_neutral_returns_to_rest(self):
        start = create_head_pose(0.01, 0.0, 0.002, 1.0, 2.0, 3.0, degrees=True)
        hide = library.build_peekaboo_hide_move(start, (0.1, -0.1), yaw_deg=100.0)
        expected_hide = create_head_pose(
            z=-0.012, pitch=26.0, yaw=25.0, degrees=True, mm=False
        )
        np.testing.assert_allclose(hide.target_head_pose, expected_hide)
        self.assertEqual(hide.target_antennas, (-0.60, 0.60))
        self.assertEqual(hide.duration, 0.55)

        pop = library.build_peekaboo_pop_move(
            start, (0.1, -0.1), yaw_deg=-100.0, roll_deg=100.0
        )
        expected_pop = create_head_pose(
            z=0.008, roll=15.0, pitch=-8.0, yaw=-25.0, degrees=True, mm=False
        )
        np.testing.assert_allclose(pop.target_head_pose, expected_pop)
        self.assertEqual(pop.target_antennas, (0.45, -0.45))

        neutral = library.build_peekaboo_neutral_move(start, (0.1, -0.1))
        np.testing.assert_allclose(
            neutral.target_head_pose,
            create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        )
        self.assertEqual(neutral.target_antennas, REST_ANTENNAS)
        self.assertIsInstance(neutral, GotoQueueMove)


if __name__ == "__main__":
    unittest.main()
