"""Hardware-independent tests for Reachy service, processor, and transport."""

from __future__ import annotations

import asyncio
import base64
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from reachy_mini.utils import create_head_pose

from attention.doa_source import DoAReading
from services.dance_emotion_moves import DanceQueueMove, GotoQueueMove
from services.gaze_controller import EmbodiedGazeController
from services.moves import (
    ANTENNA_DEADBAND_RAD,
    BreathingMove,
    CONTROL_LOOP_FREQUENCY_HZ,
    MovementManager,
    REST_ANTENNAS,
    SLEEP_ANTENNAS,
)
from services.processor import ReachyWobblerProcessor
from services.reachy_service import ReachyService
from services.reachy_transport import ReachyLocalTransport

try:
    from pipecat_euphon_vad_r.frames import EuphonEventFrame
except ImportError:  # Euphon is an optional integration.
    EuphonEventFrame = None


class FakeMotionManager:
    def __init__(self, robot, **kwargs):
        self.robot = robot
        self.gaze_kwargs = kwargs
        self.offsets = []
        self.listening = []
        self.moves = []
        self.thinking = []
        self.speaking = []
        self.sleeping = []
        self.stopped = False

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def set_speech_offsets(self, offsets):
        self.offsets.append(offsets)

    def set_listening(self, listening):
        self.listening.append(listening)

    def set_thinking(self, thinking):
        self.thinking.append(thinking)

    def set_speaking(self, speaking):
        self.speaking.append(speaking)

    def set_sleeping(self, sleeping):
        self.sleeping.append(sleeping)

    def queue_move(self, move):
        self.moves.append(move)

    def set_moving_state(self, duration):
        self.moving_duration = duration

    def get_status(self):
        return {"queue_size": len(self.moves)}


class FakeWobbler:
    def __init__(self, callback):
        self.callback = callback
        self.feeds = []
        self.reset_count = 0
        self.stopped = False

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def feed(self, audio):
        self.feeds.append(audio)

    def reset(self):
        self.reset_count += 1


class FakeRobot:
    def __init__(self):
        self.client = SimpleNamespace(disconnect=Mock())

    def get_current_head_pose(self):
        return np.eye(4, dtype=np.float32)

    def get_current_joint_positions(self):
        return np.eye(4, dtype=np.float32), (0.0, 0.0)


class FakeProcessorService:
    def __init__(self):
        self.connected = True
        self.audio = []
        self.stops = 0
        self.listening = []
        self.nods = 0
        self.speaking = []
        self.thinking = []

    def connect(self):
        self.connected = True
        return True

    def set_speaking(self, speaking):
        self.speaking.append(speaking)

    def set_thinking(self, thinking):
        self.thinking.append(thinking)

    def feed_audio(self, audio, sample_rate=24000):
        self.audio.append((base64.b64decode(audio), sample_rate))

    def stop_speaking_motion(self):
        self.stops += 1

    def set_listening_pose(self, listening=True):
        self.listening.append(listening)

    def trigger_backchannel_nod(self):
        self.nods += 1
        return True


class FakeMedia:
    def __init__(self, input_rate=16000, output_rate=24000):
        self.input_rate = input_rate
        self.output_rate = output_rate
        self.input_samples = []
        self.played = []
        self.stop_playing_count = 0

    def start_recording(self):
        pass

    def stop_recording(self):
        pass

    def start_playing(self):
        pass

    def stop_playing(self):
        self.stop_playing_count += 1

    def get_audio_sample(self):
        return self.input_samples.pop(0) if self.input_samples else None

    def push_audio_sample(self, samples):
        self.played.append(np.array(samples, copy=True))

    def get_input_audio_samplerate(self):
        return self.input_rate

    def get_output_audio_samplerate(self):
        return self.output_rate


class BreathingMoveTests(unittest.TestCase):
    def test_control_loop_matches_reachy_servo_rate(self):
        self.assertEqual(CONTROL_LOOP_FREQUENCY_HZ, 50.0)

    def test_breathing_is_bounded_and_smooth_for_twelve_seconds(self):
        start_pose = create_head_pose(
            x=0.01, y=0.0, z=0.005, roll=1.0, pitch=-2.0, yaw=3.0,
            degrees=True, mm=False,
        )
        move = BreathingMove(start_pose, (0.1, -0.1), interpolation_duration=1.0)
        times = np.linspace(0.0, 12.0, 601)  # 50 Hz samples over 12 seconds
        previous = None

        for t in times:
            head, antennas, body_yaw = move.evaluate(float(t))
            self.assertIsNotNone(head)
            self.assertIsNotNone(antennas)
            self.assertEqual(head.shape, (4, 4))
            self.assertTrue(np.all(np.isfinite(head)))
            self.assertTrue(np.all(np.isfinite(antennas)))
            self.assertTrue(np.isfinite(body_yaw))
            self.assertLessEqual(float(np.max(np.abs(head[:3, 3]))), 0.02)
            self.assertLessEqual(
                float(np.max(np.abs(antennas))),
                abs(REST_ANTENNAS[0]) + np.deg2rad(4.0) + 1e-6,
            )
            self.assertEqual(body_yaw, 0.0)

            if previous is not None:
                previous_head, previous_antennas = previous
                self.assertLess(float(np.max(np.abs(head - previous_head))), 0.02)
                self.assertLess(
                    float(np.max(np.abs(antennas - previous_antennas))),
                    np.deg2rad(1.0),
                )
            previous = (head, antennas)

    def test_rest_antennas_match_pollen_robotics_sdk(self):
        # Pollen Robotics PR #952 / INIT_ANTENNAS_JOINT_POSITIONS: the
        # gravity-loaded +/-10 deg rest that keeps XL-330s out of backlash.
        self.assertEqual(REST_ANTENNAS, (-0.1745, 0.1745))

    def test_breathing_antennas_stay_out_of_backlash_zone(self):
        # A full 12 s breathing cycle (including the 1 s interpolation) must
        # keep both XL-330 servos strictly outside the [-0.08, +0.08] rad
        # backlash equilibrium around 0.0 rad: left < -0.08, right > +0.08.
        move = BreathingMove(
            create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
            REST_ANTENNAS,
            interpolation_duration=1.0,
        )
        for t in np.linspace(0.0, 12.0, 1201):  # 100 Hz samples over 12 seconds
            _, antennas, _ = move.evaluate(float(t))
            left, right = float(antennas[0]), float(antennas[1])
            self.assertLess(left, -0.08)
            self.assertGreater(right, 0.08)


class MovementManagerTests(unittest.TestCase):
    def test_neutral_pose_starts_at_rest_antennas(self):
        manager = MovementManager(Mock())
        head, antennas, body_yaw = manager.state.last_primary_pose
        self.assertEqual(antennas, REST_ANTENNAS)
        self.assertEqual(body_yaw, 0.0)
        self.assertEqual(head.shape, (4, 4))

    @patch("services.moves.build_emotion_move", return_value=None)
    def test_sleep_suppresses_tracking_and_breathing_until_wake(self, _mock_build):
        provider = Mock()
        provider.current_gaze.return_value = SimpleNamespace(
            x=1.0, y=0.5, face_detected=True, looking_at_robot=True
        )
        controller = Mock()
        controller.step.return_value = SimpleNamespace(
            head_pitch_rad=0.1, head_yaw_rad=0.2, body_yaw_rad=-0.1
        )
        robot = Mock()
        manager = MovementManager(
            robot, gaze_controller=controller, gaze_provider=provider
        )

        manager.set_sleeping(True)
        manager._update_face_tracking(10.0)
        self.assertEqual(manager.state.face_tracking_offsets, (0.0,) * 6)
        self.assertEqual(manager.state.gaze_body_yaw, 0.0)
        provider.current_gaze.assert_not_called()
        controller.step.assert_not_called()

        manager.state.last_activity_time = 0.0
        manager._manage_breathing(10.0)
        robot.get_current_joint_positions.assert_not_called()
        self.assertFalse(any(isinstance(move, BreathingMove) for move in manager.move_queue))

        manager.set_sleeping(False)
        manager._update_face_tracking(10.2)
        provider.current_gaze.assert_called_once()
        controller.step.assert_called_once()
        self.assertEqual(
            manager.state.face_tracking_offsets, (0.0, 0.0, 0.0, 0.0, 0.1, 0.2)
        )
        self.assertEqual(manager.state.gaze_body_yaw, -0.1)

    def test_sleep_antennas_stay_outside_backlash_zone(self):
        self.assertEqual(SLEEP_ANTENNAS, (-0.45, 0.45))
        self.assertLess(SLEEP_ANTENNAS[0], -0.08)
        self.assertGreater(SLEEP_ANTENNAS[1], 0.08)

    def test_sleep_and_wake_queue_official_recordings_in_order(self):
        manager = MovementManager(Mock())
        neutral = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        sleep_recording = GotoQueueMove(neutral, duration=0.2)
        wake_recording = GotoQueueMove(neutral, duration=0.3)
        manager.clear_move_queue = Mock()
        manager.queue_move = Mock()
        with patch(
            "services.moves.build_emotion_move",
            side_effect=[("sleep1", sleep_recording), ("wake-mini-up", wake_recording)],
        ) as build:
            manager.set_sleeping(True)
            manager.set_sleeping(False)

        self.assertEqual(build.call_args_list[0].args, ("sleep1",))
        self.assertEqual(build.call_args_list[1].args, ("wake-mini-up",))
        queued = [call.args[0] for call in manager.queue_move.call_args_list]
        self.assertIs(queued[0], sleep_recording)
        self.assertIsInstance(queued[1], GotoQueueMove)
        self.assertIs(queued[2], wake_recording)
        manager.clear_move_queue.assert_called_once_with()

    def test_sleep_falls_back_when_recorded_motion_is_unavailable(self):
        manager = MovementManager(Mock())
        manager.clear_move_queue = Mock()
        manager.queue_move = Mock()
        with patch("services.moves.build_emotion_move", return_value=None):
            manager.set_sleeping(True)
            manager.set_sleeping(False)

        self.assertEqual(manager.queue_move.call_count, 1)
        fallback = manager.queue_move.call_args.args[0]
        self.assertIsInstance(fallback, GotoQueueMove)
        self.assertEqual(fallback.target_antennas, SLEEP_ANTENNAS)
        self.assertEqual(fallback.duration, 1.0)
        expected = create_head_pose(
            z=-0.008, pitch=18.0, degrees=True, mm=False
        )
        np.testing.assert_allclose(fallback.target_head_pose, expected)

    def test_sleep_loader_errors_are_non_fatal(self):
        manager = MovementManager(Mock())
        manager.clear_move_queue = Mock()
        manager.queue_move = Mock()
        with patch("services.moves.build_emotion_move", side_effect=RuntimeError("offline")):
            manager.set_sleeping(True)
            manager.set_sleeping(False)
        self.assertEqual(manager.queue_move.call_count, 1)

    def test_antenna_deadband_suppresses_micro_deltas(self):
        robot = Mock()
        manager = MovementManager(robot)
        head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)

        manager._issue_control_command(head, REST_ANTENNAS, 0.0)
        tiny_delta = (
            REST_ANTENNAS[0] + ANTENNA_DEADBAND_RAD / 2,
            REST_ANTENNAS[1] - ANTENNA_DEADBAND_RAD / 2,
        )
        manager._issue_control_command(head, tiny_delta, 0.0)
        first_sent = tuple(robot.set_target.call_args_list[0].kwargs["antennas"])
        second_sent = tuple(robot.set_target.call_args_list[1].kwargs["antennas"])
        self.assertEqual(second_sent, first_sent)  # sub-deadband delta held

        large_delta = (REST_ANTENNAS[0] + 2 * ANTENNA_DEADBAND_RAD, REST_ANTENNAS[1])
        manager._issue_control_command(head, large_delta, 0.0)
        third_sent = tuple(robot.set_target.call_args_list[2].kwargs["antennas"])
        self.assertEqual(third_sent, large_delta)  # real move passes through

    def test_embodied_gaze_updates_secondary_pose_without_antenna_offset(self):
        provider = Mock()
        provider.current_gaze.return_value = SimpleNamespace(
            x=1.0, y=0.5, face_detected=True, looking_at_robot=True
        )
        controller = EmbodiedGazeController(clock=lambda: 1.0)
        manager = MovementManager(
            Mock(), gaze_controller=controller, gaze_provider=provider
        )

        manager._update_face_tracking(10.0)
        _, antennas, body_yaw = manager._get_secondary_pose()

        self.assertNotEqual(manager.state.face_tracking_offsets[4:], (0.0, 0.0))
        self.assertEqual(antennas, (0.0, 0.0))
        self.assertEqual(body_yaw, manager.state.gaze_body_yaw)
        # Face on the RIGHT (x=1.0) steers the body RIGHT: Reachy -yaw turns
        # right, so the swiveled body yaw is negative (toward the user).
        self.assertLess(body_yaw, 0.0)

    def test_speaking_suppresses_doa_gaze_updates(self):
        controller = Mock()
        controller.step.return_value = SimpleNamespace(
            head_pitch_rad=0.0, head_yaw_rad=0.0, body_yaw_rad=0.0
        )
        provider = Mock()
        provider.current_doa.return_value = SimpleNamespace(
            angle_rad=0.25, speech_detected=True
        )
        manager = MovementManager(
            Mock(), gaze_controller=controller, doa_provider=provider
        )

        manager.set_speaking(True)
        manager._update_face_tracking(10.0)
        provider.current_doa.assert_not_called()
        controller.observe_doa.assert_not_called()

        manager.set_speaking(False)
        manager._update_face_tracking(10.2)
        controller.observe_doa.assert_called_once()
        bearing = controller.observe_doa.call_args.args[0]
        self.assertAlmostEqual(bearing, np.pi / 2.0 - 0.25)

    def test_real_doa_reading_feeds_gaze_controller_without_warnings(self):
        # Regression: DoAReading exposes ``angle_radians`` (not ``angle_rad``).
        # The DoA gaze path must stay completely silent when no angle is
        # present (normal between utterances) and must feed the real
        # EmbodiedGazeController when speech arrives.
        controller = EmbodiedGazeController(clock=lambda: 1.0)
        provider = Mock()
        provider.current_doa.return_value = DoAReading(
            angle_radians=None, speech_detected=False
        )
        manager = MovementManager(
            Mock(), gaze_controller=controller, doa_provider=provider
        )

        with patch("services.moves.logger") as mock_logger:
            # Silence (no angle): neutral offsets, zero log output.
            manager._update_face_tracking(10.0)
            provider.current_doa.assert_called_once()
            mock_logger.warning.assert_not_called()
            mock_logger.error.assert_not_called()
            self.assertEqual(manager.state.face_tracking_offsets, (0.0,) * 6)
            self.assertEqual(manager.state.gaze_body_yaw, 0.0)

            # Speech at 0.6 rad: bearing pi/2 - 0.6 drives the neck toward it.
            provider.current_doa.return_value = DoAReading(
                angle_radians=0.6, speech_detected=True
            )
            manager._update_face_tracking(10.2)
            mock_logger.warning.assert_not_called()
            mock_logger.error.assert_not_called()
            self.assertAlmostEqual(controller._doa_world_yaw, np.pi / 2.0 - 0.6)
            self.assertEqual(controller._last_doa_t, 1.0)
            self.assertGreater(manager.state.face_tracking_offsets[5], 0.0)


class ReachyServiceTests(unittest.TestCase):
    def test_mock_connect_does_not_call_sdk(self):
        factory = Mock(side_effect=AssertionError("SDK must not be called"))
        service = ReachyService(mode="mock", robot_factory=factory)
        self.assertTrue(service.connected)
        self.assertTrue(service.connect())
        factory.assert_not_called()
        self.assertEqual(service.get_status()["mode"], "mock")

    def test_robot_and_sim_factory_arguments(self):
        for mode, expected_sim in (("robot", False), ("sim", True)):
            with self.subTest(mode=mode):
                captured = {}

                def factory(**kwargs):
                    captured.update(kwargs)
                    return FakeRobot()

                with (
                    patch("services.reachy_service.MovementManager", FakeMotionManager),
                    patch("services.reachy_service.HeadWobbler", FakeWobbler),
                ):
                    service = ReachyService(mode=mode, robot_factory=factory)
                    self.assertTrue(service.connect())
                self.assertIs(captured["use_sim"], expected_sim)
                self.assertIs(captured["spawn_daemon"], False)
                self.assertEqual(captured["connection_mode"], "localhost_only")
                service.disconnect()

    def test_gaze_tracking_disables_auto_body_and_forwards_thinking(self):
        robot = FakeRobot()
        robot.set_automatic_body_yaw = Mock()
        with (
            patch("services.reachy_service.MovementManager", FakeMotionManager),
            patch("services.reachy_service.HeadWobbler", FakeWobbler),
        ):
            service = ReachyService(
                mode="robot",
                enable_gaze_tracking=True,
                robot_factory=lambda **kwargs: robot,
            )
            self.addCleanup(service.disconnect)
            self.assertTrue(service.connect())
            service.set_thinking(True)
            service.set_thinking(False)

        robot.set_automatic_body_yaw.assert_called_once_with(False)
        self.assertEqual(service.motion_manager.thinking, [True, False])
        self.assertFalse(service.motion_manager.gaze_kwargs["gaze_controller"]._scanning)

    def test_stop_resets_wobbler_and_offsets(self):
        service = ReachyService(mode="mock")
        service.wobbler = FakeWobbler(lambda offsets: None)
        service.motion_manager = FakeMotionManager(FakeRobot())
        service.stop_speaking_motion()
        self.assertEqual(service.wobbler.reset_count, 1)
        self.assertEqual(service.motion_manager.offsets[-1], (0.0,) * 6)

    def test_sleep_state_is_forwarded_and_recorded(self):
        service = ReachyService(mode="mock")
        service.wobbler = FakeWobbler(lambda offsets: None)
        service.motion_manager = FakeMotionManager(FakeRobot())

        service.set_sleeping(True)
        self.assertTrue(service.get_status()["sleeping"])
        self.assertEqual(service.motion_manager.sleeping, [True])
        self.assertEqual(service.events[-1], ("sleep", {"sleeping": True}))
        self.assertEqual(service.wobbler.reset_count, 1)

        service.set_sleeping(False)
        self.assertFalse(service.get_status()["sleeping"])
        self.assertEqual(service.motion_manager.sleeping, [True, False])
        self.assertEqual(service.events[-1], ("sleep", {"sleeping": False}))

    def test_mock_dance_emotion_and_peekaboo_are_safe(self):
        service = ReachyService(mode="mock")
        emotion_move = SimpleNamespace(duration=1.234)
        with (
            patch(
                "services.reachy_service.motion_library.resolve_dance_name",
                return_value="groovy_sway_and_roll",
            ),
            patch(
                "services.reachy_service.motion_library.build_emotion_move",
                return_value=("cheerful1", emotion_move),
            ),
        ):
            dance = service.play_dance("groovy-sway-and-roll")
            emotion = service.play_emotion("happy")
        self.assertEqual(
            dance,
            {"status": "ok", "dance": "groovy_sway_and_roll", "duration_s": 3.0},
        )
        self.assertEqual(
            emotion,
            {"status": "ok", "emotion": "cheerful1", "duration_s": 1.23},
        )
        self.assertTrue(service.queue_peekaboo_hide(yaw_deg=90.0))
        self.assertTrue(service.queue_peekaboo_pop(roll_deg=90.0))
        self.assertTrue(service.queue_peekaboo_neutral())
        self.assertEqual(
            [event[0] for event in service.events],
            ["dance", "emotion", "peekaboo_hide", "peekaboo_pop", "peekaboo_neutral"],
        )

    def test_motion_methods_reject_sleeping_and_invalid_dances(self):
        service = ReachyService(mode="mock")
        service.set_sleeping(True)
        self.assertEqual(
            service.play_dance(),
            {"status": "error", "error": "Reachy is sleeping."},
        )
        self.assertEqual(
            service.play_emotion("happy"),
            {"status": "error", "error": "Reachy is sleeping."},
        )
        self.assertFalse(service.queue_peekaboo_hide())
        self.assertFalse(service.queue_peekaboo_pop())
        self.assertFalse(service.queue_peekaboo_neutral())

        service.set_sleeping(False)
        with (
            patch(
                "services.reachy_service.motion_library.resolve_dance_name",
                return_value=None,
            ),
            patch(
                "services.reachy_service.motion_library.list_available_dances",
                return_value=["groovy_sway_and_roll"],
            ),
        ):
            result = service.play_dance("not-a-dance")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["available_dances"], ["groovy_sway_and_roll"])

    def test_hardware_motion_methods_queue_moves_and_update_timing(self):
        service = ReachyService(mode="robot")
        service.robot = FakeRobot()
        service.motion_manager = FakeMotionManager(service.robot)
        neutral = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        emotion_move = GotoQueueMove(neutral, duration=1.234)
        with (
            patch(
                "services.reachy_service.motion_library.resolve_dance_name",
                return_value="groovy_sway_and_roll",
            ),
            patch(
                "services.reachy_service.motion_library.build_emotion_move",
                return_value=("cheerful1", emotion_move),
            ),
        ):
            self.assertEqual(service.play_dance("groovy")["status"], "ok")
            self.assertEqual(service.play_emotion("happy")["status"], "ok")
        self.assertTrue(service.queue_peekaboo_hide(yaw_deg=20.0))
        self.assertTrue(service.queue_peekaboo_pop(yaw_deg=-20.0, roll_deg=10.0))
        self.assertTrue(service.queue_peekaboo_neutral())

        moves = service.motion_manager.moves
        self.assertEqual(len(moves), 5)
        self.assertIsInstance(moves[0], DanceQueueMove)
        self.assertIs(moves[1], emotion_move)
        self.assertTrue(all(isinstance(move, GotoQueueMove) for move in moves[2:]))
        self.assertEqual(service.motion_manager.moving_duration, 0.5)

    def test_backchannel_cooldown_and_speaking_suppression(self):
        service = ReachyService(mode="mock")
        with patch("services.reachy_service.time.monotonic", side_effect=[10.0, 11.0]):
            self.assertTrue(service.trigger_backchannel_nod())
            self.assertFalse(service.trigger_backchannel_nod())
        service.set_speaking(True)
        with patch("services.reachy_service.time.monotonic", return_value=20.0):
            self.assertFalse(service.trigger_backchannel_nod())

    def test_unreachable_daemon_fails_gracefully(self):
        service = ReachyService(
            mode="robot", robot_factory=Mock(side_effect=RuntimeError("unavailable"))
        )
        self.assertFalse(service.connect())
        self.assertFalse(service.connected)



class ReachyProcessorTests(unittest.IsolatedAsyncioTestCase):
    async def run_frame(self, processor, frame):
        processor.push_frame = AsyncMock()
        processor._start_interruption = AsyncMock()
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def test_tts_audio_feeds_wobbler(self):
        service = FakeProcessorService()
        processor = ReachyWobblerProcessor(service=service, auto_connect=False)
        audio = b"\x01\x00" * 160
        await self.run_frame(
            processor, TTSAudioRawFrame(audio=audio, sample_rate=24000, num_channels=1)
        )
        self.assertEqual(service.audio, [(audio, 24000)])

    async def test_interruption_stops_motion_and_listens(self):
        service = FakeProcessorService()
        processor = ReachyWobblerProcessor(service=service, auto_connect=False)
        await self.run_frame(processor, InterruptionFrame())
        self.assertEqual(service.stops, 1)
        self.assertEqual(service.listening[-1], True)
        self.assertFalse(processor.bot_is_speaking)

    async def test_llm_and_speaking_frames_update_thinking(self):
        service = FakeProcessorService()
        processor = ReachyWobblerProcessor(service=service, auto_connect=False)

        await self.run_frame(processor, LLMFullResponseStartFrame())
        await self.run_frame(processor, BotStartedSpeakingFrame())
        await self.run_frame(processor, InterruptionFrame())

        self.assertEqual(service.thinking, [True, False, False])

    @unittest.skipIf(EuphonEventFrame is None, "Euphon is not installed")
    async def test_backchannel_event_triggers_nod(self):
        service = FakeProcessorService()
        processor = ReachyWobblerProcessor(service=service, auto_connect=False)
        await self.run_frame(processor, EuphonEventFrame(event="backchannel"))
        self.assertEqual(service.nods, 1)




class ReachyTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_fake_microphone_emits_int16_mono_frames(self):
        media = FakeMedia(input_rate=16000)
        media.input_samples.append(
            np.array([[0.5, -0.5], [0.25, 0.25], [0.0, 0.0], [0.1, -0.1]], dtype=np.float32)
        )
        input_transport = ReachyLocalTransport(media).input()
        frames = []

        async def capture(frame):
            frames.append(frame)
            input_transport._running = False

        input_transport.push_audio_frame = capture
        input_transport._running = True
        await input_transport._poll_audio()
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].sample_rate, 16000)
        self.assertEqual(frames[0].num_channels, 1)
        self.assertEqual(len(frames[0].audio), 8)
        self.assertEqual(np.frombuffer(frames[0].audio, dtype=np.int16).dtype, np.int16)
        self.assertEqual(input_transport.input_stats["frames_emitted"], 1)
        self.assertEqual(input_transport.input_stats["empty_polls"], 0)

    async def test_empty_mic_watchdog_warns_and_tracks_stats(self):
        media = FakeMedia()
        input_transport = ReachyLocalTransport(media, watchdog_secs=3.0).input()
        input_transport._running = True
        polls = 0

        def empty_sample():
            nonlocal polls
            polls += 1
            if polls == 3:
                input_transport._running = False
            return None

        media.get_audio_sample = empty_sample
        clock = Mock(side_effect=[0.0, 4.0, 5.0, 14.0])
        with (
            patch(
                "services.reachy_transport.time",
                SimpleNamespace(monotonic=clock),
            ),
            patch("services.reachy_transport.logger.warning") as warning,
        ):
            await input_transport._poll_audio()

        self.assertEqual(
            input_transport.input_stats,
            {"frames_emitted": 0, "empty_polls": 3, "watchdog_warnings": 2},
        )
        self.assertEqual(warning.call_count, 2)
        first = warning.call_args_list[0]
        message = first.args[0] % first.args[1:] if len(first.args) > 1 else first.args[0]
        self.assertIn("0 samples for 4.0s", message)

    async def test_output_is_float32_and_reaches_media(self):
        media = FakeMedia(output_rate=24000)
        output = ReachyLocalTransport(media).output()
        self.addAsyncCleanup(output.cleanup)
        output._running = True
        pcm = np.linspace(-32768, 32767, 160, dtype=np.int16).tobytes()
        self.assertTrue(
            await output.write_frame(
                OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
            )
        )
        self.assertEqual(len(media.played), 1)
        self.assertEqual(media.played[0].dtype, np.float32)
        self.assertEqual(media.played[0].size, 240)

    async def test_burst_writes_never_drop_chunks_and_preserve_order(self):
        media = FakeMedia(output_rate=24000)
        output = ReachyLocalTransport(media, playback_lead_secs=10.0).output()
        self.addAsyncCleanup(output.cleanup)
        output._running = True
        for index in range(200):
            pcm = np.full(160, index, dtype=np.int16).tobytes()
            self.assertTrue(
                await output.write_frame(
                    OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
                )
            )
        self.assertEqual(len(media.played), 200)
        for index, samples in enumerate(media.played):
            self.assertEqual(samples.size, 240)
            self.assertTrue(np.all(samples == samples[0]))
            self.assertEqual(samples[0], np.float32(index / 32768.0))

        paced_media = FakeMedia(output_rate=24000)
        paced_output = ReachyLocalTransport(paced_media, playback_lead_secs=0.04).output()
        self.addAsyncCleanup(paced_output.cleanup)
        paced_output._running = True
        pcm = np.zeros(320, dtype=np.int16).tobytes()
        started = asyncio.get_running_loop().time()
        for _ in range(10):
            self.assertTrue(
                await paced_output.write_frame(
                    OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
                )
            )
        elapsed = asyncio.get_running_loop().time() - started
        self.assertEqual(len(paced_media.played), 10)
        self.assertGreaterEqual(elapsed, 0.12)

    async def test_interruption_wakes_pacing_immediately_and_clears_hardware(self):
        media = FakeMedia()
        output = ReachyLocalTransport(media, playback_lead_secs=0.0).output()
        self.addAsyncCleanup(output.cleanup)
        output._running = True
        output.push_frame = AsyncMock()
        output._start_interruption = AsyncMock()
        output._handle_frame = AsyncMock()
        pcm = np.zeros(16000, dtype=np.int16).tobytes()
        write_task = asyncio.create_task(
            output.write_frame(
                OutputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
            )
        )
        await asyncio.sleep(0.02)
        started = asyncio.get_running_loop().time()
        await output.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        result = await asyncio.wait_for(write_task, timeout=0.2)
        elapsed = asyncio.get_running_loop().time() - started
        self.assertFalse(result)
        self.assertLess(elapsed, 0.2)
        self.assertGreaterEqual(media.stop_playing_count, 1)


if __name__ == "__main__":
    unittest.main()
