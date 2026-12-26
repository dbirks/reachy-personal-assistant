"""Reachy Mini connection and bounded motion services.

The service never requires hardware in mock mode. Real and simulated modes use
the same movement and wobbler implementations as the original assistant.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from .dance_emotion_moves import GotoQueueMove
from .moves import MovementManager
from .wobbler import HeadWobbler

logger = logging.getLogger(__name__)


def _resample_pcm16(pcm: np.ndarray, sample_rate: int, target_rate: int = 16000) -> np.ndarray:
    """Resample mono signed 16-bit PCM without changing its duration."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if sample_rate == target_rate or not pcm.size:
        return pcm.astype(np.int16, copy=False)
    output_size = max(1, int(round(pcm.size * target_rate / sample_rate)))
    source = pcm.astype(np.float32)
    source_times = np.arange(pcm.size, dtype=np.float32) / sample_rate
    target_times = np.arange(output_size, dtype=np.float32) / target_rate
    resampled = np.interp(target_times, source_times, source)
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


class ReachyService:
    """Own a Reachy client and its optional motion workers."""

    _instance = None
    _lock = threading.Lock()
    NOD_COOLDOWN_SECS = 2.5

    def __init__(
        self,
        mode: str = "mock",
        host: str = "127.0.0.1",
        port: int = 8000,
        media_backend: str = "no_media",
        timeout: float = 5.0,
        robot_factory: Callable[..., Any] | None = None,
        enable_gaze_tracking: bool = False,
        gaze_provider: Any = None,
        doa_provider: Any = None,
        gaze_controller: Any = None,
    ):
        if mode not in {"mock", "sim", "robot"}:
            raise ValueError("mode must be 'mock', 'sim', or 'robot'")
        self.mode = mode
        self.host = host
        self.port = port
        self.media_backend = media_backend
        self.timeout = timeout
        self.robot_factory = robot_factory
        self.enable_gaze_tracking = bool(enable_gaze_tracking)
        self.gaze_provider = gaze_provider
        self.doa_provider = doa_provider
        self.gaze_controller = gaze_controller
        self.robot = None
        self.motion_manager = None
        self.wobbler = None
        self.connected = mode == "mock"
        self._listening = True
        self._sleeping = False
        self._bot_is_speaking = False
        self._nod_count = 0
        self._last_nod_at = float("-inf")
        self._events: deque[tuple[str, dict[str, Any]]] = deque(maxlen=128)
        self.events = self._events
        self._state_lock = threading.Lock()

    @classmethod
    def get_instance(
        cls,
        mode: str = "mock",
        host: str = "127.0.0.1",
        port: int = 8000,
        media_backend: str = "no_media",
        timeout: float = 5.0,
        robot_factory: Callable[..., Any] | None = None,
        enable_gaze_tracking: bool = False,
        gaze_provider: Any = None,
        doa_provider: Any = None,
        gaze_controller: Any = None,
    ) -> "ReachyService":
        """Return the process-wide service for legacy callers."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(
                    mode=mode,
                    host=host,
                    port=port,
                    media_backend=media_backend,
                    timeout=timeout,
                    robot_factory=robot_factory,
                    enable_gaze_tracking=enable_gaze_tracking,
                    gaze_provider=gaze_provider,
                    doa_provider=doa_provider,
                    gaze_controller=gaze_controller,
                )
            return cls._instance

    def _record(self, event: str, **details: Any) -> None:
        """Record metadata only; never retain audio or transcripts."""
        self._events.append((event, details))

    def connect(self) -> bool:
        """Connect without raising when a daemon or robot is unavailable."""
        if self.connected:
            return True
        if self.robot or self.motion_manager or self.wobbler:
            self.disconnect()
        if self.mode == "mock":
            self.connected = True
            self._record("connect")
            return True

        factory = self.robot_factory or ReachyMini
        try:
            self.robot = factory(
                use_sim=self.mode == "sim",
                spawn_daemon=False,
                host=self.host,
                port=self.port,
                connection_mode="localhost_only",
                media_backend=self.media_backend,
                timeout=self.timeout,
            )
            if self.enable_gaze_tracking:
                if hasattr(self.robot, "set_automatic_body_yaw"):
                    try:
                        self.robot.set_automatic_body_yaw(False)
                    except Exception as exc:
                        logger.warning("Could not disable automatic Reachy body yaw: %s", exc)
                controller = self.gaze_controller
                if controller is None:
                    from .gaze_controller import EmbodiedGazeController

                    controller = EmbodiedGazeController()
                if hasattr(controller, "set_scanning"):
                    controller.set_scanning(False)
                self.gaze_controller = controller
                self.motion_manager = MovementManager(
                    self.robot,
                    gaze_controller=controller,
                    gaze_provider=self.gaze_provider,
                    doa_provider=self.doa_provider,
                )
            else:
                self.motion_manager = MovementManager(self.robot)
            self.motion_manager.start()
            self.wobbler = HeadWobbler(self.motion_manager.set_speech_offsets)
            self.wobbler.start()
            self.connected = True
            self._listening = True
            logger.info("Reachy %s mode connected", self.mode)
            return True
        except Exception as exc:
            logger.warning("Reachy %s mode unavailable: %s", self.mode, exc)
            self.disconnect()
            return False

    def feed_audio(self, audio_chunk_base64: str, sample_rate: int = 24000) -> None:
        """Feed mono PCM to the wobbler at its native 16 kHz rate."""
        if not self.connected:
            return
        try:
            raw = base64.b64decode(audio_chunk_base64)
            pcm = np.frombuffer(raw, dtype=np.int16)
            if not pcm.size:
                return
            pcm = _resample_pcm16(pcm, sample_rate)
            if self.mode == "mock":
                self._record("audio", sample_rate=sample_rate, samples=int(pcm.size))
                return
            if self.wobbler is not None:
                encoded = base64.b64encode(pcm.tobytes()).decode("ascii")
                self.wobbler.feed(encoded)
        except Exception as exc:
            logger.warning("Could not feed audio to Reachy wobbler: %s", exc)

    @property
    def bot_is_speaking(self) -> bool:
        """Public speaking state for legacy/direct callers."""
        return self._bot_is_speaking

    @bot_is_speaking.setter
    def bot_is_speaking(self, speaking: bool) -> None:
        self._bot_is_speaking = bool(speaking)

    def set_speaking(self, speaking: bool) -> None:
        """Update the state used to suppress backchannel motion."""
        with self._state_lock:
            self._bot_is_speaking = bool(speaking)
        motion_manager = self.motion_manager
        if motion_manager is not None and hasattr(motion_manager, "set_speaking"):
            try:
                motion_manager.set_speaking(bool(speaking))
            except Exception as exc:
                logger.warning("Could not update Reachy speaking gaze state: %s", exc)

    def set_sleeping(self, sleeping: bool) -> None:
        """Set the service sleep state and forward it to motion control."""
        self._sleeping = bool(sleeping)
        if self._sleeping and self.wobbler is not None:
            # The caller normally sleeps only after speech has stopped; resetting
            # the wobbler is nevertheless safe and prevents residual sway.
            try:
                self.stop_speaking_motion()
            except Exception as exc:
                logger.warning("Could not stop Reachy speech motion for sleep: %s", exc)

        motion_manager = self.motion_manager
        if motion_manager is not None and hasattr(motion_manager, "set_sleeping"):
            try:
                motion_manager.set_sleeping(self._sleeping)
            except Exception as exc:
                logger.warning("Could not update Reachy sleep state: %s", exc)
        self._record("sleep", sleeping=self._sleeping)

    def set_thinking(self, thinking: bool) -> None:
        """Record and forward the thinking state for gentle gaze aversion."""
        thinking = bool(thinking)
        self._record("thinking", thinking=thinking)
        motion_manager = self.motion_manager
        if motion_manager is not None and hasattr(motion_manager, "set_thinking"):
            try:
                motion_manager.set_thinking(thinking)
            except Exception as exc:
                logger.warning("Could not update Reachy thinking gaze: %s", exc)

    def stop_speaking_motion(self) -> None:
        """Discard queued speech audio and immediately zero speech sway."""
        with self._state_lock:
            self._bot_is_speaking = False
        if self.wobbler is not None:
            try:
                self.wobbler.reset()
            except Exception as exc:
                logger.warning("Could not reset Reachy wobbler: %s", exc)
        if self.motion_manager is not None:
            try:
                self.motion_manager.set_speech_offsets((0.0,) * 6)
            except Exception as exc:
                logger.warning("Could not clear Reachy speech offsets: %s", exc)
        self._record("stop_speaking")

    def set_listening_pose(self, listening: bool = True) -> None:
        """Set the bounded listening/idle pose state."""
        self._listening = bool(listening)
        if self.motion_manager is not None:
            try:
                self.motion_manager.set_listening(self._listening)
            except Exception as exc:
                logger.warning("Could not set Reachy listening pose: %s", exc)
        self._record("listening", listening=self._listening)

    def trigger_backchannel_nod(self) -> bool:
        """Queue a small, rate-limited head nod when it is safe to move."""
        now = time.monotonic()
        with self._state_lock:
            if (
                not self.connected
                or self._bot_is_speaking
                or not self._listening
                or now - self._last_nod_at < self.NOD_COOLDOWN_SECS
            ):
                return False
            self._last_nod_at = now

        if self.mode == "mock":
            with self._state_lock:
                self._nod_count += 1
            self._record("backchannel_nod")
            return True
        if not self.robot or self.motion_manager is None:
            return False

        try:
            current_head = self.robot.get_current_head_pose()
            _, current_antennas = self.robot.get_current_joint_positions()
            antennas = (float(current_antennas[0]), float(current_antennas[1]))
            neutral = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            nodded = create_head_pose(0, 0, 0, 0, 6, 0, degrees=True)
            first = GotoQueueMove(
                target_head_pose=nodded,
                start_head_pose=current_head,
                target_antennas=antennas,
                start_antennas=antennas,
                target_body_yaw=0,
                start_body_yaw=0,
                duration=0.175,
            )
            second = GotoQueueMove(
                target_head_pose=neutral,
                start_head_pose=nodded,
                target_antennas=antennas,
                start_antennas=antennas,
                target_body_yaw=0,
                start_body_yaw=0,
                duration=0.175,
            )
            self.motion_manager.queue_move(first)
            self.motion_manager.queue_move(second)
            self.motion_manager.set_moving_state(0.35)
            with self._state_lock:
                self._nod_count += 1
            self._record("backchannel_nod")
            return True
        except Exception as exc:
            logger.warning("Reachy backchannel nod failed: %s", exc)
            return False

    def look_at(self, direction: str) -> None:
        """Map a semantic direction to the existing bounded head poses."""
        deltas = {
            "left": (0, 0, 0, 0, 0, 40),
            "right": (0, 0, 0, 0, 0, -40),
            "up": (0, 0, 0, 0, -30, 0),
            "down": (0, 0, 0, 0, 30, 0),
            "front": (0, 0, 0, 0, 0, 0),
        }.get(direction, (0, 0, 0, 0, 0, 0))
        if self.mode == "mock":
            self._record("look_at", direction=direction)
            return
        if not self.connected or not self.robot or self.motion_manager is None:
            logger.debug("Reachy not connected; ignoring look_at(%s)", direction)
            return
        try:
            target_head = create_head_pose(*deltas, degrees=True)
            current_head = self.robot.get_current_head_pose()
            _, current_antennas = self.robot.get_current_joint_positions()
            move = GotoQueueMove(
                target_head_pose=target_head,
                start_head_pose=current_head,
                target_antennas=(0, 0),
                start_antennas=(current_antennas[0], current_antennas[1]),
                target_body_yaw=0,
                start_body_yaw=0,
                duration=1.0,
            )
            self.motion_manager.queue_move(move)
            self.motion_manager.set_moving_state(1.0)
            self._record("look_at", direction=direction)
        except Exception as exc:
            logger.warning("Reachy look_at failed: %s", exc)

    def disconnect(self) -> None:
        """Stop workers and disconnect safely, including partial connections."""
        if self.wobbler is not None:
            try:
                self.wobbler.stop()
            except Exception as exc:
                logger.warning("Error stopping Reachy wobbler: %s", exc)
        if self.motion_manager is not None:
            try:
                self.motion_manager.stop()
            except Exception as exc:
                logger.warning("Error stopping Reachy movement manager: %s", exc)

        robot, self.robot = self.robot, None
        if robot is not None:
            try:
                client = getattr(robot, "client", None)
                if client is not None and hasattr(client, "disconnect"):
                    client.disconnect()
                elif hasattr(robot, "disconnect"):
                    robot.disconnect()
            except Exception as exc:
                logger.warning("Error disconnecting Reachy robot: %s", exc)

        self.motion_manager = None
        self.wobbler = None
        self.connected = False
        self._bot_is_speaking = False
        self._record("disconnect")

    @property
    def media(self) -> Any:
        """Expose the connected robot's media manager for direct audio mode."""
        return getattr(self.robot, "media", None)

    def get_status(self) -> dict[str, Any]:
        """Return serializable connection and motion status."""
        status: dict[str, Any] = {
            "mode": self.mode,
            "connected": self.connected,
            "listening": self._listening,
            "sleeping": self._sleeping,
            "speaking": self._bot_is_speaking,
            "nod_count": self._nod_count,
            "event_count": len(self._events),
            "last_event": self._events[-1][0] if self._events else None,
            "events": list(self._events),
        }
        if self.motion_manager is not None:
            try:
                status["motion_manager"] = self.motion_manager.get_status()
            except Exception as exc:
                status["motion_manager_error"] = str(exc)
        return status

    def stop(self) -> None:
        """Backwards-compatible alias for disconnect."""
        self.disconnect()
