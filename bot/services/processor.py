"""Pipecat frame handling for Reachy speech-synchronous motion."""

from __future__ import annotations

import base64
import hashlib

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .reachy_service import ReachyService

# Populated on first use; tests may inject a lightweight frame class here.
EuphonEventFrame = None


class ReachyWobblerProcessor(FrameProcessor):
    """Translate speaking and audio frames into bounded Reachy actions."""

    def __init__(
        self,
        service: ReachyService | None = None,
        *,
        mode: str = "mock",
        host: str = "127.0.0.1",
        port: int = 8000,
        media_backend: str = "no_media",
        auto_connect: bool = True,
    ):
        super().__init__()
        self.service = (
            service
            if service is not None
            else ReachyService(mode=mode, host=host, port=port, media_backend=media_backend)
        )
        if auto_connect and not self.service.connected:
            self.service.connect()
        self.bot_is_speaking = False
        self.seen_audio_hashes: set[str] = set()
        self.frame_count = 0
        self.hash_clear_interval = 1000

    def _set_speaking(self, speaking: bool) -> None:
        """Keep compatibility with lightweight service test doubles."""
        setter = getattr(self.service, "set_speaking", None)
        if setter is not None:
            setter(speaking)

    def _set_thinking(self, thinking: bool) -> None:
        """Keep compatibility with lightweight service test doubles."""
        setter = getattr(self.service, "set_thinking", None)
        if setter is not None:
            setter(bool(thinking))

    def _stop_and_listen(self) -> None:
        self.bot_is_speaking = False
        self._set_speaking(False)
        self.service.stop_speaking_motion()
        self.service.set_listening_pose(True)
        self.seen_audio_hashes.clear()

    def reset_state(self) -> None:
        """Reset processor state when a pipeline disconnects."""
        self.bot_is_speaking = False
        self._set_speaking(False)
        self.seen_audio_hashes.clear()
        self.frame_count = 0
        self.service.stop_speaking_motion()

    @staticmethod
    def _euphon_event(frame: Frame):
        """Import Euphon only when it is installed and a frame needs it."""
        global EuphonEventFrame
        if EuphonEventFrame is None:
            try:
                from pipecat_euphon_vad_r.frames import EuphonEventFrame as frame_type
            except ImportError:
                return None
            EuphonEventFrame = frame_type
        return frame if isinstance(frame, EuphonEventFrame) else None

    def _remember_audio(self, frame: OutputAudioRawFrame) -> str | None:
        audio_hash = hashlib.sha256(frame.audio).hexdigest()
        if audio_hash in self.seen_audio_hashes:
            return None
        self.seen_audio_hashes.add(audio_hash)
        self.frame_count += 1
        if self.frame_count >= self.hash_clear_interval and len(self.seen_audio_hashes) > 100:
            self.seen_audio_hashes = set(list(self.seen_audio_hashes)[-100:])
            self.frame_count = 0
        return audio_hash

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._set_thinking(True)
        elif isinstance(
            frame,
            (
                BotStartedSpeakingFrame,
                LLMFullResponseEndFrame,
                InterruptionFrame,
                UserStartedSpeakingFrame,
            ),
        ):
            self._set_thinking(False)
        elif direction == FrameDirection.DOWNSTREAM and isinstance(frame, TTSAudioRawFrame):
            self._set_thinking(False)

        if isinstance(frame, BotStartedSpeakingFrame):
            self.bot_is_speaking = True
            self._set_speaking(True)
            self.service.set_listening_pose(False)
            self.seen_audio_hashes.clear()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._stop_and_listen()
        elif isinstance(frame, (UserStartedSpeakingFrame, InterruptionFrame)):
            self._stop_and_listen()

        event = self._euphon_event(frame)
        if event is not None:
            if event.event == "backchannel":
                self.service.trigger_backchannel_nod()
            elif event.event == "barge_in":
                self._stop_and_listen()
            elif event.event == "speech_start":
                self.service.set_listening_pose(True)

        if (
            direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, (OutputAudioRawFrame, TTSAudioRawFrame))
            and (self.bot_is_speaking or isinstance(frame, TTSAudioRawFrame))
            and self._remember_audio(frame) is not None
        ):
            encoded = base64.b64encode(frame.audio).decode("ascii")
            self.service.feed_audio(encoded, sample_rate=frame.sample_rate or 24000)

        await self.push_frame(frame, direction)
