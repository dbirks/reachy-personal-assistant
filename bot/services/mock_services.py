"""Deterministic, zero-key mock services for the local-first Reachy assistant.

These mocks let the full Pipecat 1.19 pipeline run end-to-end (browser demo
or CI) with *zero* API keys, zero GPU, and zero robot hardware, while still
producing real audible audio and deterministic conversational replies.

Security rules:
- No API keys, private hostnames, personal usernames, or personal paths ever
  appear in this module. Everything is self-contained and offline.
"""

from __future__ import annotations

import asyncio
import base64
import math
from collections import deque
from typing import Any, AsyncGenerator, Sequence

from loguru import logger

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

__all__ = [
    "MockSTTService",
    "MockLLMService",
    "MockTTSService",
    "MockRobotBackend",
]

#: Default scripted utterances MockSTTService cycles through.
DEFAULT_UTTERANCES = ["Hello Reachy, can you hear me?"]

#: Default greeting used by MockLLMService when no user message exists yet.
DEFAULT_GREETING = (
    "Hello! I'm Reachy in local mock mode, ready to talk whenever you are."
)


def _pcm16_rms(audio: bytes) -> float:
    """Return the RMS energy of a 16-bit little-endian PCM buffer."""
    if not audio:
        return 0.0
    n_samples = len(audio) // 2
    if n_samples == 0:
        return 0.0
    total = 0.0
    for i in range(0, n_samples * 2, 2):
        sample = int.from_bytes(audio[i : i + 2], "little", signed=True)
        total += sample * sample
    return math.sqrt(total / n_samples)


class MockSTTService(STTService):
    """Energy-gated mock STT that emits scripted transcripts.

    Consumes ``InputAudioRawFrame`` audio in :meth:`run_stt`, tracks simple
    RMS energy over 16-bit PCM, and after detecting speech above
    ``energy_threshold`` followed by ``silence_frames`` quiet frames, yields
    one :class:`TranscriptionFrame` carrying the next scripted utterance.
    """

    def __init__(
        self,
        *,
        utterances: Sequence[str] | None = None,
        energy_threshold: float = 300.0,
        silence_frames: int = 8,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._utterances = list(utterances or DEFAULT_UTTERANCES)
        self._utterance_index = 0
        self.energy_threshold = energy_threshold
        self.silence_frames = max(1, silence_frames)
        self._user_id = user_id if user_id is not None else "mock-user"
        self._speech_started = False
        self._quiet_count = 0

    # -- internal helpers -------------------------------------------------

    def _reset_speech(self) -> None:
        self._speech_started = False
        self._quiet_count = 0

    def _next_utterance(self) -> str:
        text = self._utterances[self._utterance_index % len(self._utterances)]
        self._utterance_index += 1
        return text

    def _make_transcription(self, text: str) -> TranscriptionFrame:
        return TranscriptionFrame(
            text=text,
            user_id=self._user_id,
            timestamp=time_now_iso8601(),
        )

    # -- public helpers ---------------------------------------------------

    async def inject_transcript(self, text: str) -> TranscriptionFrame:
        """Inject an arbitrary transcript (for tests / manual overrides)."""
        frame = self._make_transcription(text)
        self._reset_speech()
        await self.push_frame(frame)
        return frame

    # -- STT hooks --------------------------------------------------------

    async def run_stt(
        self, audio: bytes
    ) -> AsyncGenerator[Frame | None, None]:
        rms = _pcm16_rms(audio)
        if not self._speech_started:
            if rms >= self.energy_threshold:
                self._speech_started = True
                self._quiet_count = 0
            return
        # Speech already active: count consecutive quiet frames.
        if rms < self.energy_threshold:
            self._quiet_count += 1
            if self._quiet_count >= self.silence_frames:
                text = self._next_utterance()
                self._reset_speech()
                logger.debug(f"[MOCK-STT] emitting scripted utterance: {text!r}")
                yield self._make_transcription(text)
        else:
            self._quiet_count = 0

    async def process_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if isinstance(frame, InterruptionFrame):
            # A barge-in discards any partially accumulated speech buffer.
            self._reset_speech()
            if getattr(self, "_task_manager", None) is not None:
                await super().process_frame(frame, direction)
            return


def _last_user_message(context: Any) -> str | None:
    """Return the content of the most recent user message, if any."""
    messages = getattr(context, "messages", None) or []
    for message in reversed(list(messages)):
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        if role is None and isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
        if role == "user" and content:
            return str(content)
    return None


class MockLLMService(FrameProcessor):
    """Deterministic conversational mock LLM.

    Handles ``LLMContextFrame`` (keeps the latest ``LLMContext``),
    ``LLMRunFrame`` (streams a canned reply), and ``InterruptionFrame``
    (cancels the active streaming task immediately).
    """

    def __init__(
        self,
        *,
        canned_reply: str | None = None,
        greeting: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.canned_reply = canned_reply
        self.greeting = greeting or DEFAULT_GREETING
        self.context: Any = None
        self._stream_task: asyncio.Task | None = None

    # -- reply generation ---------------------------------------------------

    def _compose_reply(self) -> str:
        user_text = _last_user_message(self.context)
        if not user_text:
            return self.greeting
        if self.canned_reply:
            return self.canned_reply
        snippet = " ".join(user_text.split())
        if len(snippet) > 60:
            snippet = snippet[:57].rstrip() + "..."
        return f"Got it. You said: {snippet} I'm here and listening."

    @staticmethod
    def _chunk_text(text: str) -> list[str]:
        words = text.split()
        chunks: list[str] = []
        for i in range(0, len(words), 3):
            chunk = " ".join(words[i : i + 3])
            chunks.append(chunk if i + 3 >= len(words) else chunk + " ")
        return chunks or [text]

    async def _stream_reply(self) -> None:
        await self.push_frame(LLMFullResponseStartFrame())
        for chunk in self._chunk_text(self._compose_reply()):
            await self.push_frame(LLMTextFrame(chunk))
            # Yield control so interruptions can cancel us between chunks.
            await asyncio.sleep(0)
        await self.push_frame(LLMFullResponseEndFrame())

    # -- frame handling ------------------------------------------------------

    async def process_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if isinstance(frame, InterruptionFrame):
            task = self._stream_task
            self._stream_task = None
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            if getattr(self, "_task_manager", None) is not None:
                await super().process_frame(frame, direction)
            return
        if isinstance(frame, LLMContextFrame):
            self.context = frame.context
            await super().process_frame(frame, direction)
            return
        if isinstance(frame, LLMRunFrame):
            if self._stream_task is None or self._stream_task.done():
                coro = self._stream_reply()
                try:
                    self._stream_task = self.create_task(coro)
                except Exception:  # noqa: BLE001 - standalone/test usage
                    self._stream_task = asyncio.ensure_future(coro)
            # Don't await here: let the task stream frames downstream while
            # remaining cancellable by an InterruptionFrame.
            return
        await super().process_frame(frame, direction)


class MockTTSService(TTSService):
    """Mock TTS that synthesizes a gentle, audible chime melody.

    Generates real 24 kHz 16-bit mono PCM (a soft dual-tone melody whose
    duration scales with the text length, bounded to 0.3–2.5 s so tests stay
    fast) and yields it in 20 ms chunks wrapped in the standard TTS frame
    sequence. Chunks are separated by ``asyncio.sleep(0)`` so an
    ``InterruptionFrame`` / cancellation stops audio immediately.
    """

    CHUNK_SECONDS = 0.02
    MIN_DURATION_S = 0.3
    MAX_DURATION_S = 2.5

    def __init__(self, *, sample_rate: int = 24000, **kwargs: Any) -> None:
        super().__init__(sample_rate=sample_rate, **kwargs)
        # ``sample_rate`` is a read-only property backed by ``_sample_rate``;
        # force it so the mock works standalone (outside a started pipeline).
        self._sample_rate = sample_rate
        self._chunk_samples = max(1, int(sample_rate * self.CHUNK_SECONDS))

    def _chime_samples(self, text: str) -> list[int]:
        """Build a bounded dual-tone melody proportional to ``text`` length."""
        n_chars = max(1, len(text.strip()))
        duration = min(self.MAX_DURATION_S, max(self.MIN_DURATION_S, n_chars * 0.04))
        total_samples = int(duration * self.sample_rate)
        # Alternate between two gentle notes every ~0.18 s.
        note_a, note_b = 523.25, 659.25  # C5, E5
        step = max(1, int(0.18 * self.sample_rate))
        amplitude = 12000
        fade = max(1, int(0.03 * self.sample_rate))
        samples: list[int] = []
        for i in range(total_samples):
            freq = note_a if (i // step) % 2 == 0 else note_b
            value = amplitude * math.sin(2.0 * math.pi * freq * i / self.sample_rate)
            # Short fade-in/out at each note boundary to avoid clicks.
            pos_in_note = i % step
            if pos_in_note < fade:
                value *= pos_in_note / fade
            elif pos_in_note > step - fade:
                value *= (step - pos_in_note) / fade
            samples.append(int(value))
        return samples

    async def run_tts(
        self, text: str, context_id: str
    ) -> AsyncGenerator[Frame | None, None]:
        yield TTSStartedFrame(context_id=context_id)
        samples = self._chime_samples(text)
        chunk_bytes = self._chunk_samples * 2  # int16 mono
        for start in range(0, len(samples), self._chunk_samples):
            window = samples[start : start + self._chunk_samples]
            pcm = b"".join(
                int(max(-32768, min(32767, s))).to_bytes(2, "little", signed=True)
                for s in window
            )
            yield TTSAudioRawFrame(
                audio=pcm,
                sample_rate=self.sample_rate,
                num_channels=1,
                context_id=context_id,
            )
            # Yield control so cancellation / interruption stops audio at once.
            await asyncio.sleep(0)
        yield TTSStoppedFrame(context_id=context_id)


class MockRobotBackend:
    """In-memory stand-in for the Reachy Mini motion/audio backend.

    Implements the exact robot backend interface used by the pipeline and
    records every event in ``self.events`` for assertions in tests.
    """

    def __init__(self, *, max_events: int = 1000) -> None:
        self.connected = False
        self.events: deque[tuple[str, Any]] = deque(maxlen=max_events)

    def _record(self, event: str, details: Any = None) -> None:
        self.events.append((event, details))

    def connect(self) -> bool:
        self.connected = True
        self._record("connect")
        return True

    def disconnect(self) -> bool:
        self.connected = False
        self._record("disconnect")
        return True

    def feed_audio(self, audio_chunk_base64: str, sample_rate: int = 24000) -> int:
        """Accept a base64 audio chunk; return the decoded byte length."""
        try:
            decoded = base64.b64decode(audio_chunk_base64, validate=True)
        except Exception:  # noqa: BLE001 - mock stays permissive
            decoded = b""
        self._record("feed_audio", {"bytes": len(decoded), "sample_rate": sample_rate})
        return len(decoded)

    def set_listening_pose(self, listening: bool = True) -> None:
        self._record("set_listening_pose", {"listening": listening})

    def stop_speaking_motion(self) -> None:
        self._record("stop_speaking_motion")

    def trigger_backchannel_nod(self) -> bool:
        self._record("trigger_backchannel_nod")
        return True

    def look_at(self, direction: str) -> None:
        self._record("look_at", {"direction": direction})

    def get_status(self) -> dict:
        return {
            "backend": "mock",
            "connected": self.connected,
            "event_count": len(self.events),
            "last_event": self.events[-1][0] if self.events else None,
        }
