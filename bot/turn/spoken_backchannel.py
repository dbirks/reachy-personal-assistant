"""Pre-cached, zero-latency spoken backchannels and thinking fillers.

Short listener cues ("mm-hm", "yeah", "uh-huh") and brief thinking fillers
("hmm") are rendered ONCE into memory as 24 kHz mono int16 PCM so playback
costs zero TTS-generation latency. ``SpokenBackchannelProcessor`` sits right
before the transport output and emits ``TTSAudioRawFrame`` chunks directly; it
never emits ``LLMTextFrame``, never touches ``LLMContext``, and always
forwards every incoming frame untouched.
"""

from __future__ import annotations

import asyncio
import logging
import math
import struct
import time
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import httpx
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

logger = logging.getLogger(__name__)

EuphonEventFrame = None

DEFAULT_BACKCHANNEL_PHRASES = ("mm-hm", "yeah", "uh-huh")
DEFAULT_THINKING_FILLERS = ("hmm", "let's see")

CHUNK_MS = 20.0  # streaming chunk size keeps interruption latency minimal


def _euphon_event_class():
    global EuphonEventFrame
    if EuphonEventFrame is None:
        try:
            from pipecat_euphon_vad_r.frames import EuphonEventFrame as frame_type
        except ImportError:
            return None
        EuphonEventFrame = frame_type
    return EuphonEventFrame


@dataclass
class CachedClip:
    """A short phrase pre-rendered as 24 kHz mono int16 PCM."""

    phrase: str
    pcm16: bytes
    sample_rate: int = 24000
    duration_ms: float = 0.0

    @classmethod
    def from_pcm(cls, phrase: str, pcm16: bytes, sample_rate: int = 24000) -> "CachedClip":
        if len(pcm16) % 2:
            pcm16 = pcm16[:-1]  # keep int16 samples byte-aligned
        duration_ms = (len(pcm16) / 2) / sample_rate * 1000.0
        return cls(phrase=phrase, pcm16=pcm16, sample_rate=sample_rate, duration_ms=duration_ms)


def _mock_pcm(phrase: str, sample_rate: int = 24000, duration_s: float = 0.5) -> bytes:
    """Gentle deterministic sine tone with fade in/out, for offline/mock mode."""
    n = int(sample_rate * duration_s)
    freq = 150.0 + 25.0 * (sum(phrase.encode()) % 7)
    fade = max(1, n // 8)
    out = bytearray()
    for i in range(n):
        envelope = min(1.0, i / fade, (n - 1 - i) / fade)
        value = 0.18 * envelope * math.sin(2.0 * math.pi * freq * i / sample_rate)
        out += struct.pack("<h", int(value * 32767))
    return bytes(out)


class BackchannelClipBank:
    """In-memory bank of pre-rendered clips so playback latency is 0 ms."""

    def __init__(self) -> None:
        self.clips: dict[str, CachedClip] = {}
        self._orders: dict[str, list[str]] = {"backchannel": [], "thinking": []}
        self._rotation: dict[str, int] = {"backchannel": 0, "thinking": 0}
        self._last: dict[str, str | None] = {"backchannel": None, "thinking": None}

    def __len__(self) -> int:
        return len(self.clips)

    @staticmethod
    def _kind_for(phrase: str) -> str:
        return "thinking" if phrase.strip().lower() in DEFAULT_THINKING_FILLERS else "backchannel"

    def add_clip(self, clip: CachedClip) -> None:
        key = clip.phrase.strip().lower()
        self.clips[key] = clip
        kind = self._kind_for(key)
        if key not in self._orders[kind]:
            self._orders[kind].append(key)

    def next_clip(self, kind: Literal["backchannel", "thinking"] = "backchannel") -> CachedClip | None:
        """Rotate clips so the exact same sound never plays twice in a row."""
        order = self._orders.get(kind) or []
        if not order:
            return None
        idx = self._rotation[kind]
        key = order[idx % len(order)]
        idx += 1
        if len(order) > 1 and self._last[kind] == key:
            key = order[idx % len(order)]
            idx += 1
        self._rotation[kind] = idx
        self._last[kind] = key
        return self.clips[key]

    async def warm_from_http_tts(
        self,
        phrases: Sequence[str],
        *,
        base_url: str,
        api_key: str,
        model: str = "phonon-31m",
        voice: str = "Harper",
        sample_rate: int = 24000,
        lang: str | None = None,
        level: int | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> int:
        """Synthesize each short phrase once into memory via an OpenAI-compatible
        ``/audio/speech`` endpoint. Never logs ``api_key``; degrades safely on
        HTTP errors and returns the number of clips warmed.

        ``lang`` and ``level`` are optional Caesura expressive knobs passed
        through when set (``level=0`` is a valid value and is sent); they are
        omitted from the payload otherwise, keeping calls fully backwards
        compatible with backends that ignore them."""
        url = base_url.rstrip("/") + "/audio/speech"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        payload = {"model": model, "voice": voice, "response_format": "pcm"}
        if lang:
            payload["lang"] = lang
        if level is not None:
            payload["level"] = level
        client = http_client if http_client is not None else httpx.AsyncClient()
        warmed = 0
        try:
            for phrase in phrases:
                payload["input"] = phrase
                try:
                    response = await client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    self.add_clip(CachedClip.from_pcm(phrase, response.content, sample_rate))
                    warmed += 1
                except httpx.HTTPError as exc:
                    # Degrade safely: log only the exception type, never the key or URL.
                    logger.warning("TTS warm-up failed for %r: %s", phrase, type(exc).__name__)
        finally:
            if http_client is None:
                await client.aclose()
        return warmed

    def populate_mock_clips(
        self,
        phrases: Sequence[str] = DEFAULT_BACKCHANNEL_PHRASES,
        thinking: Sequence[str] = DEFAULT_THINKING_FILLERS,
        sample_rate: int = 24000,
    ) -> int:
        """Generate gentle synthetic PCM clips for offline tests and mock mode."""
        count = 0
        for phrase in tuple(phrases) + tuple(thinking):
            self.add_clip(CachedClip.from_pcm(phrase, _mock_pcm(phrase, sample_rate), sample_rate))
            count += 1
        return count


class SpokenBackchannelProcessor(FrameProcessor):
    """Emit pre-cached backchannel/filler audio without polluting transcripts.

    Place this right before ``transport.output()``. It forwards every incoming
    frame untouched and only ever adds short ``TTSAudioRawFrame`` chunks of
    its own; it never emits ``LLMTextFrame`` and never modifies ``LLMContext``.
    """

    def __init__(
        self,
        clip_bank: BackchannelClipBank,
        *,
        enabled: bool = False,
        backchannel_cooldown_s: float = 8.0,
        thinking_filler_enabled: bool = False,
        thinking_delay_ms: float = 750.0,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.clip_bank = clip_bank
        self.enabled = bool(enabled)
        self.backchannel_cooldown_s = float(backchannel_cooldown_s)
        self.thinking_filler_enabled = bool(thinking_filler_enabled)
        self.thinking_delay_ms = float(thinking_delay_ms)
        self._clock = clock
        self.bot_speaking = False
        self.user_speaking = False
        self.pending_llm_response = False
        self.active_clip_task: asyncio.Task | None = None
        self._thinking_task: asyncio.Task | None = None
        self._thinking_pending = False
        self._last_backchannel_at = float("-inf")
        self._last_end_of_turn_at = float("-inf")
        self._backchannels_played = 0
        self._backchannels_suppressed = 0
        self._fillers_played = 0
        self._fillers_cancelled = 0

    def get_stats(self) -> dict:
        return {
            "backchannels_played": self._backchannels_played,
            "backchannels_suppressed": self._backchannels_suppressed,
            "fillers_played": self._fillers_played,
            "fillers_cancelled": self._fillers_cancelled,
        }

    def _cancel_active_clip(self) -> None:
        task = self.active_clip_task
        self.active_clip_task = None
        if task is not None and not task.done():
            task.cancel()

    def _cancel_thinking_filler(self) -> None:
        if self._thinking_pending:
            self._fillers_cancelled += 1
            self._thinking_pending = False
        task = self._thinking_task
        self._thinking_task = None
        if task is not None and not task.done():
            task.cancel()

    async def _stream_clip(self, clip: CachedClip) -> None:
        chunk_bytes = int(clip.sample_rate * (CHUNK_MS / 1000.0)) * 2
        for offset in range(0, len(clip.pcm16), chunk_bytes):
            chunk = clip.pcm16[offset : offset + chunk_bytes]
            await self.push_frame(
                TTSAudioRawFrame(audio=chunk, sample_rate=clip.sample_rate, num_channels=1)
            )
            await asyncio.sleep(0)  # stay cancellable between chunks

    async def _maybe_play_backchannel(self) -> None:
        now = float(self._clock())
        suppressed = (
            not self.enabled
            or self.bot_speaking
            or self.user_speaking
            or now - self._last_backchannel_at < self.backchannel_cooldown_s
            or now - self._last_end_of_turn_at < self.backchannel_cooldown_s
        )
        clip = None if suppressed else self.clip_bank.next_clip("backchannel")
        if clip is None:
            self._backchannels_suppressed += 1
            return
        self._last_backchannel_at = now
        self._cancel_active_clip()
        self.active_clip_task = asyncio.create_task(self._stream_clip(clip))
        self._backchannels_played += 1

    def _start_thinking_filler(self) -> None:
        if not self.thinking_filler_enabled or self._thinking_task is not None:
            return
        self._thinking_pending = True
        self._thinking_task = asyncio.create_task(self._wait_then_play_filler())

    async def _wait_then_play_filler(self) -> None:
        await asyncio.sleep(self.thinking_delay_ms / 1000.0)
        self._thinking_pending = False
        self._thinking_task = None
        if self.bot_speaking or self.user_speaking:
            return
        clip = self.clip_bank.next_clip("thinking")
        if clip is None:
            return
        self.active_clip_task = asyncio.current_task()
        self._fillers_played += 1
        await self._stream_clip(clip)

    async def _handle_euphon_event(self, event: str) -> None:
        if event == "backchannel":
            await self._maybe_play_backchannel()
        elif event == "end_of_turn":
            # The user just finished a turn: stay quiet and let the real reply lead.
            self._last_end_of_turn_at = float(self._clock())
        elif event == "speech_start":
            self.user_speaking = True
            self._cancel_active_clip()
            self._cancel_thinking_filler()
        elif event in ("speech_stop", "speech_end"):
            self.user_speaking = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self.bot_speaking = True
            self._cancel_active_clip()
            self._cancel_thinking_filler()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.bot_speaking = False
        elif isinstance(frame, TTSAudioRawFrame):
            # Real TTS audio won the race: drop pending fillers and cached clips.
            self.bot_speaking = True
            self.pending_llm_response = False
            self._cancel_thinking_filler()
            self._cancel_active_clip()
        elif isinstance(frame, LLMFullResponseStartFrame):
            self.pending_llm_response = True
            self._start_thinking_filler()
        elif isinstance(frame, LLMFullResponseEndFrame):
            self.pending_llm_response = False
            self._cancel_thinking_filler()
        elif isinstance(frame, InterruptionFrame):
            self._cancel_active_clip()
            self._cancel_thinking_filler()
        else:
            event_class = _euphon_event_class()
            if event_class is not None and isinstance(frame, event_class):
                await self._handle_euphon_event(getattr(frame, "event", ""))
        # ALWAYS forward every incoming frame, untouched.
        await self.push_frame(frame, direction)
