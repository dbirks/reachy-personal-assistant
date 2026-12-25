"""Safe, optional reactions to Euphon backchannel events."""

from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

logger = logging.getLogger(__name__)
EuphonEventFrame = None


@dataclass(frozen=True)
class BackchannelCue:
    """A spoken reaction request; deliberately not an LLM transcript frame."""

    phrase: str
    event: str = "backchannel"

    @property
    def text(self) -> str:
        return self.phrase


class BackchannelReactionProcessor(FrameProcessor):
    """Rate-limit nods and emit spoken cues without modifying transcripts."""

    RATE_COOLDOWNS = {"low": 6.0, "medium": 3.5, "high": 2.0}

    def __init__(
        self,
        *,
        on_nod: Callable[[], bool] | None = None,
        reaction_rate: str = "low",
        min_cooldown_s: float = 3.0,
        spoken_enabled: bool = False,
        spoken_phrases: Sequence[str] = ("mm-hm", "yeah"),
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ):
        cue_callback = kwargs.pop("on_backchannel_cue", kwargs.pop("on_cue", None))
        super().__init__(**kwargs)
        rate = str(reaction_rate).lower()
        if rate != "off" and rate not in self.RATE_COOLDOWNS:
            raise ValueError(f"Unknown backchannel reaction rate: {rate!r}")
        if float(min_cooldown_s) < 0:
            raise ValueError("min_cooldown_s must be non-negative")
        self.on_nod = on_nod
        self.reaction_rate = rate
        self.min_cooldown_s = float(min_cooldown_s)
        self.rate_cooldown = self.RATE_COOLDOWNS.get(rate, float("inf"))
        self.cooldown_s = max(self.min_cooldown_s, self.rate_cooldown)
        self.spoken_enabled = bool(spoken_enabled)
        self.spoken_phrases = tuple(spoken_phrases)
        self.clock = clock
        self._last_reaction_at = float("-inf")
        self._bot_speaking = False
        self._near_yield = False
        self._nods_triggered = 0
        self._nods_suppressed = 0
        self._user_backchannel_count = 0
        self._barge_in_count = 0
        self._end_of_turn_count = 0
        self._spoken_index = 0
        self.backchannel_cues: list[BackchannelCue] = []
        self._cue_callback = cue_callback
        self._register_event_handler("on_backchannel_cue", sync=True)

    @staticmethod
    def _event(frame: Frame):
        global EuphonEventFrame
        if EuphonEventFrame is None:
            try:
                from pipecat_euphon_vad_r.frames import EuphonEventFrame as frame_type
            except ImportError:
                return None
            EuphonEventFrame = frame_type
        return frame if isinstance(frame, EuphonEventFrame) else None

    @property
    def bot_is_speaking(self) -> bool:
        return self._bot_speaking

    @property
    def near_yield(self) -> bool:
        return self._near_yield

    async def _emit_cue(self) -> None:
        if not self.spoken_phrases:
            return
        phrase = self.spoken_phrases[self._spoken_index % len(self.spoken_phrases)]
        self._spoken_index += 1
        cue = BackchannelCue(phrase=phrase)
        self.backchannel_cues.append(cue)
        # Support both a simple callback attribute and Pipecat event handlers.
        callbacks = (self._cue_callback, getattr(self, "on_backchannel_cue", None))
        called = set()
        for callback in callbacks:
            if not callable(callback) or id(callback) in called:
                continue
            called.add(id(callback))
            result = callback(cue)
            if inspect.isawaitable(result):
                await result
        await self._call_event_handler("on_backchannel_cue", cue)

    async def _handle_backchannel(self) -> None:
        if self.reaction_rate == "off" or self._bot_speaking or self._near_yield:
            self._nods_suppressed += 1
            return
        now = float(self.clock())
        if now - self._last_reaction_at < self.cooldown_s:
            self._nods_suppressed += 1
            return

        # Motion is always attempted first, independently of spoken output.
        if self.on_nod is not None:
            result = self.on_nod()
            if inspect.isawaitable(result):
                result = await result
            if result:
                self._nods_triggered += 1
            else:
                self._nods_suppressed += 1
        elif not self.spoken_enabled:
            self._nods_suppressed += 1

        if self.spoken_enabled and not self._bot_speaking and not self._near_yield:
            await self._emit_cue()
        self._last_reaction_at = now

    async def _handle_event(self, event: object) -> None:
        name = getattr(event, "event", "")
        if name == "speech_start":
            self._near_yield = False
        elif name == "end_of_turn":
            self._near_yield = True
            self._end_of_turn_count += 1
        elif name == "barge_in":
            self._barge_in_count += 1
            self._near_yield = False
        elif name == "user_backchannel":
            self._user_backchannel_count += 1
            logger.debug("User backchannel ignored; no interruption emitted")
        elif name == "backchannel":
            await self._handle_backchannel()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        event = self._event(frame)
        if event is not None:
            await self._handle_event(event)
        # In particular, never replace or augment an EuphonEventFrame here.
        await self.push_frame(frame, direction)

    def get_stats(self) -> dict:
        return {
            "nods_triggered": self._nods_triggered,
            "nods_suppressed": self._nods_suppressed,
            "user_backchannel_count": self._user_backchannel_count,
            "barge_in_count": self._barge_in_count,
            "end_of_turn_count": self._end_of_turn_count,
        }
