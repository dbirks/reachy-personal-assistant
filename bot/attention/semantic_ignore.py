"""Opt-in inline ``[IGNORE]`` addressee gating for streamed LLM text.

The chat model may emit a single ``[IGNORE]`` sentinel when an utterance is
not directed at the robot (background TV, podcasts, side conversations).
:class:`SemanticIgnoreProcessor` sits between the LLM and the TTS and swallows
every ``LLMTextFrame`` of such a turn so no audio is synthesized. Text that
cannot be the sentinel is streamed through with zero extra latency as soon as
the first chunk rules the sentinel out.
"""

from __future__ import annotations

import logging
from typing import Callable, Literal

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

LOGGER = logging.getLogger(__name__)

IGNORE_SENTINEL = "[IGNORE]"

SEMANTIC_IGNORE_INSTRUCTION = (
    "Addressee check: if the incoming speech is clearly background audio — a TV, "
    "radio, podcast, or people talking to each other — and is not directed at you, "
    "especially when room cues show the speaker is not facing you and no recent "
    "conversation is active, reply with ONLY the exact token [IGNORE] and no other "
    "words. Otherwise answer normally, including casual address forms such as "
    "'hey robot' or 'buddy' and follow-ups to your previous turn. "
    "Your built-in camera tracks faces and provides the [room: looking=yes/no, ...] "
    "cues: when looking=yes, you can see that the user is in front of you looking "
    "at you (never claim you lack eyes or a camera; only note if you cannot "
    "inspect fine visual details)."
)

IgnoreState = Literal["undecided", "passthrough", "suppressing"]


def format_room_cues(
    *,
    looking: bool | None = None,
    frontal_doa: bool | None = None,
    engaged_secs_ago: float | None = None,
) -> str:
    """Format a compact deterministic single-line description of room cues."""
    looking_text = "unknown" if looking is None else ("yes" if looking else "no")
    doa_text = "unknown" if frontal_doa is None else ("frontal" if frontal_doa else "off_axis")
    engaged_text = "never" if engaged_secs_ago is None else f"{engaged_secs_ago:g}s_ago"
    return f"[room: looking={looking_text}, doa={doa_text}, engaged={engaged_text}]"


class SemanticIgnoreProcessor(FrameProcessor):
    """Drop streamed LLM turns that begin with the ``[IGNORE]`` sentinel."""

    def __init__(self, *, on_turn_ignored: Callable[[], None] | None = None) -> None:
        super().__init__()
        self._state: IgnoreState = "undecided"
        self._buffer = ""
        self.ignored_turns = 0
        self.spoken_turns = 0
        self.on_turn_ignored = on_turn_ignored

    def get_stats(self) -> dict:
        return {"ignored_turns": self.ignored_turns, "spoken_turns": self.spoken_turns}

    def _reset(self) -> None:
        self._state = "undecided"
        self._buffer = ""

    def _note_ignored(self) -> None:
        self.ignored_turns += 1
        LOGGER.debug("semantic-ignore: swallowed LLM turn")
        if self.on_turn_ignored is not None:
            self.on_turn_ignored()

    async def _flush_tail(self, direction: FrameDirection) -> None:
        """Emit any still-undecided buffered text before a turn ends."""
        if self._state == "undecided" and self._buffer:
            if self._buffer.strip().upper().startswith(IGNORE_SENTINEL):
                self._note_ignored()
            else:
                self.spoken_turns += 1
                await self.push_frame(LLMTextFrame(text=self._buffer), direction)

    async def _handle_text(self, frame: LLMTextFrame, direction: FrameDirection) -> None:
        if self._state == "suppressing":
            return
        if self._state == "passthrough":
            await self.push_frame(frame, direction)
            return
        self._buffer += frame.text
        stripped = self._buffer.lstrip()
        if not stripped:
            return  # pure leading whitespace: keep buffering before deciding
        upper = stripped.upper()
        if upper.startswith(IGNORE_SENTINEL):
            self._state = "suppressing"
            self._buffer = ""
            self._note_ignored()
            return
        if IGNORE_SENTINEL.startswith(upper):
            return  # possible split sentinel: wait for the next chunk
        self._state = "passthrough"
        self.spoken_turns += 1
        pending = self._buffer
        self._buffer = ""
        await self.push_frame(LLMTextFrame(text=pending), direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMFullResponseEndFrame):
            await self._flush_tail(direction)
            self._reset()
        elif isinstance(frame, (LLMFullResponseStartFrame, InterruptionFrame)):
            self._reset()
        if isinstance(frame, InterruptionFrame) and self._task_manager is None:
            # Standalone processors have no pipeline tasks or metrics to stop.
            pass
        else:
            await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            await self._handle_text(frame, direction)
            return
        await self.push_frame(frame, direction)
