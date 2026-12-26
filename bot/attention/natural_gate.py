"""Stage 1 natural addressee gating: room-cue annotation and turn pruning.

Natural living-room rejection works without rigid wake words:

1. :class:`RoomCueAnnotatorProcessor` prepends a compact one-line room-cue
   prefix (``[room: looking=..., doa=..., engaged=...]``) to downstream user
   ``TranscriptionFrame``\\ s, built from the gaze provider, the microphone
   direction-of-arrival provider, and the timestamp of the most recent
   engaged conversation turn.
2. The chat model sees those cues plus ``SEMANTIC_IGNORE_INSTRUCTION`` and
   either answers naturally or emits the ``[IGNORE]`` sentinel for
   background TV / podcasts / side conversations.
3. When :class:`~attention.semantic_ignore.SemanticIgnoreProcessor` swallows
   an ignored turn, :func:`prune_ignored_turn_from_context` removes that user
   turn (and any ``[IGNORE]`` assistant message) from the ``LLMContext`` so
   long TV monologues never accumulate in conversation memory.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any, Callable

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    InterruptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .doa_source import DoAProvider
from .gaze_source import GazeProvider
from .semantic_ignore import IGNORE_SENTINEL, format_room_cues

LOGGER = logging.getLogger(__name__)


class RoomCueAnnotatorProcessor(FrameProcessor):
    """Annotate downstream user transcripts with a deterministic room cue.

    The processor never drops or reorders frames: every frame is forwarded,
    and only non-empty downstream ``TranscriptionFrame``\\ s get the
    ``[room: ...]`` prefix.  Provider failures degrade the cue to ``unknown``
    instead of breaking the audio pipeline.
    """

    def __init__(
        self,
        *,
        gaze_provider: GazeProvider | None = None,
        doa_provider: DoAProvider | None = None,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._gaze_provider = gaze_provider
        self._doa_provider = doa_provider
        self._clock = clock
        self._last_engaged_ts: float | None = None
        self.annotated_count = 0

    def mark_engaged(self) -> None:
        """Record that a conversation turn just happened (the bot spoke)."""
        self._last_engaged_ts = float(self._clock())

    def get_stats(self) -> dict:
        return {
            "annotated_count": self.annotated_count,
            "last_engaged_ts": self._last_engaged_ts,
        }

    def _current_looking(self) -> bool | None:
        if self._gaze_provider is None:
            return None
        try:
            reading = self._gaze_provider.current_gaze()
            return bool(reading.looking_at_robot)
        except Exception:
            LOGGER.debug(
                "natural-gate: gaze provider failed; cue degrades to unknown",
                exc_info=True,
            )
            return None

    def _current_frontal_doa(self) -> bool | None:
        if self._doa_provider is None:
            return None
        try:
            recent_fn = getattr(self._doa_provider, "recent_speech_doa", None)
            if callable(recent_fn):
                reading = recent_fn()
            else:
                reading = self._doa_provider.current_doa()
            if reading is None or not reading.speech_detected:
                return None
            return bool(reading.is_frontal)
        except Exception:
            LOGGER.debug(
                "natural-gate: DoA provider failed; cue degrades to unknown",
                exc_info=True,
            )
            return None

    def _engaged_secs_ago(self) -> float | None:
        if self._last_engaged_ts is None:
            return None
        return max(0.0, float(self._clock()) - self._last_engaged_ts)

    def _annotated_frame(self, frame: TranscriptionFrame) -> TranscriptionFrame:
        cues = format_room_cues(
            looking=self._current_looking(),
            frontal_doa=self._current_frontal_doa(),
            engaged_secs_ago=self._engaged_secs_ago(),
        )
        try:
            return dataclasses.replace(frame, text=f"{cues} {frame.text}")
        except Exception:
            # Defensive fallback: mutate in place, keeping every other field.
            frame.text = f"{cues} {frame.text}"
            return frame

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, BotStartedSpeakingFrame):
            # The robot actually spoke: an active conversation is underway.
            self.mark_engaged()
        if isinstance(frame, InterruptionFrame) and self._task_manager is None:
            # Standalone processors have no pipeline tasks or metrics to stop.
            pass
        else:
            await super().process_frame(frame, direction)
        if (
            isinstance(frame, TranscriptionFrame)
            and direction == FrameDirection.DOWNSTREAM
            and frame.text.strip()
        ):
            annotated = self._annotated_frame(frame)
            self.annotated_count += 1
            await self.push_frame(annotated, direction)
            return
        await self.push_frame(frame, direction)


def _message_role(message: Any) -> str | None:
    """Extract a normalized role from a dict or message-like object."""
    role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
    return str(role).lower() if role is not None else None


def _message_text(message: Any) -> str:
    """Best-effort plain text of a message's content (str or content parts)."""
    content = (
        message.get("content", "")
        if isinstance(message, dict)
        else getattr(message, "content", "")
    )
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return " ".join(parts)
    return "" if content is None else str(content)


def _is_ignored_assistant(message: Any) -> bool:
    """True for an assistant message that is empty or starts with [IGNORE]."""
    if _message_role(message) != "assistant":
        return False
    text = _message_text(message).strip()
    return not text or text.upper().startswith(IGNORE_SENTINEL)


def prune_ignored_turn_from_context(context: Any) -> int:
    """Remove the most recent ignored turn from an ``LLMContext``-like object.

    Pops at most the trailing ignored assistant message (empty text or a
    ``[IGNORE]`` sentinel) plus the user turn immediately before it.  System,
    developer, and all earlier accepted messages are never touched.  Returns
    the number of messages removed (0, 1, or 2).
    """
    messages = getattr(context, "messages", None)
    if messages is None or len(messages) == 0:
        return 0
    items = list(messages)
    removed = 0
    if _is_ignored_assistant(items[-1]):
        removed = 1
        if len(items) >= 2 and _message_role(items[-2]) == "user":
            removed = 2
    elif _message_role(items[-1]) == "user":
        removed = 1
    if removed == 0:
        return 0
    setter = getattr(context, "set_messages", None)
    if callable(setter):
        setter(items[: len(items) - removed])
    else:
        del messages[len(messages) - removed :]
    LOGGER.debug("natural-gate: pruned %d ignored message(s) from context", removed)
    return removed