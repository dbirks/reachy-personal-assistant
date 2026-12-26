"""Optional leading expression tags for streamed, expressive TTS text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pipecat.frames.frames import (
    DataFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

CAESURA_EMOTIONS: tuple[str, ...] = ("happy", "sad", "angry", "surprised", "fearful")

EXPRESSIVE_TTS_INSTRUCTION: str = (
    "Your voice engine naturally adds human pacing and tone from conversational "
    "wording, so most everyday replies should have NO tag at all. When a moment "
    "genuinely calls for a clear emotional coloring or energy shift, you may begin "
    "your reply with a single compact leading bracket tag — e.g. [happy], [sad], "
    "[angry], [surprised], [fearful], [calm], [lively], or a pair like [happy, lively] "
    "or [sad, calm] — followed by a space and your spoken reply. Use tags sparingly "
    "and only when emotionally appropriate (never on plain factual or neutral turns). "
    "NEVER insert inline stage directions or action markers like *laughs*, *sighs*, "
    "(chuckles), or [giggles] mid-sentence because the voice synthesizer will speak "
    "them literally; instead convey feeling naturally through wording, contractions, "
    "and conversational rhythm."
)


@dataclass
class TTSExpressionFrame(DataFrame):
    """Expression settings emitted immediately before the associated text."""

    emotion: str | None = None
    level: int | None = None
    strength: float | None = None


# Values are (emotion, implicit level); a direct emotion has no implicit level.
_EMOTION_TOKENS: dict[str, tuple[str, int | None]] = {
    "happy": ("happy", None),
    "sad": ("sad", None),
    "angry": ("angry", None),
    "surprised": ("surprised", None),
    "fearful": ("fearful", None),
    "excited": ("happy", 2),
    "delighted": ("happy", 2),
    "joyful": ("happy", 2),
    "thrilled": ("happy", 2),
    "warm": ("happy", 1),
    "cheerful": ("happy", 1),
    "playful": ("happy", 1),
    "amused": ("happy", 1),
    "friendly": ("happy", 1),
    "empathetic": ("sad", 0),
    "gentle": ("sad", 0),
    "sympathetic": ("sad", 0),
    "sorry": ("sad", 0),
    "somber": ("sad", 0),
    "frustrated": ("angry", 1),
    "annoyed": ("angry", 1),
    "stern": ("angry", 1),
    "amazed": ("surprised", 2),
    "astonished": ("surprised", 2),
    "shocked": ("surprised", 2),
    "curious": ("surprised", 2),
    "worried": ("fearful", 1),
    "anxious": ("fearful", 1),
    "nervous": ("fearful", 1),
    "scared": ("fearful", 1),
}

_LEVEL_TOKENS: dict[str, int] = {
    "calm": 0,
    "composed": 0,
    "serious": 0,
    "focused": 0,
    "quiet": 0,
    "sleepy": 0,
    "level=0": 0,
    "level:0": 0,
    "conversational": 1,
    "neutral": 1,
    "normal": 1,
    "level=1": 1,
    "level:1": 1,
    "lively": 2,
    "energetic": 2,
    "enthusiastic": 2,
    "chatty": 2,
    "level=2": 2,
    "level:2": 2,
}


def parse_expression_tag(tag_body: str) -> tuple[str | None, int | None] | None:
    """Parse a complete directive body, rejecting unknown or sentinel tokens."""
    tokens = [token for token in re.split(r"[,/|\s]+", tag_body.lower()) if token]
    if not tokens or "ignore" in tokens:
        return None

    emotion: str | None = None
    implicit_level: int | None = None
    explicit_level: int | None = None
    for token in tokens:
        if token in _EMOTION_TOKENS:
            emotion, implicit_level = _EMOTION_TOKENS[token]
        elif token in _LEVEL_TOKENS:
            explicit_level = _LEVEL_TOKENS[token]
        else:
            # Bracketed prose and numeric text are speech, not directives.
            return None

    if explicit_level is not None:
        level = explicit_level
    elif emotion == "sad":
        level = 0
    elif emotion == "surprised":
        level = 2
    else:
        level = implicit_level
    return emotion, level


_STAGE_WORDS = (
    "clears throat",
    "laughs",
    "sighs",
    "chuckles",
    "giggles",
    "gasps",
    "smiles",
    "whispers",
    "yawns",
    "pauses",
    "groans",
    "snickers",
    "grins",
)
_STAGE_WORD_PATTERN = "|".join(re.escape(word) for word in _STAGE_WORDS)
_STAGE_DIRECTION_RE = re.compile(
    rf"(?:\*\s*(?:{_STAGE_WORD_PATTERN})\s*\*"
    rf"|\(\s*(?:{_STAGE_WORD_PATTERN})\s*\))",
    re.IGNORECASE,
)


def strip_stage_directions(text: str) -> str:
    """Remove only known acted directions, leaving math and prose intact."""
    cleaned = _STAGE_DIRECTION_RE.sub("", text)
    # A removed direction often leaves two spaces around the gap.
    return re.sub(r" {2,}", " ", cleaned)


ExpressionState = Literal["undecided", "passthrough"]


class TTSExpressionProcessor(FrameProcessor):
    """Stream ordinary text immediately while optionally parsing one leading tag."""

    def __init__(
        self, *, strip_inline_directions: bool = True, max_tag_chars: int = 48
    ) -> None:
        super().__init__()
        self._state: ExpressionState = "undecided"
        self._buffer = ""
        self._after_tag = False
        self._strip_inline_directions = strip_inline_directions
        self._max_tag_chars = max_tag_chars
        self.tagged_turns = 0
        self.untagged_turns = 0
        self.last_emotion: str | None = None
        self.last_level: int | None = None

    def get_stats(self) -> dict:
        return {
            "tagged_turns": self.tagged_turns,
            "untagged_turns": self.untagged_turns,
            "last_emotion": self.last_emotion,
            "last_level": self.last_level,
        }

    def _reset(self) -> None:
        self._state = "undecided"
        self._buffer = ""
        self._after_tag = False

    def _clean(self, text: str) -> str:
        if self._strip_inline_directions:
            return strip_stage_directions(text)
        return text

    async def _push_text(self, text: str, direction: FrameDirection) -> None:
        text = self._clean(text)
        if self._after_tag:
            text = text.lstrip()
            if not text:
                return
            self._after_tag = False
        if text:
            await self.push_frame(LLMTextFrame(text=text), direction)

    async def _flush_tail(self, direction: FrameDirection) -> None:
        if self._state == "undecided" and self._buffer:
            pending = self._buffer
            self._buffer = ""
            self.untagged_turns += 1
            await self.push_frame(LLMTextFrame(text=pending), direction)

    async def _handle_text(self, frame: LLMTextFrame, direction: FrameDirection) -> None:
        if self._state == "passthrough":
            await self._push_text(frame.text, direction)
            return

        self._buffer += frame.text
        stripped = self._buffer.lstrip()
        if not stripped:
            return
        if stripped[0] != "[":
            self._state = "passthrough"
            self.untagged_turns += 1
            pending = self._buffer
            self._buffer = ""
            await self._push_text(pending, direction)
            return

        close_idx = stripped.find("]")
        if close_idx >= 0:
            tag_body = stripped[1:close_idx]
            rest = stripped[close_idx + 1 :]
            pending = self._buffer
            self._buffer = ""
            self._state = "passthrough"
            parsed = parse_expression_tag(tag_body)
            if parsed is not None:
                emotion, level = parsed
                self.tagged_turns += 1
                self.last_emotion = emotion
                self.last_level = level
                self._after_tag = True
                await self.push_frame(
                    TTSExpressionFrame(emotion=emotion, level=level), direction
                )
                await self._push_text(rest.lstrip(), direction)
            else:
                self.untagged_turns += 1
                await self.push_frame(LLMTextFrame(text=pending), direction)
            return

        if len(stripped) > self._max_tag_chars or "\n" in stripped:
            self._state = "passthrough"
            self.untagged_turns += 1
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
