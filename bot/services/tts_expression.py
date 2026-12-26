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
    "Your voice engine (Caesura) naturally delivers a warm, human cadence from clean "
    "conversational English, so most everyday replies should have NO tag at all. "
    "Write natural spoken English with everyday contractions (I'm, don't, that's) and "
    "short conversational clauses. Caesura treats ! as ., so express warmth or curiosity "
    "through word choice and clause pacing rather than exclamation marks. Never write "
    "literal filler words (um, uh, er), typed laughter (haha, lol), or inline stage "
    "directions (*laughs*, (sighs), [chuckles]); Caesura handles its own subtle rhythm, "
    "and written laughs or stage markers sound awkward or robotic. Use ONE optional "
    "leading bracket tag sparingly only when the moment genuinely calls for a clear "
    "shift in feeling or energy: [happy] for good news, celebrating, or a lighthearted "
    "joke; [warm] or [lively] for extra casual conversational energy; [sad] or [gentle] "
    "for empathy, bad news, or a sincere apology; [surprised] for a genuine plot twist "
    "or astonishment; [calm] for serious, quiet, focused, or bedtime/sleep; [angry] or "
    "[fearful] only for clearly appropriate dramatic or playful storytelling. You may "
    "pair an emotion with energy (e.g. [happy, lively] or [sad, calm]), followed by a "
    "space and your spoken reply. Never overuse tags on plain factual or neutral turns."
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
    "excited": ("happy", 1),
    "delighted": ("happy", 1),
    "joyful": ("happy", 1),
    "thrilled": ("happy", 1),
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
    "frustrated": ("angry", 0),
    "annoyed": ("angry", 0),
    "stern": ("angry", 0),
    "amazed": ("surprised", 1),
    "astonished": ("surprised", 1),
    "shocked": ("surprised", 1),
    "curious": ("surprised", 1),
    "worried": ("fearful", 0),
    "anxious": ("fearful", 0),
    "nervous": ("fearful", 0),
    "scared": ("fearful", 0),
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
    "lively": 1,
    "energetic": 1,
    "enthusiastic": 1,
    "chatty": 1,
    "level=1": 1,
    "level:1": 1,
    "very_lively": 2,
    "verylively": 2,
    "thinking_out_loud": 2,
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
        level = 1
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
    rf"|\(\s*(?:{_STAGE_WORD_PATTERN})\s*\)"
    rf"|\[\s*(?:{_STAGE_WORD_PATTERN})\s*\])",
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
