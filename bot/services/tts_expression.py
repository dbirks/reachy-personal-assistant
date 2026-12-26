"""Streamed text with optional mid-turn Caesura expression directives."""

from __future__ import annotations

import re
from dataclasses import dataclass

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
CAESURA_VOICES: tuple[str, ...] = (
    # English female / male
    "grace", "emma", "chloe", "hannah",
    "owen", "james", "ethan", "daniel",
    # Multilingual
    "sofia", "alina", "timur", "arman",
    # Russian / Kazakh
    "anna", "ivan", "dmitry",
    "aigerim", "dana", "aruzhan", "madina", "zhanar", "nurlan", "yerlan", "daulet",
)
CAESURA_FEMALE_VOICES: tuple[str, ...] = ("grace", "emma", "chloe", "hannah", "sofia", "alina")

EXPRESSIVE_TTS_INSTRUCTION: str = (
    "Your voice engine (Caesura) naturally delivers a warm, human cadence from clean "
    "conversational English, so most everyday replies should have NO tag at all. "
    "Write natural spoken English with everyday contractions (I'm, don't, that's) and "
    "short conversational clauses. Caesura treats ! as ., so express warmth or curiosity "
    "through word choice and clause pacing rather than exclamation marks. Never write "
    "literal filler words (um, uh, er), typed laughter (haha, lol), or inline stage "
    "directions (*laughs*, (sighs), [chuckles]); Caesura handles its own subtle rhythm, "
    "and written laughs or stage markers sound awkward or robotic. Use bracket tags "
    "sparingly, usually one leading tag only when the moment genuinely calls for a clear "
    "shift in feeling or energy: [happy] for good news, celebrating, or a lighthearted "
    "joke; [warm] or [lively] for extra casual conversational energy; [sad] or [gentle] "
    "for empathy, bad news, or a sincere apology; [surprised] for a genuine plot twist "
    "or astonishment; [calm] for serious, quiet, focused, or bedtime/sleep; [angry] or "
    "[fearful] only for clearly appropriate dramatic or playful storytelling. You may "
    "pair an emotion with energy (e.g. [happy, lively] or [sad, calm]), followed by a "
    "space and your spoken reply. Never overuse tags on plain factual or neutral turns. "
    "For multi-character stories, dialogue, impressions, or an emotional shift mid-reply, "
    "place a compact [...] tag right before any sentence to switch voice, emotion, or "
    "liveliness mid-turn. Keep every character in the same female Caesura voice family: "
    "grace is the default narrator, with emma, chloe, hannah, sofia, and alina as character "
    "options. Use only female voices, and combine them with emotion (happy, sad, angry, "
    "surprised, fearful) and energy (calm, lively) to make each character distinct. Use "
    "voice=default to return to the narrator voice. Example: The little mouse shivered in "
    "the dark. [voice=hannah, angry] You don't stand a chance against me. [voice=chloe, "
    "fearful] Oh no, what do I do? [voice=emma, lively] Don't worry, I've got this! "
    "[voice=default, calm] And then the hero stepped forward. Use multi-voice switching "
    "only when acting out stories, characters, or impressions; keep normal conversation in "
    "your default voice without overusing tags."
)


@dataclass
class TTSExpressionFrame(DataFrame):
    """Expression settings emitted immediately before the associated text."""

    emotion: str | None = None
    level: int | None = None
    strength: float | None = None
    voice: str | None = None


@dataclass(frozen=True)
class ExpressionDirective:
    emotion: str | None = None
    level: int | None = None
    voice: str | None = None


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


def parse_expression_directive(tag_body: str) -> ExpressionDirective | None:
    """Parse emotion, energy, and Caesura voice tokens without swallowing prose."""
    tokens = [token for token in re.split(r"[,/|\s]+", tag_body.lower()) if token]
    if not tokens or any("ignore" in token for token in tokens):
        return None

    emotion: str | None = None
    implicit_level: int | None = None
    explicit_level: int | None = None
    voice: str | None = None
    for token in tokens:
        if token in _EMOTION_TOKENS:
            emotion, implicit_level = _EMOTION_TOKENS[token]
        elif token in _LEVEL_TOKENS:
            explicit_level = _LEVEL_TOKENS[token]
        elif token.startswith(("voice=", "voice:")):
            name = token[6:]
            if name == "reset":
                name = "default"
            if name not in CAESURA_VOICES and name != "default":
                # Unknown voices make the bracket ordinary prose.
                return None
            voice = name
        else:
            # Bracketed prose, numeric text, and unknown voices are speech.
            return None

    if explicit_level is not None:
        level = explicit_level
    elif emotion == "sad":
        level = 0
    elif emotion == "surprised":
        level = 1
    else:
        level = implicit_level
    return ExpressionDirective(emotion=emotion, level=level, voice=voice)


def parse_expression_tag(tag_body: str) -> tuple[str | None, int | None] | None:
    """Backwards-compatible emotion/level view of a directive."""
    directive = parse_expression_directive(tag_body)
    if directive is None:
        return None
    return directive.emotion, directive.level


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


class TTSExpressionProcessor(FrameProcessor):
    """Stream ordinary text immediately and parse expression tags anywhere."""

    def __init__(
        self, *, strip_inline_directions: bool = True, max_tag_chars: int = 48
    ) -> None:
        super().__init__()
        self._buffer = ""
        self._after_tag = False
        self._turn_has_tag = False
        self._turn_has_content = False
        self._turn_counted_untagged = False
        self._last_frame_was_text = False
        self._last_text_ended_space = False
        self._normalize_space_after_direction = False
        self._strip_inline_directions = strip_inline_directions
        self._max_tag_chars = max_tag_chars
        self.tagged_turns = 0
        self.untagged_turns = 0
        self.tag_switches = 0
        self.last_emotion: str | None = None
        self.last_level: int | None = None
        self.last_voice: str | None = None

    def get_stats(self) -> dict:
        return {
            "tagged_turns": self.tagged_turns,
            "untagged_turns": self.untagged_turns,
            "tag_switches": self.tag_switches,
            "last_emotion": self.last_emotion,
            "last_level": self.last_level,
            "last_voice": self.last_voice,
        }

    def _reset(self) -> None:
        self._buffer = ""
        self._after_tag = False
        self._turn_has_tag = False
        self._turn_has_content = False
        self._turn_counted_untagged = False
        self._last_frame_was_text = False
        self._last_text_ended_space = False
        self._normalize_space_after_direction = False

    def _mark_content(self) -> None:
        self._turn_has_content = True
        if not self._turn_has_tag and not self._turn_counted_untagged:
            self.untagged_turns += 1
            self._turn_counted_untagged = True

    def _finish_turn(self) -> None:
        if self._turn_has_content:
            self._mark_content()

    def _clean(self, text: str) -> str:
        if self._strip_inline_directions:
            return strip_stage_directions(text)
        return text

    async def _push_text(self, text: str, direction: FrameDirection) -> None:
        if self._strip_inline_directions and _STAGE_DIRECTION_RE.search(text):
            self._normalize_space_after_direction = True
        await self._push_cleaned(self._clean(text), direction)

    async def _push_cleaned(self, text: str, direction: FrameDirection) -> None:
        if self._after_tag:
            text = text.lstrip()
            self._normalize_space_after_direction = False
            if not text:
                return
            self._after_tag = False
        if self._normalize_space_after_direction and text.startswith(" "):
            if self._last_frame_was_text and self._last_text_ended_space:
                text = text.lstrip(" ")
            else:
                text = " " + text.lstrip(" ")
        if text:
            self._normalize_space_after_direction = False
            self._mark_content()
            self._last_frame_was_text = True
            self._last_text_ended_space = text.endswith(" ")
            await self.push_frame(LLMTextFrame(text=text), direction)

    async def _push_raw(self, text: str, direction: FrameDirection) -> None:
        if not text:
            return
        self._after_tag = False
        self._normalize_space_after_direction = False
        self._mark_content()
        self._last_frame_was_text = True
        self._last_text_ended_space = text.endswith(" ")
        await self.push_frame(LLMTextFrame(text=text), direction)

    async def _flush_tail(self, direction: FrameDirection) -> None:
        if self._buffer:
            pending = self._buffer
            self._buffer = ""
            await self._push_raw(pending, direction)

    async def _handle_text(self, frame: LLMTextFrame, direction: FrameDirection) -> None:
        text = frame.text
        while text or self._buffer:
            if not self._buffer:
                if "[" not in text:
                    # Ordinary chunks never wait for a possible future tag.
                    await self._push_text(text, direction)
                    return
                before, text = text.split("[", 1)
                if before:
                    await self._push_text(before, direction)
                self._buffer = "["

            self._buffer += text
            close_idx = self._buffer.find("]")
            newline_idx = self._buffer.find("\n")
            if newline_idx >= 0 and (close_idx < 0 or newline_idx < close_idx):
                # A newline ends a potential tag; leave later brackets for the loop.
                pending = self._buffer
                self._buffer = ""
                await self._push_raw(pending[: newline_idx + 1], direction)
                text = pending[newline_idx + 1 :]
                continue
            if close_idx < 0:
                if len(self._buffer) > self._max_tag_chars:
                    pending = self._buffer
                    self._buffer = ""
                    await self._push_raw(pending, direction)
                return

            bracket = self._buffer[: close_idx + 1]
            if len(bracket) > self._max_tag_chars:
                # Overlong brackets are prose; retain the bracket and parse the rest.
                text = self._buffer[close_idx + 1 :]
                self._buffer = ""
                await self._push_raw(bracket, direction)
                continue
            tag_body = self._buffer[1:close_idx]
            text = self._buffer[close_idx + 1 :]
            self._buffer = ""
            parsed = parse_expression_directive(tag_body)
            if parsed is None:
                # Known acted directions disappear; math and prose remain speech.
                self._mark_content()
                next_open = text.find("[")
                if next_open >= 0:
                    segment = bracket + text[:next_open]
                    text = text[next_open:]
                else:
                    segment = bracket + text
                    text = ""
                if self._strip_inline_directions and _STAGE_DIRECTION_RE.search(segment):
                    self._normalize_space_after_direction = True
                cleaned = self._clean(segment)
                await self._push_cleaned(cleaned, direction)
                if not text:
                    return
                continue

            if not self._turn_has_tag:
                if self._turn_counted_untagged:
                    # A later tag makes this a tagged turn, not an untagged one.
                    self.untagged_turns -= 1
                    self._turn_counted_untagged = False
                self.tagged_turns += 1
                self._turn_has_tag = True
            self.tag_switches += 1
            self.last_emotion = parsed.emotion
            self.last_level = parsed.level
            self.last_voice = parsed.voice
            self._after_tag = True
            self._normalize_space_after_direction = False
            self._last_frame_was_text = False
            await self.push_frame(
                TTSExpressionFrame(
                    emotion=parsed.emotion,
                    level=parsed.level,
                    voice=parsed.voice,
                ),
                direction,
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMFullResponseEndFrame):
            await self._flush_tail(direction)
            self._finish_turn()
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
