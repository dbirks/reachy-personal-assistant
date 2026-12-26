"""Sleep gating: discard background transcripts until an explicit wake phrase.

Reachy lives in rooms where YouTube, TVs, and podcasts talk all day.  Once
the user says "go to sleep", :class:`SleepGateProcessor` sits between the
STT and the ``LLMUserAggregator`` and drops *every* downstream transcript
frame — final and interim — so background audio never reaches the LLM, the
TTS, or the conversation history.  Speech only flows again once the user
explicitly says a wake phrase such as "Hey Reachy, wake up" (tolerating
common ASR spellings of the name), which is forwarded downstream so the
assistant immediately replies.

Physical sleep (e.g. tucking the Reachy Mini head down) is deferred while
the bot is mid-sentence: ``enter_sleep()`` marks a pending physical sleep
and the ``on_sleep`` callback only fires after ``BotStoppedSpeakingFrame``,
so Reachy can finish its goodbye before going quiet.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Sequence

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

LOGGER = logging.getLogger(__name__)

#: Names ASR commonly renders for the robot (plus the generic "robot").
SLEEP_WAKE_NAMES = (
    "reachy",
    "richie",
    "ritchie",
    "richy",
    "ricky",
    "riki",
    "reiki",
    "reechy",
    "ruchi",
    "ritsy",
    "ricci",
    "reach you",
    "robot",
)

#: Verbs that turn a name into an explicit wake-up request.
WAKE_VERBS = ("wake up", "wake", "awake", "get up")

#: Runs of characters that are not word characters act as separators, so
#: punctuation between words (ASR artifacts like "Reach, you ...") still
#: matches multi-word aliases such as "reach you".
_NON_WORD_RUN = re.compile(r"[^0-9a-z]+")


def _normalize(text: str) -> str:
    """Lowercase *text* and collapse punctuation/whitespace into single spaces."""
    return _NON_WORD_RUN.sub(" ", text.lower()).strip()


def _contains_term(normalized_text: str, term: str) -> bool:
    """Case-insensitive whole-phrase match of *term* inside *normalized_text*."""
    needle = _normalize(term)
    if not needle:
        return False
    pattern = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
    return re.search(pattern, normalized_text) is not None


def is_wake_up_phrase(text: str, *, wake_names: Sequence[str] = SLEEP_WAKE_NAMES) -> bool:
    """Return whether *text* is an explicit wake-up request.

    Both conditions must hold: the text contains at least one name from
    *wake_names* AND at least one verb from :data:`WAKE_VERBS`.  Punctuation
    is normalized to spaces, so ``"Hey, Richie, wake up!"``, ``"Reach, you
    wake up"``, and ``"Wake up Ritsy"`` all match, while ``"I like robots"``
    (name without verb) and ``"Time to wake up, YouTube!"`` (verb without
    name) do not.
    """
    normalized = _normalize(text)
    if not normalized:
        return False
    has_name = any(_contains_term(normalized, name) for name in wake_names)
    has_verb = any(_contains_term(normalized, verb) for verb in WAKE_VERBS)
    return has_name and has_verb


class SleepGateProcessor(FrameProcessor):
    """Drop all downstream transcripts while asleep until a wake phrase.

    Place this processor directly before the user aggregator (after STT).
    While awake it is a pure passthrough.  While asleep it drops every
    downstream ``TranscriptionFrame`` / ``InterimTranscriptionFrame`` except
    an explicit wake-up phrase, which wakes the gate and is forwarded so the
    LLM can answer the user right away.
    """

    def __init__(
        self,
        *,
        on_sleep: Callable[[], None] | None = None,
        on_wake: Callable[[], None] | None = None,
        wake_names: Sequence[str] = SLEEP_WAKE_NAMES,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.on_sleep = on_sleep
        self.on_wake = on_wake
        self.wake_names = tuple(wake_names)
        self.asleep: bool = False
        self._bot_speaking: bool = False
        self._pending_physical_sleep: bool = False
        self.dropped_while_asleep: int = 0
        self.sleep_count: int = 0
        self.wake_count: int = 0

    def _invoke_callback(self, callback: Callable[[], None] | None, label: str) -> None:
        """Run *callback* safely: a broken hook must never crash the pipeline."""
        if callback is None:
            return
        try:
            callback()
        except Exception:
            LOGGER.exception("sleep-gate: %s callback raised; continuing", label)

    def enter_sleep(self) -> dict[str, Any]:
        """Start dropping transcripts; defer physical sleep mid-sentence."""
        self.asleep = True
        self.sleep_count += 1
        if self._bot_speaking:
            # Let Reachy finish its goodbye before physically tucking down.
            self._pending_physical_sleep = True
            LOGGER.debug("sleep-gate: bot mid-sentence; deferring physical sleep")
        else:
            self._invoke_callback(self.on_sleep, "on_sleep")
        return {
            "status": "sleeping",
            "message": "Going to sleep now. Say 'Hey Reachy, wake up' whenever you want me back.",
        }

    def wake_up(self) -> bool:
        """Leave sleep mode; returns whether a sleep was actually ended."""
        if not self.asleep:
            return False
        self.asleep = False
        self._pending_physical_sleep = False
        self.wake_count += 1
        self._invoke_callback(self.on_wake, "on_wake")
        return True

    def get_stats(self) -> dict[str, Any]:
        return {
            "asleep": self.asleep,
            "dropped_while_asleep": self.dropped_while_asleep,
            "sleep_count": self.sleep_count,
            "wake_count": self.wake_count,
        }

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if self._pending_physical_sleep and self.asleep:
                # Goodbye sentence finished: physically tuck down now.
                self._pending_physical_sleep = False
                LOGGER.debug("sleep-gate: goodbye finished; going to physical sleep")
                self._invoke_callback(self.on_sleep, "on_sleep")
        if isinstance(frame, InterruptionFrame) and self._task_manager is None:
            # Standalone processors have no pipeline tasks or metrics to stop.
            pass
        else:
            await super().process_frame(frame, direction)
        if self.asleep and direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InterimTranscriptionFrame):
                self.dropped_while_asleep += 1
                LOGGER.debug("sleep-gate: dropped interim transcript while asleep")
                return
            if isinstance(frame, TranscriptionFrame):
                if is_wake_up_phrase(frame.text, wake_names=self.wake_names):
                    LOGGER.debug("sleep-gate: wake phrase heard; forwarding to LLM")
                    self.wake_up()
                    await self.push_frame(frame, direction)
                    return
                self.dropped_while_asleep += 1
                LOGGER.debug("sleep-gate: dropped transcript while asleep")
                return
        await self.push_frame(frame, direction)