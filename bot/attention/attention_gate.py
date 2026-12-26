"""Filter transcript frames so the assistant only answers addressed speech."""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Literal, Sequence

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .doa_source import DoAProvider
from .gaze_source import GazeProvider

LOGGER = logging.getLogger(__name__)

DEFAULT_WAKE_NAMES = (
    "reachy",
    "hey reachy",
    "riki",
    "ricky",
    "richie",
    "ritchie",
    "richy",
    "reiki",
    "reechy",
    "reach you",
)

#: Runs of characters that are not word characters act as wake-name separators.
_NON_WORD_RUN = re.compile(r"[^0-9a-z]+")


def _normalize_for_wake(text: str) -> str:
    """Lowercase *text* and collapse punctuation/whitespace into single spaces.

    ASR often inserts punctuation where a wake name was split across words
    (e.g. ``"Reach, you can hear me?"`` for ``"Reachy ..."`` or the alias
    ``"reach you"``), so matching happens on this normalized form.
    """
    return _NON_WORD_RUN.sub(" ", text.lower()).strip()


def contains_wake_name(
    text: str, wake_names: Sequence[str] = DEFAULT_WAKE_NAMES
) -> bool:
    """Return whether *text* contains a complete, case-insensitive wake name.

    Punctuation between words is treated as a word separator, so multi-word
    aliases such as ``"reach you"`` match ``"Reach, you can hear me?"``.
    """
    normalized = _normalize_for_wake(text)
    for name in wake_names:
        needle = _normalize_for_wake(name)
        if needle and re.search(
            r"(?<!\w)" + re.escape(needle) + r"(?!\w)", normalized, re.IGNORECASE
        ):
            return True
    return False


class AttentionGateProcessor(FrameProcessor):
    """Gate downstream transcripts using wake words, gaze, and engagement."""

    def __init__(
        self,
        *,
        mode: Literal["open", "wake_or_gaze", "wake_only", "conference"] = "open",
        wake_names: Sequence[str] = DEFAULT_WAKE_NAMES,
        gaze_provider: GazeProvider | None = None,
        doa_provider: DoAProvider | None = None,
        engagement_window_secs: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.mode = mode
        self.wake_names = tuple(wake_names)
        self.gaze_provider = gaze_provider
        self.doa_provider = doa_provider
        self.engagement_window_secs = engagement_window_secs
        self._clock = clock
        self._last_engaged_ts = float("-inf")
        self._accepted_count = 0
        self._dropped_count = 0
        self._wake_hits = 0
        self._gaze_hits = 0
        self._window_hits = 0
        self._doa_rejected_count = 0

    def get_stats(self) -> dict:
        now = self._clock()
        return {
            "mode": self.mode,
            "accepted_count": self._accepted_count,
            "dropped_count": self._dropped_count,
            "wake_hits": self._wake_hits,
            "gaze_hits": self._gaze_hits,
            "window_hits": self._window_hits,
            "doa_rejected_count": self._doa_rejected_count,
            "is_engaged": now - self._last_engaged_ts <= self.engagement_window_secs,
        }

    def _should_forward(self, text: str, now: float) -> bool:
        has_wake = contains_wake_name(text, self.wake_names)
        if self.mode == "open":
            return True

        in_window = now - self._last_engaged_ts <= self.engagement_window_secs
        self._wake_hits += int(has_wake)
        self._window_hits += int(in_window)
        if self.mode == "wake_only":
            return has_wake or in_window

        looking = (
            self.gaze_provider.current_gaze().looking_at_robot
            if self.gaze_provider is not None
            else False
        )
        self._gaze_hits += int(looking)
        doa = None
        if self.doa_provider is not None:
            try:
                doa = self.doa_provider.current_doa()
            except Exception:
                # A provider failure must not take down transcript processing.
                doa = None
        if (
            doa is not None
            and doa.speech_detected
            and not doa.is_frontal
            and not has_wake
            and not in_window
        ):
            self._doa_rejected_count += 1
            return False
        frontal_confirmation = bool(doa is not None and doa.is_frontal and looking)
        if self.mode == "wake_or_gaze":
            accepted = has_wake or looking or in_window or frontal_confirmation
        else:
            accepted = has_wake or frontal_confirmation or (
                looking and (in_window or len(text.split()) >= 2)
            )
        return accepted

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            now = self._clock()
            if self._should_forward(frame.text, now):
                self._last_engaged_ts = now
                self._accepted_count += 1
                await self.push_frame(frame, direction)
            else:
                self._dropped_count += 1
                LOGGER.debug("Dropping unaddressed transcript")
            return
        await self.push_frame(frame, direction)
