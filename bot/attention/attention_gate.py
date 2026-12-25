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

from .gaze_source import GazeProvider

LOGGER = logging.getLogger(__name__)

DEFAULT_WAKE_NAMES = ("reachy", "hey reachy", "riki", "ricky", "richie", "reiki")


def contains_wake_name(
    text: str, wake_names: Sequence[str] = DEFAULT_WAKE_NAMES
) -> bool:
    """Return whether *text* contains a complete, case-insensitive wake name."""
    for name in wake_names:
        if name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE):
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
        engagement_window_secs: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.mode = mode
        self.wake_names = tuple(wake_names)
        self.gaze_provider = gaze_provider
        self.engagement_window_secs = engagement_window_secs
        self._clock = clock
        self._last_engaged_ts = float("-inf")
        self._accepted_count = 0
        self._dropped_count = 0
        self._wake_hits = 0
        self._gaze_hits = 0
        self._window_hits = 0

    def get_stats(self) -> dict:
        now = self._clock()
        return {
            "mode": self.mode,
            "accepted_count": self._accepted_count,
            "dropped_count": self._dropped_count,
            "wake_hits": self._wake_hits,
            "gaze_hits": self._gaze_hits,
            "window_hits": self._window_hits,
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
        if self.mode == "wake_or_gaze":
            accepted = has_wake or looking or in_window
        else:
            accepted = has_wake or (
                looking and (in_window or len(text.split()) >= 2)
            )
        self._gaze_hits += int(looking)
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
