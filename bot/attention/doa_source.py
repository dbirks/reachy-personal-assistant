"""Safe Direction-of-Arrival readings for the Reachy Mini microphone array.

The Reachy SDK reports ``0`` radians to the left, ``pi/2`` at the forward
axis, and ``pi`` to the right.  Hardware access is lazy so importing or
constructing this module never requires a USB device.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol


LOGGER = logging.getLogger(__name__)


@dataclass
class DoAReading:
    angle_radians: float | None = None
    speech_detected: bool = False
    is_frontal: bool = False
    timestamp: float = 0.0


class DoAProvider(Protocol):
    def current_doa(self) -> DoAReading:
        """Return the most recent direction-of-arrival reading."""


class StaticDoAProvider(DoAProvider):
    """Deterministic provider for offline pipelines and unit tests."""

    def __init__(
        self,
        reading: DoAReading | None = None,
        speech_hold_secs: float = 2.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.reading = reading or DoAReading()
        self.speech_hold_secs = float(speech_hold_secs)
        self._clock = clock
        self._last_speech_reading: DoAReading | None = None

    def set_reading(self, reading: DoAReading) -> None:
        self.reading = reading

    def set_doa(
        self,
        angle_radians: float | None = None,
        speech_detected: bool = False,
        *,
        max_frontal_rad: float = math.radians(40),
    ) -> None:
        frontal = bool(
            speech_detected
            and angle_radians is not None
            and math.isfinite(angle_radians)
            and _angle_distance(angle_radians, math.pi / 2) <= max_frontal_rad
        )
        self.reading = DoAReading(
            angle_radians=angle_radians,
            speech_detected=speech_detected,
            is_frontal=frontal,
            timestamp=self._clock(),
        )

    def current_doa(self) -> DoAReading:
        reading = self.reading
        if (
            reading.speech_detected
            and reading.angle_radians is not None
            and math.isfinite(reading.angle_radians)
        ):
            self._last_speech_reading = reading
        return reading

    def recent_speech_doa(self, max_age_s: float | None = None) -> DoAReading:
        """Return live speech, or a recently observed speech-active reading."""
        current = self.current_doa()
        if current.speech_detected:
            return current
        last = self._last_speech_reading
        hold = self.speech_hold_secs if max_age_s is None else max_age_s
        if last is not None and self._clock() - last.timestamp <= hold:
            return last
        return current


def _angle_distance(angle: float, forward: float) -> float:
    """Shortest absolute angular distance, including wrapped angles."""
    return abs((angle - forward + math.pi) % (2.0 * math.pi) - math.pi)


class ReachyDoAProvider(DoAProvider):
    """Read ``reachy_mini.media.audio_doa.AudioDoA`` without leaking failures.

    ``doa_reader`` may be an ``AudioDoA``-like object with ``get_DoA()`` or a
    zero-argument callable returning ``(angle_radians, speech_detected)``.
    """

    def __init__(
        self,
        doa_reader: Any | None = None,
        max_frontal_rad: float = math.radians(40),
        clock: Callable[[], float] = time.monotonic,
        speech_hold_secs: float = 2.5,
    ) -> None:
        self._lock = threading.RLock()
        self._reader = doa_reader
        self._owns_reader = doa_reader is None
        self._failed = False
        self.max_frontal_rad = float(max_frontal_rad)
        self._clock = clock
        self.speech_hold_secs = float(speech_hold_secs)
        self._last_speech_reading: DoAReading | None = None

    def _get_reader(self) -> Any | None:
        with self._lock:
            if self._reader is not None:
                return self._reader
            if self._failed:
                return None
            try:
                from reachy_mini.media.audio_doa import AudioDoA

                self._reader = AudioDoA()
            except Exception as exc:
                self._failed = True
                LOGGER.warning(
                    "Reachy DoA unavailable; could not open AudioDoA: %s", exc
                )
                return None
            return self._reader

    def close(self) -> None:
        """Release the USB reader; safe to call more than once."""
        with self._lock:
            self._last_speech_reading = None
            reader, self._reader = self._reader, None
            self._failed = True
            if reader is not None:
                close = getattr(reader, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

    def current_doa(self) -> DoAReading:
        with self._lock:
            reader = self._get_reader()
            if reader is None:
                return DoAReading()
            try:
                if not getattr(reader, "available", True):
                    self.close()
                    return DoAReading()
                get_reading = getattr(reader, "get_DoA", None)
                result = get_reading() if callable(get_reading) else reader()
                if result is None:
                    self.close()
                    return DoAReading()
                angle_value, speech_value = result
                angle = float(angle_value) if angle_value is not None else None
                speech = bool(speech_value)
                frontal = bool(
                    speech
                    and angle is not None
                    and math.isfinite(angle)
                    and _angle_distance(angle, math.pi / 2) <= self.max_frontal_rad
                )
                reading = DoAReading(angle, speech, frontal, self._clock())
                if speech and angle is not None and math.isfinite(angle):
                    self._last_speech_reading = reading
                return reading
            except Exception:
                self.close()
                return DoAReading()

    def recent_speech_doa(self, max_age_s: float | None = None) -> DoAReading:
        """Return live speech, or a recently observed speech-active reading."""
        with self._lock:
            current = self.current_doa()
            if current.speech_detected:
                return current
            last = self._last_speech_reading
            hold = self.speech_hold_secs if max_age_s is None else max_age_s
            if last is not None and self._clock() - last.timestamp <= hold:
                return last
            return current


__all__ = [
    "DoAReading",
    "DoAProvider",
    "StaticDoAProvider",
    "ReachyDoAProvider",
]
