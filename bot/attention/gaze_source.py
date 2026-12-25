"""Gaze providers used by the attention gate.

The daemon provider is deliberately synchronous from the processor's point of
view.  Refreshes are throttled and all network failures degrade to "no face".
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class GazeReading:
    face_detected: bool = False
    looking_at_robot: bool = False
    x: float | None = None
    y: float | None = None
    timestamp: float = 0.0


class GazeProvider(Protocol):
    def current_gaze(self) -> GazeReading:
        """Return the most recent gaze reading."""


class StaticGazeProvider(GazeProvider):
    """Deterministic provider useful for tests and offline pipelines."""

    def __init__(self) -> None:
        self._reading = GazeReading()

    def set_looking(
        self, looking: bool, face_detected: bool | None = None
    ) -> None:
        detected = looking if face_detected is None else face_detected
        self._reading = GazeReading(
            face_detected=detected,
            looking_at_robot=looking,
            x=0.0 if detected else None,
            y=0.0 if detected else None,
        )

    def current_gaze(self) -> GazeReading:
        return self._reading


class ReachyDaemonGazeProvider(GazeProvider):
    """Read Reachy daemon face-target data with a throttled HTTP refresh."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        *,
        max_age_s: float = 0.5,
        timeout: float = 0.5,
        max_offset: float = 0.45,
        http_client: object | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.host = host
        self.port = port
        self.max_age_s = max_age_s
        self.timeout = timeout
        self.max_offset = max_offset
        self.url = f"http://{host}:{port}/api/daemon/status"
        self._http_client = http_client
        self._clock = clock
        self._last_poll = float("-inf")
        self._last_reading = GazeReading()

    def _request_status(self) -> dict:
        if self._http_client is None:
            import httpx

            response = httpx.get(self.url, timeout=self.timeout)
        elif hasattr(self._http_client, "get"):
            response = self._http_client.get(self.url, timeout=self.timeout)
        else:
            response = self._http_client(self.url, timeout=self.timeout)  # type: ignore[operator]

        if isinstance(response, dict):
            return response
        if hasattr(response, "raise_for_status"):
            response.raise_for_status()
        elif getattr(response, "status_code", 200) >= 400:
            raise RuntimeError("gaze daemon returned an HTTP error")
        if hasattr(response, "json"):
            return response.json()
        import json

        return json.loads(response.text)

    def _reading_from_status(self, status: dict, now: float) -> GazeReading:
        target = status.get("face_target") or {}
        detected = bool(target.get("detected", False))
        x = target.get("x")
        y = target.get("y")
        try:
            x = float(x) if x is not None else None
            y = float(y) if y is not None else None
        except (TypeError, ValueError):
            x = y = None
        within_box = (x is None or abs(x) <= self.max_offset) and (
            y is None or abs(y) <= self.max_offset
        )
        ts = target.get("ts")
        try:
            timestamp = float(ts) if ts is not None else now
        except (TypeError, ValueError):
            timestamp = now
        return GazeReading(detected, detected and within_box, x, y, timestamp)

    def current_gaze(self) -> GazeReading:
        now = self._clock()
        if now - self._last_poll >= self.max_age_s:
            self._last_poll = now
            try:
                status = self._request_status()
                self._last_reading = self._reading_from_status(status, now)
            except Exception:
                self._last_reading = GazeReading()
        return self._last_reading
