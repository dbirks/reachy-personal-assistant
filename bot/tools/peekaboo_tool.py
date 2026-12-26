"""Bounded, playful head motion and speech for a game of peekaboo."""

from __future__ import annotations

import asyncio
import inspect
import random
from collections.abc import Awaitable, Callable
from typing import Any


PEEKABOO_PHRASES: tuple[str, ...] = (
    "Peekaboo!",
    "Peekaboo! I see you!",
    "Boo! There you are!",
    "Peekaboo! Found you!",
    "Peekaboo! Gotcha!",
    "Peekaboo! Who's there?",
)
PEEKABOO_YAW_ANGLES: tuple[float, ...] = (-18.0, 0.0, 18.0, -12.0, 12.0)
PEEKABOO_ROLL_ANGLES: tuple[float, ...] = (-10.0, 0.0, 10.0, -6.0, 6.0)


class PeekabooGame:
    """Play several synchronized hide, suspense, pop, and speak rounds."""

    def __init__(
        self,
        *,
        reachy_service: Any,
        speak: Callable[[str, str, int], Awaitable[None]] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._reachy_service = reachy_service
        self._speak = speak
        self._sleep_fn = sleep_fn
        self._rng = rng if rng is not None else random.Random()

    async def _queue_motion(self, name: str, **kwargs: Any) -> None:
        """Queue a service motion when available, supporting async test doubles."""
        queue = getattr(self._reachy_service, name, None)
        if callable(queue):
            result = queue(**kwargs)
            if inspect.isawaitable(result):
                await result

    async def play(self, *, rounds: int | None = None) -> dict[str, Any]:
        if getattr(self._reachy_service, "_sleeping", False):
            return {"status": "error", "error": "Reachy is sleeping."}

        if rounds is None:
            num_rounds = self._rng.randint(3, 5)
        else:
            num_rounds = max(1, min(6, int(rounds)))

        phrases = list(PEEKABOO_PHRASES)
        hide_yaws = list(PEEKABOO_YAW_ANGLES)
        pop_yaws = list(PEEKABOO_YAW_ANGLES)
        pop_rolls = list(PEEKABOO_ROLL_ANGLES)
        emotions = ["happy", "surprised"]
        for values in (phrases, hide_yaws, pop_yaws, pop_rolls, emotions):
            self._rng.shuffle(values)

        played_phrases: list[str] = []
        try:
            for index in range(num_rounds):
                phrase = phrases[index % len(phrases)]
                hide_yaw = hide_yaws[index % len(hide_yaws)]
                pop_yaw = pop_yaws[index % len(pop_yaws)]
                pop_roll = pop_rolls[index % len(pop_rolls)]
                if num_rounds >= 3 and index == num_rounds // 2:
                    # A middle-round extreme peek adds a playful wide reveal.
                    pop_yaw = self._rng.choice((-18.0, 18.0))

                await self._queue_motion(
                    "queue_peekaboo_hide", yaw_deg=hide_yaw, duration=0.55
                )
                suspense_s = self._rng.uniform(0.55, 1.15)
                await self._sleep_fn(0.55 + suspense_s)
                await self._queue_motion(
                    "queue_peekaboo_pop",
                    yaw_deg=pop_yaw,
                    roll_deg=pop_roll,
                    duration=0.35,
                )
                emotion = emotions[index % len(emotions)]
                if self._speak is not None:
                    await self._speak(phrase, emotion, 1)
                played_phrases.append(phrase)
                after_pop_s = self._rng.uniform(1.6, 2.1)
                await self._sleep_fn(after_pop_s)
        finally:
            await self._queue_motion("queue_peekaboo_neutral", duration=0.5)

        return {
            "status": "completed",
            "rounds": num_rounds,
            "phrases": played_phrases,
            "message": (
                f"Played {num_rounds} rounds of peekaboo! Wrap up with a short "
                "cheerful line asking if they want to play again."
            ),
        }
