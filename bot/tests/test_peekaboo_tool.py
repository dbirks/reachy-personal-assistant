"""Offline tests for synchronized, cancellation-safe peekaboo motion."""

from __future__ import annotations

import asyncio
import random
import unittest

from tools.peekaboo_tool import PeekabooGame


class FakeReachy:
    def __init__(self, events: list, *, sleeping: bool = False) -> None:
        self._sleeping = sleeping
        self._events = events

    def queue_peekaboo_hide(self, **kwargs) -> None:
        self._events.append(("hide", kwargs))

    def queue_peekaboo_pop(self, **kwargs) -> None:
        self._events.append(("pop", kwargs))

    def queue_peekaboo_neutral(self, **kwargs) -> None:
        self._events.append(("neutral", kwargs))


class PeekabooGameTests(unittest.IsolatedAsyncioTestCase):
    def make_game(self, events: list, *, sleeping: bool = False, seed: int = 7):
        service = FakeReachy(events, sleeping=sleeping)

        async def sleep_fn(duration: float) -> None:
            events.append(("sleep", {"duration": duration}))

        async def speak_fn(phrase: str, emotion: str, level: int) -> None:
            events.append(
                (
                    "speak",
                    {"phrase": phrase, "emotion": emotion, "level": level},
                )
            )

        game = PeekabooGame(
            reachy_service=service,
            speak=speak_fn,
            sleep_fn=sleep_fn,
            rng=random.Random(seed),
        )
        return game, service

    async def test_default_rounds_order_and_no_repeated_phrases(self) -> None:
        events = []
        game, _ = self.make_game(events)
        result = await game.play()

        self.assertEqual(result["status"], "completed")
        self.assertGreaterEqual(result["rounds"], 3)
        self.assertLessEqual(result["rounds"], 5)
        self.assertEqual(len(result["phrases"]), result["rounds"])
        self.assertEqual(len(set(result["phrases"])), result["rounds"])
        self.assertEqual(events[-1], ("neutral", {"duration": 0.5}))

        round_events = events[:-1]
        self.assertEqual(len(round_events), result["rounds"] * 5)
        for index in range(result["rounds"]):
            chunk = round_events[index * 5 : (index + 1) * 5]
            self.assertEqual(
                [event[0] for event in chunk],
                ["hide", "sleep", "pop", "speak", "sleep"],
            )
            self.assertEqual(chunk[0][1]["duration"], 0.55)
            self.assertGreaterEqual(chunk[1][1]["duration"], 1.10)
            self.assertLessEqual(chunk[1][1]["duration"], 1.70)
            self.assertEqual(chunk[2][1]["duration"], 0.35)
            self.assertEqual(chunk[3][1]["level"], 1)
            self.assertIn(chunk[3][1]["emotion"], {"happy", "surprised"})
            self.assertGreaterEqual(chunk[4][1]["duration"], 1.6)
            self.assertLessEqual(chunk[4][1]["duration"], 2.1)

    async def test_explicit_rounds_are_clamped(self) -> None:
        for requested, expected in ((0, 1), (1, 1), (4, 4), (6, 6), (20, 6)):
            with self.subTest(requested=requested):
                events = []
                game, _ = self.make_game(events)
                result = await game.play(rounds=requested)
                self.assertEqual(result["rounds"], expected)
                self.assertEqual(
                    len([event for event in events if event[0] == "hide"]), expected
                )

    async def test_angles_and_suspense_vary_within_bounds(self) -> None:
        events = []
        game, _ = self.make_game(events, seed=19)
        await game.play(rounds=6)

        hides = [event[1] for event in events if event[0] == "hide"]
        pops = [event[1] for event in events if event[0] == "pop"]
        sleeps = [event[1]["duration"] for event in events if event[0] == "sleep"]
        suspense = sleeps[0::2]
        self.assertGreater(len({hide["yaw_deg"] for hide in hides}), 1)
        self.assertGreater(len({pop["yaw_deg"] for pop in pops}), 1)
        self.assertGreater(len({pop["roll_deg"] for pop in pops}), 1)
        self.assertGreater(len(set(suspense)), 1)
        self.assertTrue(all(-18.0 <= hide["yaw_deg"] <= 18.0 for hide in hides))
        self.assertTrue(all(-18.0 <= pop["yaw_deg"] <= 18.0 for pop in pops))
        self.assertTrue(all(-10.0 <= pop["roll_deg"] <= 10.0 for pop in pops))
        self.assertTrue(any(abs(pop["yaw_deg"]) == 18.0 for pop in pops))

    async def test_sleeping_guard_does_not_start_game(self) -> None:
        events = []
        game, _ = self.make_game(events, sleeping=True)
        result = await game.play()
        self.assertEqual(
            result, {"status": "error", "error": "Reachy is sleeping."}
        )
        self.assertEqual(events, [])

    async def test_cancellation_returns_to_neutral(self) -> None:
        events = []
        service = FakeReachy(events)
        started = asyncio.Event()
        blocker = asyncio.Event()

        async def cancellable_sleep(duration: float) -> None:
            events.append(("sleep", {"duration": duration}))
            started.set()
            await blocker.wait()

        game = PeekabooGame(
            reachy_service=service,
            sleep_fn=cancellable_sleep,
            rng=random.Random(3),
        )
        task = asyncio.create_task(game.play(rounds=3))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(
            [event[0] for event in events], ["hide", "sleep", "neutral"]
        )
        self.assertEqual(events[-1], ("neutral", {"duration": 0.5}))
