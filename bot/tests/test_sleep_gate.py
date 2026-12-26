"""Tests for the sleep gate processor and explicit wake-up phrase matcher."""
from __future__ import annotations

import unittest

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from attention.sleep_gate import (
    SLEEP_WAKE_NAMES,
    WAKE_VERBS,
    SleepGateProcessor,
    is_wake_up_phrase,
)


class CaptureProcessor(SleepGateProcessor):
    """SleepGateProcessor whose pushes are captured, not queued."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        self.sent.append((frame, direction))


def transcript(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(
        text=text, user_id="user-1", timestamp="ts-1", language="en"
    )


def interim(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(
        text=text, user_id="user-1", timestamp="ts-1", language="en"
    )


def downstream(processor: CaptureProcessor):
    return [f for f, d in processor.sent if d == FrameDirection.DOWNSTREAM]


class WakeUpPhraseTests(unittest.TestCase):
    def test_explicit_wake_phrases_match(self):
        for text in (
            "Hey Reachy, wake up",
            "Hey Ritsy, wake up!",
            "Reach, you wake up",
            "Wake up robot",
            "Richie, are you awake?",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_wake_up_phrase(text))

    def test_name_without_verb_rejected(self):
        self.assertFalse(is_wake_up_phrase("hey robot"))
        self.assertFalse(is_wake_up_phrase("I like robots"))

    def test_verb_without_name_rejected(self):
        self.assertFalse(is_wake_up_phrase("wake up everyone"))
        self.assertFalse(is_wake_up_phrase("Time to wake up, YouTube!"))

    def test_background_youtube_chatter_rejected(self):
        self.assertFalse(is_wake_up_phrase("YouTube video about robots"))

    def test_empty_text_rejected(self):
        self.assertFalse(is_wake_up_phrase(""))
        self.assertFalse(is_wake_up_phrase("   "))

    def test_custom_wake_names(self):
        # Custom list replaces the default: "reachy" no longer matches.
        self.assertFalse(is_wake_up_phrase("Hey Reachy, wake up", wake_names=("jarvis",)))
        self.assertTrue(
            is_wake_up_phrase("Hey Reachy, wake up", wake_names=("reachy",))
        )
        self.assertTrue(
            is_wake_up_phrase("Jarvis, wake up", wake_names=("jarvis",))
        )

    def test_constants_are_lowercase_and_clean(self):
        for name in (*SLEEP_WAKE_NAMES, *WAKE_VERBS):
            self.assertEqual(name, name.lower())
            self.assertNotIn(",", name)


class AwakePassthroughTests(unittest.IsolatedAsyncioTestCase):
    async def test_transcripts_pass_through_untouched_while_awake(self):
        processor = CaptureProcessor()
        final = transcript("what is the weather like?")
        partial = interim("what is the wea")
        await processor.process_frame(final, FrameDirection.DOWNSTREAM)
        await processor.process_frame(partial, FrameDirection.DOWNSTREAM)

        self.assertEqual(len(processor.sent), 2)
        self.assertIs(processor.sent[0][0], final)
        self.assertIs(processor.sent[1][0], partial)
        self.assertEqual(processor.dropped_while_asleep, 0)
        self.assertFalse(processor.asleep)

    async def test_wake_phrase_passes_while_awake_without_counting_wake(self):
        processor = CaptureProcessor()
        frame = transcript("Hey Reachy, wake up")
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertIs(processor.sent[0][0], frame)
        self.assertEqual(processor.wake_count, 0)


class AsleepDropTests(unittest.IsolatedAsyncioTestCase):
    async def test_background_transcripts_dropped_until_wake_phrase(self):
        wake_calls = []
        processor = CaptureProcessor(on_wake=lambda: wake_calls.append("wake"))
        result = processor.enter_sleep()
        self.assertTrue(processor.asleep)
        self.assertEqual(processor.sleep_count, 1)
        self.assertEqual(result["status"], "sleeping")
        self.assertIn("Hey Reachy, wake up", result["message"])

        # YouTube noise: finals and interims are dropped before the aggregator.
        await processor.process_frame(
            transcript("and the heroes fought the dragon"), FrameDirection.DOWNSTREAM
        )
        await processor.process_frame(interim("and the he"), FrameDirection.DOWNSTREAM)
        await processor.process_frame(
            transcript("subscribe and hit the bell"), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(processor.dropped_while_asleep, 3)
        self.assertEqual(processor.sent, [])  # nothing pushed downstream

        # Explicit wake phrase wakes the gate and is forwarded to the LLM.
        wake_frame = transcript("Hey Richie, wake up")
        await processor.process_frame(wake_frame, FrameDirection.DOWNSTREAM)
        self.assertEqual(wake_calls, ["wake"])
        self.assertFalse(processor.asleep)
        self.assertEqual(processor.wake_count, 1)
        self.assertEqual(processor.dropped_while_asleep, 3)  # wake frame not dropped
        self.assertEqual(len(downstream(processor)), 1)
        self.assertIs(processor.sent[0][0], wake_frame)

        # After waking, transcripts flow normally again.
        after = transcript("what time is it?")
        await processor.process_frame(after, FrameDirection.DOWNSTREAM)
        self.assertIs(processor.sent[1][0], after)
        self.assertEqual(processor.dropped_while_asleep, 3)

    async def test_name_or_verb_alone_does_not_wake(self):
        processor = CaptureProcessor()
        processor.enter_sleep()
        for text in ("hey robot", "wake up everyone", "YouTube video about robots"):
            await processor.process_frame(transcript(text), FrameDirection.DOWNSTREAM)
        self.assertTrue(processor.asleep)
        self.assertEqual(processor.wake_count, 0)
        self.assertEqual(processor.dropped_while_asleep, 3)
        self.assertEqual(processor.sent, [])

    async def test_upstream_frames_pass_while_asleep(self):
        processor = CaptureProcessor()
        processor.enter_sleep()
        frame = transcript("background chatter")
        await processor.process_frame(frame, FrameDirection.UPSTREAM)
        self.assertEqual(processor.sent, [(frame, FrameDirection.UPSTREAM)])
        self.assertEqual(processor.dropped_while_asleep, 0)

    async def test_other_frames_forwarded_while_asleep(self):
        processor = CaptureProcessor()
        processor.enter_sleep()
        interruption = InterruptionFrame()
        await processor.process_frame(interruption, FrameDirection.DOWNSTREAM)
        self.assertEqual(processor.sent, [(interruption, FrameDirection.DOWNSTREAM)])
        self.assertEqual(processor.dropped_while_asleep, 0)

    async def test_stats_and_double_sleep_wake(self):
        processor = CaptureProcessor()
        self.assertEqual(processor.wake_up(), False)  # not asleep: no-op
        processor.enter_sleep()
        processor.enter_sleep()  # idempotent-ish: counts each request
        self.assertEqual(processor.sleep_count, 2)
        self.assertTrue(processor.wake_up())
        self.assertEqual(processor.wake_up(), False)
        self.assertEqual(
            processor.get_stats(),
            {
                "asleep": False,
                "dropped_while_asleep": 0,
                "sleep_count": 2,
                "wake_count": 1,
            },
        )


class DeferredPhysicalSleepTests(unittest.IsolatedAsyncioTestCase):
    async def test_on_sleep_deferred_until_bot_stops_speaking(self):
        calls = []
        processor = CaptureProcessor(
            on_sleep=lambda: calls.append("sleep"),
            on_wake=lambda: calls.append("wake"),
        )
        await processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        processor.enter_sleep()

        # Bot is mid-goodbye: physical sleep deferred, but transcripts blocked.
        self.assertEqual(calls, [])
        self.assertTrue(processor._pending_physical_sleep)
        await processor.process_frame(
            transcript("okay then bye"), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(processor.dropped_while_asleep, 1)
        self.assertEqual(calls, [])

        # Goodbye finished: now physically tuck down.
        await processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(calls, ["sleep"])
        self.assertFalse(processor._pending_physical_sleep)

        # Wake phrase still works and cancels any pending physical sleep.
        await processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        processor.enter_sleep()
        await processor.process_frame(
            transcript("Hey Reachy, wake up"), FrameDirection.DOWNSTREAM
        )
        self.assertFalse(processor.asleep)
        self.assertEqual(calls, ["sleep", "wake"])  # no second physical sleep
        await processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(calls, ["sleep", "wake"])

    async def test_on_sleep_fires_immediately_when_bot_not_speaking(self):
        calls = []
        processor = CaptureProcessor(on_sleep=lambda: calls.append("sleep"))
        await processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        processor.enter_sleep()
        self.assertEqual(calls, ["sleep"])


class CallbackExceptionSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_failing_callbacks_never_crash_the_pipeline(self):
        def boom():
            raise RuntimeError("robot hardware offline")

        processor = CaptureProcessor(on_sleep=boom, on_wake=boom)
        processor.enter_sleep()  # must not raise
        self.assertTrue(processor.asleep)

        frame = transcript("Hey Reachy, wake up")
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertFalse(processor.asleep)
        self.assertIs(processor.sent[0][0], frame)

        # Deferred callback path is safe too.
        await processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        processor.enter_sleep()  # mid-speech -> deferred boom()
        await processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        # Still asleep and still processing frames: the exception was swallowed.
        self.assertTrue(processor.asleep)
        self.assertEqual(processor.get_stats()["sleep_count"], 2)

    async def test_missing_callbacks_are_allowed(self):
        processor = CaptureProcessor()
        processor.enter_sleep()
        self.assertTrue(processor.asleep)
        await processor.process_frame(
            transcript("Hey Richie, wake up"), FrameDirection.DOWNSTREAM
        )
        self.assertFalse(processor.asleep)


if __name__ == "__main__":
    unittest.main()