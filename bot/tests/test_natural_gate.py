"""Tests for Stage 1 natural addressee gating (room cues + ignored-turn pruning)."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.aggregators.llm_context import LLMContext

from attention.doa_source import DoAReading, StaticDoAProvider
from attention.gaze_source import StaticGazeProvider
from attention.natural_gate import (
    RoomCueAnnotatorProcessor,
    prune_ignored_turn_from_context,
)
from attention.semantic_ignore import SemanticIgnoreProcessor


class CaptureProcessor(RoomCueAnnotatorProcessor):
    """Collect frames the processor pushes instead of forwarding them."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        self.sent.append(frame)


class CapturingIgnoreProcessor(SemanticIgnoreProcessor):
    """SemanticIgnoreProcessor whose pushes are captured, not queued."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        self.sent.append(frame)


class FakeClock:
    """Manually advanced monotonic clock for deterministic cue tests."""

    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


class ExplodingGazeProvider:
    def current_gaze(self):
        raise RuntimeError("camera offline")


class ExplodingDoAProvider:
    def current_doa(self):
        raise RuntimeError("DoA array offline")


class RecentDoAProvider:
    def __init__(self, reading):
        self.reading = reading
        self.recent_calls = 0

    def recent_speech_doa(self):
        self.recent_calls += 1
        return self.reading

    def current_doa(self):
        raise AssertionError("current_doa() should not be called")


class CurrentOnlyDoAProvider:
    def __init__(self, reading):
        self.reading = reading
        self.current_calls = 0

    def current_doa(self):
        self.current_calls += 1
        return self.reading


def transcript(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(
        text=text, user_id="user-1", timestamp="ts-1", language="en"
    )


class RoomCueAnnotationTests(unittest.IsolatedAsyncioTestCase):
    async def test_frontal_looking_transcript_is_annotated(self):
        gaze = StaticGazeProvider()
        gaze.set_looking(True)
        doa = StaticDoAProvider()
        doa.set_doa(angle_radians=math.pi / 2, speech_detected=True)
        processor = CaptureProcessor(gaze_provider=gaze, doa_provider=doa)

        await processor.process_frame(
            transcript("what do you think?"), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(len(processor.sent), 1)
        out = processor.sent[0]
        self.assertIsInstance(out, TranscriptionFrame)
        self.assertEqual(
            out.text, "[room: looking=yes, doa=frontal, engaged=never] what do you think?"
        )
        # Identity fields survive the annotation copy.
        self.assertEqual(out.user_id, "user-1")
        self.assertEqual(out.timestamp, "ts-1")
        self.assertEqual(out.language, "en")
        self.assertEqual(processor.annotated_count, 1)
        self.assertEqual(
            processor.get_stats(),
            {"annotated_count": 1, "last_engaged_ts": None},
        )

    async def test_bot_speaking_frame_updates_engagement(self):
        clock = FakeClock(100.0)
        processor = CaptureProcessor(clock=clock)

        await processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(processor.get_stats()["last_engaged_ts"], 100.0)

        clock.now = 103.0
        await processor.process_frame(transcript("hey robot"), FrameDirection.DOWNSTREAM)
        out = processor.sent[-1]
        self.assertEqual(
            out.text, "[room: looking=unknown, doa=unknown, engaged=3s_ago] hey robot"
        )

    async def test_mark_engaged_is_public_and_idempotent(self):
        clock = FakeClock(50.0)
        processor = CaptureProcessor(clock=clock)
        processor.mark_engaged()
        clock.now = 52.5
        self.assertEqual(processor.get_stats()["last_engaged_ts"], 50.0)
        await processor.process_frame(transcript("follow-up"), FrameDirection.DOWNSTREAM)
        self.assertIn("engaged=2.5s_ago", processor.sent[-1].text)

    async def test_provider_exceptions_degrade_to_unknown(self):
        processor = CaptureProcessor(
            gaze_provider=ExplodingGazeProvider(), doa_provider=ExplodingDoAProvider()
        )
        await processor.process_frame(transcript("hello there"), FrameDirection.DOWNSTREAM)

        self.assertEqual(len(processor.sent), 1)  # transcript not dropped
        self.assertEqual(
            processor.sent[0].text,
            "[room: looking=unknown, doa=unknown, engaged=never] hello there",
        )
        self.assertEqual(processor.annotated_count, 1)

    async def test_doa_without_speech_is_unknown(self):
        doa = StaticDoAProvider()
        doa.set_doa(angle_radians=math.pi / 2, speech_detected=False)
        processor = CaptureProcessor(doa_provider=doa)
        await processor.process_frame(transcript("side talk"), FrameDirection.DOWNSTREAM)
        self.assertIn("doa=unknown", processor.sent[0].text)

    async def test_recent_speech_doa_prefers_recent_reading(self):
        cases = [
            (DoAReading(speech_detected=True, is_frontal=True), "frontal"),
            (DoAReading(speech_detected=True, is_frontal=False), "off_axis"),
            (None, "unknown"),
            (DoAReading(speech_detected=False), "unknown"),
        ]
        for reading, cue in cases:
            with self.subTest(cue=cue, reading=reading):
                provider = RecentDoAProvider(reading)
                processor = CaptureProcessor(doa_provider=provider)
                await processor.process_frame(
                    transcript("hello"), FrameDirection.DOWNSTREAM
                )
                self.assertIn(f"doa={cue}", processor.sent[0].text)
                self.assertEqual(provider.recent_calls, 1)

    async def test_current_only_doa_provider_still_works(self):
        provider = CurrentOnlyDoAProvider(
            DoAReading(speech_detected=True, is_frontal=True)
        )
        processor = CaptureProcessor(doa_provider=provider)
        await processor.process_frame(transcript("hello"), FrameDirection.DOWNSTREAM)
        self.assertIn("doa=frontal", processor.sent[0].text)
        self.assertEqual(provider.current_calls, 1)

    async def test_blank_transcripts_pass_through_unannotated(self):
        processor = CaptureProcessor(gaze_provider=StaticGazeProvider())
        frame = transcript("   ")
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertIs(processor.sent[0], frame)
        self.assertEqual(processor.annotated_count, 0)

    async def test_other_frames_forwarded_untouched(self):
        processor = CaptureProcessor()
        interim = InterimTranscriptionFrame(
            text="hel", user_id="user-1", timestamp="ts-1", language="en"
        )
        interruption = InterruptionFrame()
        await processor.process_frame(interim, FrameDirection.DOWNSTREAM)
        await processor.process_frame(interruption, FrameDirection.DOWNSTREAM)
        self.assertIs(processor.sent[0], interim)
        self.assertIs(processor.sent[1], interruption)
        self.assertEqual(processor.annotated_count, 0)

    async def test_upstream_transcription_is_not_annotated(self):
        gaze = StaticGazeProvider()
        gaze.set_looking(True)
        processor = CaptureProcessor(gaze_provider=gaze)
        frame = transcript("background chatter")
        await processor.process_frame(frame, FrameDirection.UPSTREAM)
        self.assertIs(processor.sent[0], frame)
        self.assertEqual(processor.annotated_count, 0)

class ReachyIdleTimeoutTests(unittest.TestCase):
    def test_reachy_disables_default_timeout_and_preserves_custom(self):
        from main import _reachy_idle_timeout

        self.assertIsNone(_reachy_idle_timeout(None))
        self.assertIsNone(
            _reachy_idle_timeout(SimpleNamespace(pipeline_idle_timeout_secs=300.0))
        )
        self.assertEqual(
            _reachy_idle_timeout(SimpleNamespace(pipeline_idle_timeout_secs=45.0)),
            45.0,
        )


class PruneIgnoredTurnTests(unittest.TestCase):
    def test_trailing_user_message_alone_is_removed(self):
        # on_turn_ignored fires before the assistant aggregator appends.
        ctx = SimpleNamespace(
            messages=[
                {"role": "system", "content": "You are Reachy Mini."},
                {"role": "user", "content": "what do you think about the match?"},
                {"role": "assistant", "content": "The home side is pressing high!"},
                {"role": "user", "content": "[room: looking=no] quarterly earnings, analysts predict..."},
            ]
        )
        removed = prune_ignored_turn_from_context(ctx)
        self.assertEqual(removed, 1)
        self.assertEqual(
            [m["role"] for m in ctx.messages], ["system", "user", "assistant"]
        )

    def test_ignored_assistant_and_user_turn_are_removed(self):
        ctx = SimpleNamespace(
            messages=[
                {"role": "system", "content": "You are Reachy Mini."},
                {"role": "user", "content": "accepted question"},
                {"role": "assistant", "content": "accepted answer"},
                {"role": "user", "content": "podcast monologue about macroeconomics..."},
                {"role": "assistant", "content": "[IGNORE]"},
            ]
        )
        removed = prune_ignored_turn_from_context(ctx)
        self.assertEqual(removed, 2)
        self.assertEqual(
            [m["role"] for m in ctx.messages], ["system", "user", "assistant"]
        )
        self.assertEqual(ctx.messages[-1]["content"], "accepted answer")

    def test_case_insensitive_sentinel_and_leading_whitespace(self):
        ctx = SimpleNamespace(
            messages=[
                {"role": "user", "content": "tv talk"},
                {"role": "assistant", "content": "  [ignore] not for me"},
            ]
        )
        self.assertEqual(prune_ignored_turn_from_context(ctx), 2)
        self.assertEqual(ctx.messages, [])

    def test_empty_assistant_tail_is_treated_as_ignored(self):
        ctx = SimpleNamespace(
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "tv talk"},
                {"role": "assistant", "content": "   "},
            ]
        )
        self.assertEqual(prune_ignored_turn_from_context(ctx), 2)
        self.assertEqual([m["role"] for m in ctx.messages], ["system"])

    def test_accepted_tail_and_system_messages_are_intact(self):
        ctx = SimpleNamespace(
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "developer", "content": "dev instructions"},
                {"role": "user", "content": "normal question"},
                {"role": "assistant", "content": "normal answer"},
            ]
        )
        before = list(ctx.messages)
        self.assertEqual(prune_ignored_turn_from_context(ctx), 0)
        self.assertEqual(ctx.messages, before)

    def test_system_or_empty_context_returns_zero(self):
        self.assertEqual(prune_ignored_turn_from_context(SimpleNamespace(messages=[])), 0)
        self.assertEqual(
            prune_ignored_turn_from_context(
                SimpleNamespace(messages=[{"role": "system", "content": "sys"}])
            ),
            0,
        )
        self.assertEqual(prune_ignored_turn_from_context(SimpleNamespace()), 0)

    def test_real_llm_context_uses_set_messages(self):
        ctx = LLMContext(
            messages=[
                {"role": "system", "content": "You are Reachy Mini."},
                {"role": "user", "content": "accepted question"},
                {"role": "assistant", "content": "accepted answer"},
                {"role": "user", "content": "background TV podcast monologue"},
                {"role": "assistant", "content": "[IGNORE]"},
            ]
        )
        removed = prune_ignored_turn_from_context(ctx)
        self.assertEqual(removed, 2)
        self.assertEqual(
            [m["role"] for m in ctx.messages], ["system", "user", "assistant"]
        )


class EndToEndIgnoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_ignored_tv_turn_leaves_no_trace_in_context(self):
        ctx = LLMContext(messages=[{"role": "system", "content": "You are Reachy Mini."}])
        ctx.add_message({"role": "user", "content": "hey robot, what do you think?"})
        ctx.add_message({"role": "assistant", "content": "Looks fun! Want stats?"})

        pruned_counts = []
        ignore = CapturingIgnoreProcessor(
            on_turn_ignored=lambda: pruned_counts.append(
                prune_ignored_turn_from_context(ctx)
            )
        )

        # The TV monologue lands in the context, then the model replies with
        # the sentinel and SemanticIgnoreProcessor swallows the turn.
        ctx.add_message(
            {"role": "user", "content": "quarterly earnings call, revenue up twelve percent, the analysts predict growth..."}
        )
        ctx.add_message({"role": "assistant", "content": "[IGNORE]"})
        await ignore.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await ignore.process_frame(LLMTextFrame("[IGNORE]"), FrameDirection.DOWNSTREAM)
        await ignore.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

        self.assertEqual(ignore.get_stats(), {"ignored_turns": 1, "spoken_turns": 0})
        self.assertEqual(pruned_counts, [2])

        # The next real user turn must see zero TV vocabulary in memory.
        ctx.add_message({"role": "user", "content": "hey robot, can you dim the lights?"})
        memory = " ".join(str(m["content"]) for m in ctx.messages).lower()
        for tv_word in ("earnings", "revenue", "analysts", "ignore", "monologue"):
            self.assertNotIn(tv_word, memory)
        self.assertEqual(
            [m["role"] for m in ctx.messages],
            ["system", "user", "assistant", "user"],
        )
