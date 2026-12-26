"""Tests for the opt-in inline [IGNORE] addressee processor."""
from __future__ import annotations

import unittest

from pipecat.frames.frames import (
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from attention.semantic_ignore import (
    IGNORE_SENTINEL,
    SEMANTIC_IGNORE_INSTRUCTION,
    SemanticIgnoreProcessor,
    format_room_cues,
)


class CaptureProcessor(SemanticIgnoreProcessor):
    """Collect frames the processor pushes instead of forwarding them."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        self.sent.append(frame)


def spoken_texts(processor: CaptureProcessor) -> list[str]:
    return [f.text for f in processor.sent if isinstance(f, LLMTextFrame)]


class SemanticIgnoreTests(unittest.IsolatedAsyncioTestCase):
    async def _turn(self, processor: CaptureProcessor, chunks: list[str]) -> None:
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        for chunk in chunks:
            await processor.process_frame(LLMTextFrame(chunk), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    async def test_single_chunk_sentinel_is_swallowed(self):
        processor = CaptureProcessor()
        await self._turn(processor, [IGNORE_SENTINEL])
        self.assertEqual(spoken_texts(processor), [])
        self.assertEqual(processor.ignored_turns, 1)
        self.assertEqual(processor.spoken_turns, 0)
        self.assertEqual(processor.get_stats(), {"ignored_turns": 1, "spoken_turns": 0})

    async def test_split_sentinel_is_swallowed(self):
        processor = CaptureProcessor()
        await self._turn(processor, ["  [", "ig", "nore", "]", " extra"])
        self.assertEqual(spoken_texts(processor), [])
        self.assertEqual(processor.ignored_turns, 1)
        self.assertEqual(processor.spoken_turns, 0)

    async def test_normal_reply_streams_immediately(self):
        processor = CaptureProcessor()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("Sure"), FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), ["Sure"])  # not held until turn end
        await processor.process_frame(LLMTextFrame(" thing!"), FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), ["Sure", " thing!"])
        await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        self.assertEqual(processor.spoken_turns, 1)
        self.assertEqual(processor.ignored_turns, 0)

    async def test_bracketed_non_sentinel_flushes(self):
        processor = CaptureProcessor()
        await self._turn(processor, ["[ac", "tually]", " yes"])
        self.assertEqual(spoken_texts(processor)[0], "[ac")
        self.assertEqual("".join(spoken_texts(processor)), "[actually] yes")
        self.assertEqual(processor.spoken_turns, 1)
        self.assertEqual(processor.ignored_turns, 0)

    async def test_turn_boundaries_reset_state(self):
        processor = CaptureProcessor()
        await self._turn(processor, [IGNORE_SENTINEL])  # ignored turn
        await self._turn(processor, ["Hello ", "there"])  # spoken turn
        # interrupted mid-stream while still undecided
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("[IG"), FrameDirection.DOWNSTREAM)
        interruption = InterruptionFrame()
        await processor.process_frame(interruption, FrameDirection.DOWNSTREAM)
        self.assertIn(interruption, processor.sent)
        await self._turn(processor, ["[ignore]"])  # ignored turn, lowercase
        self.assertEqual(spoken_texts(processor), ["Hello ", "there"])
        self.assertEqual(processor.ignored_turns, 2)
        self.assertEqual(processor.spoken_turns, 1)

    async def test_tail_buffer_flushed_at_turn_end(self):
        processor = CaptureProcessor()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("["), FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), [])  # still undecided, held
        end = LLMFullResponseEndFrame()
        await processor.process_frame(end, FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), ["["])
        self.assertIs(processor.sent[-1], end)  # end frame forwarded after flush
        self.assertEqual(processor.spoken_turns, 1)

    async def test_on_turn_ignored_callback(self):
        calls = []
        processor = CaptureProcessor(on_turn_ignored=lambda: calls.append(1))
        await self._turn(processor, [IGNORE_SENTINEL])
        self.assertEqual(calls, [1])

    def test_instruction_mentions_sentinel(self):
        self.assertIn(IGNORE_SENTINEL, SEMANTIC_IGNORE_INSTRUCTION)
        self.assertTrue(SEMANTIC_IGNORE_INSTRUCTION.strip())

    def test_instruction_mentions_camera_looking_cue(self):
        self.assertIn("looking=yes", SEMANTIC_IGNORE_INSTRUCTION)
        self.assertIn("camera", SEMANTIC_IGNORE_INSTRUCTION)


class FormatRoomCuesTests(unittest.TestCase):
    def test_known_cues_are_compact_and_deterministic(self):
        self.assertEqual(
            format_room_cues(looking=True, frontal_doa=True, engaged_secs_ago=4.0),
            "[room: looking=yes, doa=frontal, engaged=4s_ago]",
        )
        self.assertEqual(
            format_room_cues(looking=False, frontal_doa=False, engaged_secs_ago=None),
            "[room: looking=no, doa=off_axis, engaged=never]",
        )

    def test_unknown_cues(self):
        self.assertEqual(
            format_room_cues(),
            "[room: looking=unknown, doa=unknown, engaged=never]",
        )
        self.assertEqual(
            format_room_cues(engaged_secs_ago=12.5),
            "[room: looking=unknown, doa=unknown, engaged=12.5s_ago]",
        )


if __name__ == "__main__":
    unittest.main()
