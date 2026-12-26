"""Offline tests for mid-turn Caesura expression directives."""

from __future__ import annotations

import unittest

from pipecat.frames.frames import (
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from services.tts_expression import (
    CAESURA_EMOTIONS,
    CAESURA_FEMALE_VOICES,
    CAESURA_VOICES,
    EXPRESSIVE_TTS_INSTRUCTION,
    TTSExpressionFrame,
    TTSExpressionProcessor,
    parse_expression_directive,
    parse_expression_tag,
    strip_stage_directions,
)


class CaptureProcessor(TTSExpressionProcessor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        self.sent.append(frame)


def spoken_texts(processor):
    return [frame.text for frame in processor.sent if isinstance(frame, LLMTextFrame)]


def expressions(processor):
    return [frame for frame in processor.sent if isinstance(frame, TTSExpressionFrame)]


class ExpressionParsingTests(unittest.TestCase):
    def test_direct_emotions_and_default_levels(self):
        for emotion in CAESURA_EMOTIONS:
            with self.subTest(emotion=emotion):
                expected = 0 if emotion == "sad" else 1 if emotion == "surprised" else None
                self.assertEqual(parse_expression_tag(emotion), (emotion, expected))

    def test_aliases_levels_and_combined_tags(self):
        cases = {
            "excited": ("happy", 1),
            "surprised": ("surprised", 1),
            "warm": ("happy", 1),
            "empathetic": ("sad", 0),
            "frustrated": ("angry", 0),
            "worried": ("fearful", 0),
            "curious": ("surprised", 1),
            "calm": (None, 0),
            "lively": (None, 1),
            "energetic": (None, 1),
            "very_lively": (None, 2),
            "verylively": (None, 2),
            "thinking_out_loud": (None, 2),
            "level=2": (None, 2),
            "level:2": (None, 2),
            "happy, lively": ("happy", 1),
            "sad, calm": ("sad", 0),
            "happy, calm": ("happy", 0),
            "excited / level:0": ("happy", 0),
            "SAD|level=2": ("sad", 2),
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                self.assertEqual(parse_expression_tag(body), expected)

    def test_rejects_sentinel_empty_and_unknown_bodies(self):
        for body in ("", "   ", "IGNORE", "happy, ignore", "1", "random words", "happy nope"):
            with self.subTest(body=body):
                self.assertIsNone(parse_expression_tag(body))

    def test_voice_directives_and_reset(self):
        cases = {
            "voice=james": (None, None, "james"),
            "voice:chloe": (None, None, "chloe"),
            "voice=james, angry": ("angry", None, "james"),
            "voice=default, calm": (None, 0, "default"),
            "voice=reset": (None, None, "default"),
            "grace": None,
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                directive = parse_expression_directive(body)
                if expected is None:
                    self.assertIsNone(directive)
                else:
                    self.assertEqual(
                        (directive.emotion, directive.level, directive.voice), expected
                    )
        self.assertIn("james", CAESURA_VOICES)
        self.assertEqual(parse_expression_tag("voice=james"), (None, None))
        self.assertIsNone(parse_expression_directive("voice=notavoice"))

    def test_expression_frame_initializes_base_fields(self):
        frame = TTSExpressionFrame(emotion="happy", level=2, voice="james")
        self.assertEqual(
            (frame.emotion, frame.level, frame.strength, frame.voice),
            ("happy", 2, None, "james"),
        )
        self.assertIsNotNone(frame.id)
        self.assertTrue(frame.name.startswith("TTSExpressionFrame"))

    def test_instruction_discourages_unnecessary_tags_and_stage_directions(self):
        self.assertIn("NO tag at all", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("*laughs*", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("[happy, lively]", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("literal filler words (um, uh, er)", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("typed laughter (haha, lol)", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("inline stage directions", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("everyday contractions", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("Caesura treats ! as .", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("voice=hannah, angry", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("voice=chloe, fearful", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("voice=default", EXPRESSIVE_TTS_INSTRUCTION)
        self.assertIn("mid-turn", EXPRESSIVE_TTS_INSTRUCTION)

    def test_instruction_uses_female_character_voices_only(self):
        for voice in ("grace", "emma", "chloe", "hannah"):
            self.assertIn(voice, EXPRESSIVE_TTS_INSTRUCTION)
        for voice in ("james", "owen", "ethan", "daniel"):
            self.assertNotIn(voice, EXPRESSIVE_TTS_INSTRUCTION)
        self.assertEqual(
            CAESURA_FEMALE_VOICES,
            ("grace", "emma", "chloe", "hannah", "sofia", "alina"),
        )


class StageDirectionTests(unittest.TestCase):
    def test_removes_known_directions_and_collapses_gaps(self):
        cases = {
            "Hello *laughs* there": "Hello there",
            "Hello *sighs* there": "Hello there",
            "Hello *clears throat* there": "Hello there",
            "Hello (chuckles) there": "Hello there",
            "Hello *GIGGLES* there": "Hello there",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(strip_stage_directions(text), expected)

    def test_preserves_math_and_normal_parentheses(self):
        self.assertEqual(strip_stage_directions("2 * 3 * 4"), "2 * 3 * 4")
        self.assertEqual(strip_stage_directions("(in 2026)"), "(in 2026)")
        self.assertEqual(strip_stage_directions("(like this)"), "(like this)")

    def test_bracketed_directions_preserve_sentinels_and_prose(self):
        for word in ("laughs", "sighs", "chuckles", "giggles", "gasps", "clears throat"):
            with self.subTest(word=word):
                self.assertEqual(
                    strip_stage_directions(f"Hello [{word}] there"), "Hello there"
                )
        for text in ("[IGNORE]", "[1]", "[random words] hello"):
            with self.subTest(text=text):
                self.assertEqual(strip_stage_directions(text), text)


class ExpressionStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def _turn(self, processor, chunks):
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        for chunk in chunks:
            await processor.process_frame(LLMTextFrame(chunk), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    async def test_untagged_first_token_has_zero_buffering(self):
        processor = CaptureProcessor()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("Hello"), FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), ["Hello"])
        self.assertEqual(expressions(processor), [])
        self.assertEqual(processor.get_stats()["untagged_turns"], 1)
        await processor.process_frame(LLMTextFrame(" world"), FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), ["Hello", " world"])
        await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        self.assertEqual(processor.get_stats()["untagged_turns"], 1)

    async def test_split_tag_emits_expression_then_spoken_text(self):
        processor = CaptureProcessor()
        await self._turn(processor, ["[", "hap", "py]", " Nice to see you!"])
        self.assertEqual(spoken_texts(processor), ["Nice to see you!"])
        self.assertEqual(len(expressions(processor)), 1)
        frame = expressions(processor)[0]
        self.assertEqual((frame.emotion, frame.level), ("happy", None))
        self.assertLess(processor.sent.index(frame), processor.sent.index(
            next(item for item in processor.sent if isinstance(item, LLMTextFrame))
        ))

    async def test_sad_and_excited_tags(self):
        sad = CaptureProcessor()
        await self._turn(sad, ["[sad] Oh no, I'm sorry."])
        self.assertEqual(spoken_texts(sad), ["Oh no, I'm sorry."])
        self.assertEqual((expressions(sad)[0].emotion, expressions(sad)[0].level), ("sad", 0))

        excited = CaptureProcessor()
        await self._turn(excited, ["[excited] That worked!"])
        self.assertEqual(spoken_texts(excited), ["That worked!"])
        self.assertEqual(
            (expressions(excited)[0].emotion, expressions(excited)[0].level), ("happy", 1)
        )

    async def test_ignore_and_unknown_brackets_pass_through_untouched(self):
        for text in ("[IGNORE]", "[1] hello", "[random words] hello"):
            with self.subTest(text=text):
                processor = CaptureProcessor()
                await self._turn(processor, [text])
                self.assertEqual(spoken_texts(processor), [text])
                self.assertEqual(expressions(processor), [])
                self.assertEqual(processor.get_stats()["untagged_turns"], 1)

    async def test_unclosed_long_bracket_flushes_all_text(self):
        processor = CaptureProcessor()
        text = "[" + "x" * 60
        await self._turn(processor, ["[", "x" * 60])
        self.assertEqual("".join(spoken_texts(processor)), text)
        self.assertEqual(expressions(processor), [])

    async def test_overlong_bracket_preserves_text_and_resumes_directives(self):
        processor = CaptureProcessor()
        long_bracket = "[" + "x" * 60 + "]"
        await self._turn(
            processor,
            [f"Before {long_bracket} After [voice=james] Next"],
        )
        self.assertEqual(
            "".join(spoken_texts(processor)),
            f"Before {long_bracket} After Next",
        )
        self.assertEqual([frame.voice for frame in expressions(processor)], ["james"])

    async def test_newline_flushes_partial_tag_and_resumes_directives(self):
        processor = CaptureProcessor()
        await self._turn(
            processor,
            ["Before [voice=james\nAfter [voice=chloe] Next"],
        )
        self.assertEqual(
            "".join(spoken_texts(processor)),
            "Before [voice=james\nAfter Next",
        )
        self.assertEqual([frame.voice for frame in expressions(processor)], ["chloe"])

    async def test_multi_voice_story_survives_character_sized_chunks(self):
        story = (
            "Narrator. [voice=james, angry] You don't stand a chance. "
            "[voice=chloe, fearful] Oh no. [voice=default, calm] Then the hero stepped forward."
        )
        processor = CaptureProcessor()
        await self._turn(processor, list(story))
        self.assertEqual(
            "".join(spoken_texts(processor)),
            "Narrator. You don't stand a chance. Oh no. Then the hero stepped forward.",
        )
        self.assertEqual(
            [frame.voice for frame in expressions(processor)],
            ["james", "chloe", "default"],
        )

    async def test_short_unclosed_bracket_is_flushed_at_turn_end(self):
        processor = CaptureProcessor()
        await self._turn(processor, ["[hap"])
        self.assertEqual(spoken_texts(processor), ["[hap"])
        self.assertEqual(expressions(processor), [])

    async def test_turn_boundaries_and_interruption_reset_stream_state(self):
        processor = CaptureProcessor()
        await self._turn(processor, ["[happy] Yes!"])
        await self._turn(processor, ["Hello ", "there"])
        self.assertEqual(spoken_texts(processor), ["Yes!", "Hello ", "there"])
        self.assertEqual(len(expressions(processor)), 1)

        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("[hap"), FrameDirection.DOWNSTREAM)
        interruption = InterruptionFrame()
        await processor.process_frame(interruption, FrameDirection.DOWNSTREAM)
        self.assertIn(interruption, processor.sent)
        await self._turn(processor, ["[sad] Oh no."])
        self.assertEqual(spoken_texts(processor)[-1], "Oh no.")
        self.assertEqual((expressions(processor)[-1].emotion, expressions(processor)[-1].level), ("sad", 0))

    async def test_new_turn_discards_partial_tag(self):
        processor = CaptureProcessor()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("[hap"), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("Hello"), FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), ["Hello"])
        self.assertEqual(expressions(processor), [])

    async def test_stage_directions_are_removed_without_stripping_token_spaces(self):
        processor = CaptureProcessor()
        await self._turn(processor, ["Hello ", "*laughs* world"])
        self.assertNotIn("*laughs*", "".join(spoken_texts(processor)))
        self.assertEqual(spoken_texts(processor)[0], "Hello ")

    async def test_mid_turn_multi_voice_story_split_across_chunks(self):
        processor = CaptureProcessor()
        await self._turn(
            processor,
            [
                "Narrator. [voice=ja",
                "mes, angry] You don't stand a chance. ",
                "[voice:chloe, fearful] Oh no, what do I do? ",
                "[voice=default, calm] Then the hero stepped forward.",
            ],
        )
        stream = [
            frame
            for frame in processor.sent
            if isinstance(frame, (LLMTextFrame, TTSExpressionFrame))
        ]
        self.assertEqual(
            [type(frame) for frame in stream],
            [
                LLMTextFrame,
                TTSExpressionFrame,
                LLMTextFrame,
                TTSExpressionFrame,
                LLMTextFrame,
                TTSExpressionFrame,
                LLMTextFrame,
            ],
        )
        self.assertEqual(
            [frame.voice for frame in expressions(processor)],
            ["james", "chloe", "default"],
        )
        self.assertEqual(
            "".join(spoken_texts(processor)),
            "Narrator. You don't stand a chance. Oh no, what do I do? "
            "Then the hero stepped forward.",
        )
        self.assertEqual(processor.get_stats()["tagged_turns"], 1)
        self.assertEqual(processor.get_stats()["untagged_turns"], 0)
        self.assertEqual(processor.get_stats()["tag_switches"], 3)

    async def test_mid_turn_chunk_without_open_bracket_is_not_buffered(self):
        processor = CaptureProcessor()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(
            LLMTextFrame("[voice=james] Hello"), FrameDirection.DOWNSTREAM
        )
        await processor.process_frame(LLMTextFrame(" world"), FrameDirection.DOWNSTREAM)
        self.assertEqual(spoken_texts(processor), ["Hello", " world"])
        self.assertEqual(processor._buffer, "")
        await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    async def test_mid_turn_sentinels_survive_and_stage_direction_is_removed(self):
        for text in ("Before [1] after", "Before [IGNORE] after"):
            with self.subTest(text=text):
                processor = CaptureProcessor()
                await self._turn(processor, [text])
                self.assertEqual("".join(spoken_texts(processor)), text)
                self.assertEqual(expressions(processor), [])

        processor = CaptureProcessor()
        await self._turn(processor, ["Hello [laughs] world"])
        self.assertEqual("".join(spoken_texts(processor)), "Hello world")
        self.assertNotIn("[laughs]", "".join(spoken_texts(processor)))

    async def test_multiple_directives_in_one_chunk(self):
        processor = CaptureProcessor()
        await self._turn(
            processor,
            ["[voice=james] One [voice=chloe] Two [voice=default] Three"],
        )
        self.assertEqual(spoken_texts(processor), ["One ", "Two ", "Three"])
        self.assertEqual(
            [frame.voice for frame in expressions(processor)],
            ["james", "chloe", "default"],
        )
        self.assertEqual(processor.get_stats()["tag_switches"], 3)

    async def test_stats_track_last_tag(self):
        processor = CaptureProcessor()
        await self._turn(processor, ["[warm, lively] Hello"])
        self.assertEqual(
            processor.get_stats(),
            {
                "tagged_turns": 1,
                "untagged_turns": 0,
                "tag_switches": 1,
                "last_emotion": "happy",
                "last_level": 1,
                "last_voice": None,
            },
        )


if __name__ == "__main__":
    unittest.main()
