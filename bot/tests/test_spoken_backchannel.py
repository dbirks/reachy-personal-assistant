"""Offline contract tests for pre-cached spoken backchannels and thinking fillers."""

from __future__ import annotations

import asyncio
import json
import logging
import unittest
from unittest.mock import AsyncMock

import httpx
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat_euphon_vad_r.frames import EuphonEventFrame

from turn.spoken_backchannel import (
    DEFAULT_BACKCHANNEL_PHRASES,
    DEFAULT_THINKING_FILLERS,
    BackchannelClipBank,
    CachedClip,
    SpokenBackchannelProcessor,
)


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CachedClipTests(unittest.TestCase):
    def test_from_pcm_aligns_odd_byte_length(self):
        clip = CachedClip.from_pcm("mm-hm", b"\x01\x02\x03", sample_rate=24000)
        self.assertEqual(len(clip.pcm16), 2)
        self.assertAlmostEqual(clip.duration_ms, 1 / 24000 * 1000.0)


class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class ClipBankTests(unittest.IsolatedAsyncioTestCase):
    async def test_warm_from_http_tts_fetches_and_aligns_pcm(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, content=b"\x00\x01" * 5 + b"\x02")  # odd length

        transport = httpx.MockTransport(handler)
        client = httpx.AsyncClient(transport=transport)
        bank = BackchannelClipBank()
        warmed = await bank.warm_from_http_tts(
            ["mm-hm", "yeah"],
            base_url="http://localhost:8000/v1/",
            api_key="super-secret-key",
            http_client=client,
        )
        await client.aclose()
        self.assertEqual(warmed, 2)
        self.assertEqual(len(bank), 2)
        clip = bank.clips["mm-hm"]
        self.assertEqual(len(clip.pcm16) % 2, 0)
        self.assertAlmostEqual(clip.duration_ms, 5 / 24000 * 1000.0)
        self.assertEqual(requests[0].headers["Authorization"], "Bearer super-secret-key")
        self.assertTrue(str(requests[0].url).endswith("/v1/audio/speech"))

    async def test_warm_from_http_tts_passes_lang_and_level(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, content=b"\x00\x01" * 10)

        transport = httpx.MockTransport(handler)
        client = httpx.AsyncClient(transport=transport)
        bank = BackchannelClipBank()
        warmed = await bank.warm_from_http_tts(
            ["mm-hm"],
            base_url="http://localhost:8000/v1",
            api_key="",
            lang="en",
            level=0,
            http_client=client,
        )
        await client.aclose()
        self.assertEqual(warmed, 1)
        payload = json.loads(requests[0].content)
        self.assertEqual(payload["lang"], "en")
        # level=0 is a valid value and must be sent, not dropped as falsy.
        self.assertEqual(payload["level"], 0)

    async def test_warm_from_http_tts_omits_lang_and_level_by_default(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, content=b"\x00\x01" * 10)

        transport = httpx.MockTransport(handler)
        client = httpx.AsyncClient(transport=transport)
        bank = BackchannelClipBank()
        warmed = await bank.warm_from_http_tts(
            ["yeah"],
            base_url="http://localhost:8000/v1",
            api_key="",
            http_client=client,
        )
        await client.aclose()
        self.assertEqual(warmed, 1)
        payload = json.loads(requests[0].content)
        self.assertNotIn("lang", payload)
        self.assertNotIn("level", payload)

    async def test_warm_degrades_safely_and_never_logs_api_key(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if b"yeah" in request.content:
                return httpx.Response(500, text="boom")
            return httpx.Response(200, content=b"\x00\x01" * 100)

        capture = _LogCapture()
        module_logger = logging.getLogger("turn.spoken_backchannel")
        module_logger.addHandler(capture)
        try:
            transport = httpx.MockTransport(handler)
            client = httpx.AsyncClient(transport=transport)
            bank = BackchannelClipBank()
            warmed = await bank.warm_from_http_tts(
                ["mm-hm", "yeah"],
                base_url="http://localhost:8000/v1",
                api_key="super-secret-key",
                http_client=client,
            )
            await client.aclose()
        finally:
            module_logger.removeHandler(capture)
        self.assertEqual(warmed, 1)
        self.assertNotIn("yeah", bank.clips)
        for message in capture.messages:
            self.assertNotIn("super-secret-key", message)

    def test_mock_clips_are_well_formed_and_rotate_without_immediate_repeat(self):
        bank = BackchannelClipBank()
        count = bank.populate_mock_clips()
        self.assertEqual(count, len(DEFAULT_BACKCHANNEL_PHRASES) + len(DEFAULT_THINKING_FILLERS))
        for clip in bank.clips.values():
            self.assertEqual(len(clip.pcm16) % 2, 0)
            self.assertGreater(clip.duration_ms, 0)
            self.assertEqual(clip.sample_rate, 24000)
        seen = []
        for _ in range(6):
            seen.append(bank.next_clip("backchannel").phrase)
        for a, b in zip(seen, seen[1:]):
            self.assertNotEqual(a, b, "same clip must not repeat back-to-back")
        self.assertEqual(seen[:3], list(DEFAULT_BACKCHANNEL_PHRASES))
        hmm = bank.next_clip("thinking")
        self.assertEqual(hmm.phrase, DEFAULT_THINKING_FILLERS[0])

    def test_next_clip_returns_none_for_empty_bank(self):
        bank = BackchannelClipBank()
        self.assertIsNone(bank.next_clip("backchannel"))
        self.assertIsNone(bank.next_clip("thinking"))


def audio_frames(pushed):
    return [f for f in pushed if isinstance(f, TTSAudioRawFrame)]


def make_processor(bank, clock, **kwargs):
    processor = SpokenBackchannelProcessor(bank, clock=clock, **kwargs)
    pushed = []

    async def record(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    processor.push_frame = record
    processor._start_interruption = AsyncMock()
    return processor, pushed


class ProcessorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.bank = BackchannelClipBank()
        self.bank.populate_mock_clips()

    async def feed(self, processor, frame):
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def drain(self, times=60):
        for _ in range(times):
            await asyncio.sleep(0)

    async def test_forwards_all_frames_untouched(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=True)
        # StartFrame would spawn the internal process task via TaskManager, which
        # only exists in a real pipeline; stub it so forwarding can be tested.
        processor._FrameProcessor__create_process_task = lambda: None
        await self.feed(processor, StartFrame())
        await self.feed(processor, BotStartedSpeakingFrame())
        await self.feed(processor, BotStoppedSpeakingFrame())
        await self.feed(processor, EuphonEventFrame(event="speech_start"))
        await self.feed(processor, CancelFrame())
        self.assertEqual(
            [type(f) for f in pushed],
            [
                StartFrame,
                BotStartedSpeakingFrame,
                BotStoppedSpeakingFrame,
                EuphonEventFrame,
                CancelFrame,
            ],
        )

    async def test_disabled_plays_zero_clips(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=False)
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        self.assertEqual(audio_frames(pushed), [])
        self.assertEqual(processor.get_stats()["backchannels_played"], 0)

    async def test_plays_rotating_clips_on_backchannel_event(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=True)
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        chunks = audio_frames(pushed)
        self.assertGreater(len(chunks), 1)
        pcm = b"".join(c.audio for c in chunks)
        self.assertEqual(pcm, self.bank.clips["mm-hm"].pcm16)
        for chunk in chunks:
            self.assertEqual((chunk.sample_rate, chunk.num_channels), (24000, 1))
        self.assertFalse(any(isinstance(f, LLMTextFrame) for f in pushed))
        self.assertEqual(processor.get_stats()["backchannels_played"], 1)
        # After the cooldown, the next cue rotates to a different phrase.
        self.clock.advance(processor.backchannel_cooldown_s + 1.0)
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        second = b"".join(c.audio for c in audio_frames(pushed)[len(chunks):])
        self.assertEqual(second, self.bank.clips["yeah"].pcm16)
        self.assertEqual(processor.get_stats()["backchannels_played"], 2)

    async def test_cooldown_suppresses_rapid_backchannels(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=True)
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        stats = processor.get_stats()
        self.assertEqual(stats["backchannels_played"], 1)
        self.assertEqual(stats["backchannels_suppressed"], 1)

    async def test_suppressed_when_bot_speaking(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=True)
        await self.feed(processor, BotStartedSpeakingFrame())
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        self.assertEqual(audio_frames(pushed), [])
        stats = processor.get_stats()
        self.assertEqual(stats["backchannels_played"], 0)
        self.assertEqual(stats["backchannels_suppressed"], 1)

    async def test_suppressed_after_recent_end_of_turn(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=True)
        await self.feed(processor, EuphonEventFrame(event="end_of_turn"))
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        self.assertEqual(audio_frames(pushed), [])
        stats = processor.get_stats()
        self.assertEqual(stats["backchannels_played"], 0)
        self.assertEqual(stats["backchannels_suppressed"], 1)

    async def test_suppressed_while_user_speaking(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=True)
        await self.feed(processor, EuphonEventFrame(event="speech_start"))
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        await self.drain()
        self.assertEqual(audio_frames(pushed), [])
        self.assertEqual(processor.get_stats()["backchannels_played"], 0)

    async def test_interruption_cancels_mid_clip(self):
        processor, pushed = make_processor(self.bank, self.clock, enabled=True)
        await self.feed(processor, EuphonEventFrame(event="backchannel"))
        for _ in range(5):
            await asyncio.sleep(0)
        await self.feed(processor, InterruptionFrame())
        await self.drain()
        chunks = audio_frames(pushed)
        total_chunks = len(self.bank.clips["mm-hm"].pcm16) // 960
        self.assertGreater(len(chunks), 0)
        self.assertLess(len(chunks), total_chunks)
        task = processor.active_clip_task
        self.assertTrue(task is None or task.done())

    async def test_thinking_filler_cancelled_when_tts_arrives_first(self):
        processor, pushed = make_processor(
            self.bank, self.clock, enabled=True, thinking_filler_enabled=True
        )
        await self.feed(processor, LLMFullResponseStartFrame())
        await self.feed(
            processor,
            TTSAudioRawFrame(audio=b"\x00\x01" * 10, sample_rate=24000, num_channels=1),
        )
        await self.drain()
        stats = processor.get_stats()
        self.assertEqual(stats["fillers_played"], 0)
        self.assertEqual(stats["fillers_cancelled"], 1)
        self.assertEqual(len(audio_frames(pushed)), 1)  # only the forwarded TTS frame

    async def test_thinking_filler_plays_once_when_llm_is_slow(self):
        processor, pushed = make_processor(
            self.bank,
            self.clock,
            enabled=True,
            thinking_filler_enabled=True,
            thinking_delay_ms=15,
        )
        await self.feed(processor, LLMFullResponseStartFrame())
        await asyncio.sleep(0.12)
        await self.drain()
        stats = processor.get_stats()
        self.assertEqual(stats["fillers_played"], 1)
        self.assertEqual(stats["fillers_cancelled"], 0)
        pcm = b"".join(c.audio for c in audio_frames(pushed))
        self.assertEqual(pcm, self.bank.clips["hmm"].pcm16)
        self.assertFalse(any(isinstance(f, LLMTextFrame) for f in pushed))
        # Real TTS arriving afterwards must not replay the filler or crash.
        await self.feed(
            processor,
            TTSAudioRawFrame(audio=b"\x00\x01" * 10, sample_rate=24000, num_channels=1),
        )
        await self.drain()
        self.assertEqual(processor.get_stats()["fillers_played"], 1)

    async def test_thinking_filler_disabled_by_default(self):
        processor, pushed = make_processor(self.bank, self.clock, thinking_delay_ms=15)
        await self.feed(processor, LLMFullResponseStartFrame())
        await asyncio.sleep(0.1)
        await self.drain()
        self.assertEqual(processor.get_stats()["fillers_played"], 0)
        self.assertEqual(audio_frames(pushed), [])


if __name__ == "__main__":
    unittest.main()
