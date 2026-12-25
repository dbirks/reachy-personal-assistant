"""Unit tests for the deterministic zero-key mock services."""

from __future__ import annotations

import asyncio
import base64
import unittest

from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext

from services.mock_services import (
    MockLLMService,
    MockRobotBackend,
    MockSTTService,
    MockTTSService,
)

SAMPLE_RATE = 16000


def loud_pcm(seconds: float = 0.1, amplitude: int = 8000) -> bytes:
    n = int(SAMPLE_RATE * seconds)
    return b"".join(
        int(amplitude * ((i % 7) - 3) / 3).to_bytes(2, "little", signed=True)
        for i in range(n)
    )


def quiet_pcm(seconds: float = 0.05) -> bytes:
    n = int(SAMPLE_RATE * seconds)
    return b"\x00\x00" * n


class TestMockSTTService(unittest.IsolatedAsyncioTestCase):
    async def _drain(self, service: MockSTTService, audio: bytes):
        return [frame async for frame in service.run_stt(audio)]

    async def test_silence_yields_nothing(self):
        service = MockSTTService()
        frames = await self._drain(service, quiet_pcm())
        self.assertEqual(frames, [])

    async def test_loud_burst_then_quiet_tail_emits_transcription(self):
        service = MockSTTService(utterances=["ping one", "ping two"])
        # Loud burst starts speech detection but yields nothing yet.
        self.assertEqual(await self._drain(service, loud_pcm()), [])
        # Quiet tail beyond silence_frames triggers one scripted utterance.
        emitted = []
        for _ in range(service.silence_frames):
            emitted.extend(await self._drain(service, quiet_pcm()))
        self.assertEqual(len(emitted), 1)
        self.assertIsInstance(emitted[0], TranscriptionFrame)
        self.assertEqual(emitted[0].text, "ping one")
        # Next cycle cycles to the following utterance.
        await self._drain(service, loud_pcm())
        emitted2 = []
        for _ in range(service.silence_frames):
            emitted2.extend(await self._drain(service, quiet_pcm()))
        self.assertEqual([f.text for f in emitted2], ["ping two"])

    async def test_interruption_resets_buffer(self):
        from pipecat.processors.frame_processor import FrameDirection

        service = MockSTTService()
        await self._drain(service, loud_pcm())
        self.assertTrue(service._speech_started)
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        self.assertFalse(service._speech_started)
        frames = []
        for _ in range(service.silence_frames + 2):
            frames.extend(await self._drain(service, quiet_pcm()))
        self.assertEqual(frames, [])

    async def test_inject_transcript(self):
        service = MockSTTService()
        injected: list = []

        async def fake_push(frame, direction=None):
            injected.append(frame)

        service.push_frame = fake_push
        await service.inject_transcript("manual override")
        self.assertEqual(len(injected), 1)
        self.assertIsInstance(injected[0], TranscriptionFrame)
        self.assertEqual(injected[0].text, "manual override")


class TestMockLLMService(unittest.IsolatedAsyncioTestCase):
    def _make_service(self, **kwargs):
        service = MockLLMService(**kwargs)
        captured: list = []

        async def fake_push(frame, direction=None):
            captured.append(frame)

        service.push_frame = fake_push
        return service, captured

    async def _wait_for_end(self, captured):
        for _ in range(500):
            await asyncio.sleep(0)
            if captured and isinstance(captured[-1], LLMFullResponseEndFrame):
                return

    async def test_full_response_sequence_without_user_message(self):
        service, captured = self._make_service()
        context = LLMContext(messages=[])
        await service.process_frame(LLMContextFrame(context=context))
        await service.process_frame(LLMRunFrame())
        await self._wait_for_end(captured)
        kinds = [type(f).__name__ for f in captured]
        self.assertEqual(kinds[0], "LLMFullResponseStartFrame")
        self.assertEqual(kinds[-1], "LLMFullResponseEndFrame")
        self.assertTrue(
            all(k == "LLMTextFrame" for k in kinds[1:-1]), f"got {kinds}"
        )
        text = "".join(f.text for f in captured if isinstance(f, LLMTextFrame))
        self.assertTrue(text.strip())

    async def test_reply_echoes_last_user_message(self):
        service, captured = self._make_service()
        context = LLMContext(
            messages=[{"role": "user", "content": "What is the weather today?"}]
        )
        await service.process_frame(LLMContextFrame(context=context))
        await service.process_frame(LLMRunFrame())
        await self._wait_for_end(captured)
        text = "".join(f.text for f in captured if isinstance(f, LLMTextFrame))
        self.assertIn("What is the weather today?", text)

    async def test_canned_reply(self):
        service, captured = self._make_service(canned_reply="Fixed reply.")
        context = LLMContext(messages=[{"role": "user", "content": "hi"}])
        await service.process_frame(LLMContextFrame(context=context))
        await service.process_frame(LLMRunFrame())
        await self._wait_for_end(captured)
        text = "".join(f.text for f in captured if isinstance(f, LLMTextFrame))
        self.assertEqual(text.strip(), "Fixed reply.")

    async def test_interruption_stops_streaming(self):
        service, captured = self._make_service()
        context = LLMContext(messages=[{"role": "user", "content": "hello"}])
        await service.process_frame(LLMContextFrame(context=context))
        await service.process_frame(LLMRunFrame())
        # Cancel immediately, before streaming can finish.
        from pipecat.processors.frame_processor import FrameDirection

        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        for _ in range(100):
            await asyncio.sleep(0)
        kinds = [type(f).__name__ for f in captured]
        self.assertNotIn("LLMFullResponseEndFrame", kinds)
        self.assertIsNone(service._stream_task)


class TestMockTTSService(unittest.IsolatedAsyncioTestCase):
    async def test_run_tts_emits_full_frame_sequence(self):
        service = MockTTSService()
        frames = [f async for f in service.run_tts("Hi there", "ctx-1")]
        self.assertIsInstance(frames[0], TTSStartedFrame)
        self.assertIsInstance(frames[-1], TTSStoppedFrame)
        audio_frames = [
            f for f in frames if isinstance(f, TTSAudioRawFrame)
        ]
        self.assertGreater(len(audio_frames), 1)
        total_bytes = 0
        for f in audio_frames:
            self.assertEqual(f.sample_rate, 24000)
            self.assertEqual(f.num_channels, 1)
            self.assertEqual(f.context_id, "ctx-1")
            self.assertGreater(len(f.audio), 0)
            self.assertEqual(len(f.audio) % 2, 0)
            total_bytes += len(f.audio)
        # Duration bounded between 0.3 s and 2.5 s at 24 kHz int16 mono.
        duration = total_bytes / (24000 * 2)
        self.assertGreaterEqual(duration, 0.3)
        self.assertLessEqual(duration, 2.5)
        # Chunks are 20 ms => 960 bytes at 24 kHz int16 mono.
        self.assertTrue(all(len(f.audio) == 960 for f in audio_frames[:-1]))

    async def test_cancel_mid_stream_stops_cleanly(self):
        service = MockTTSService()
        gen = service.run_tts("a much longer sentence than usual", "ctx-2")
        first = await gen.__anext__()
        self.assertIsInstance(first, TTSStartedFrame)
        await gen.aclose()
        # Re-running after close works (no leaked state).
        frames = [f async for f in service.run_tts("ok", "ctx-3")]
        self.assertIsInstance(frames[0], TTSStartedFrame)

    async def test_interruption_cancels_active_stream(self):
        service = MockTTSService()
        gen = service.run_tts("some words", "ctx-4")
        await gen.__anext__()  # TTSStartedFrame
        await gen.__anext__()  # first audio chunk
        task = asyncio.create_task(self._consume(gen))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def _consume(self, gen):
        async for _ in gen:
            await asyncio.sleep(0)


class TestMockRobotBackend(unittest.TestCase):
    def test_records_all_events(self):
        robot = MockRobotBackend()
        self.assertFalse(robot.connected)
        self.assertTrue(robot.connect())
        self.assertTrue(robot.connected)
        chunk = base64.b64encode(b"\x01\x02\x03").decode()
        robot.feed_audio(chunk, sample_rate=24000)
        robot.set_listening_pose(listening=True)
        robot.stop_speaking_motion()
        self.assertTrue(robot.trigger_backchannel_nod())
        robot.look_at("left")
        robot.disconnect()
        names = [name for name, _ in robot.events]
        self.assertEqual(
            names,
            [
                "connect",
                "feed_audio",
                "set_listening_pose",
                "stop_speaking_motion",
                "trigger_backchannel_nod",
                "look_at",
                "disconnect",
            ],
        )
        self.assertFalse(robot.connected)

    def test_status_and_bounded_events(self):
        robot = MockRobotBackend(max_events=3)
        robot.connect()
        for _ in range(10):
            robot.set_listening_pose()
        self.assertLessEqual(len(robot.events), 3)
        status = robot.get_status()
        self.assertEqual(status["backend"], "mock")
        self.assertTrue(status["connected"])
        self.assertEqual(status["event_count"], 3)
        self.assertEqual(status["last_event"], "set_listening_pose")

    def test_feed_audio_invalid_base64_is_permissive(self):
        robot = MockRobotBackend()
        size = robot.feed_audio("not-base64!!")
        self.assertEqual(size, 0)
        self.assertEqual(robot.events[-1][0], "feed_audio")


if __name__ == "__main__":
    unittest.main()
