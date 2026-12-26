"""Offline tests for the OpenAI-compatible audio and chat adapters."""

from __future__ import annotations

import asyncio
import io
import json
import unittest
import wave
from dataclasses import dataclass
from types import SimpleNamespace

import httpx

from pipecat.frames.frames import (
    DataFrame,
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from services.chat_llm import SpokenTextSanitizerProcessor, create_chat_llm
from services.openai_http_stt import OpenAIHttpSTTService, pcm16_to_wav_bytes
from services.openai_http_tts import OpenAIHttpTTSService


async def collect(agen):
    return [frame async for frame in agen if frame is not None]


@dataclass
class TTSExpressionFrame(DataFrame):
    voice: str | None = None
    emotion: str | None = None
    level: int | None = None
    strength: float | None = None


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


class BlockingStream(ChunkStream):
    def __init__(self):
        super().__init__([])

    async def __aiter__(self):
        yield b"ab"
        await asyncio.Event().wait()


class OpenAIHttpSTTTests(unittest.IsolatedAsyncioTestCase):
    async def test_pcm_is_sent_as_wav_with_model_and_bearer(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"text": "  hello world  "})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpSTTService(
            base_url="http://localhost:8000/v1/",
            api_key="test-secret-key",
            model="test-asr",
            http_client=client,
        )
        frames = await collect(service.run_stt(b"\x01\x00\x02\x00"))
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], TranscriptionFrame)
        self.assertEqual(frames[0].text, "hello world")
        request = requests[0]
        self.assertEqual(request.headers["authorization"], "Bearer test-secret-key")
        self.assertIn(b'name="model"', request.content)
        self.assertIn(b"test-asr", request.content)
        self.assertIn(b'filename="speech.wav"', request.content)
        wav_start = request.content.index(b"RIFF")
        wav_end = request.content.index(b"\r\n--", wav_start)
        with wave.open(io.BytesIO(request.content[wav_start:wav_end]), "rb") as wav:
            self.assertEqual(wav.getframerate(), 16000)
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.readframes(2), b"\x01\x00\x02\x00")

    async def test_empty_audio_and_transcript_produce_no_frames(self):
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json={"text": "   "})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpSTTService(
            base_url="http://localhost:8000/v1", api_key="", http_client=client
        )
        self.assertEqual(await collect(service.run_stt(b"")), [])
        self.assertEqual(calls, [])
        self.assertEqual(await collect(service.run_stt(b"\x00\x00")), [])
        self.assertEqual(len(calls), 1)
        self.assertNotIn("authorization", calls[0].headers)

    async def test_http_error_is_redacted(self):
        def handler(request):
            return httpx.Response(500, text="test-secret-key")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpSTTService(
            base_url="http://localhost:8000/v1",
            api_key="test-secret-key",
            http_client=client,
        )
        frames = await collect(service.run_stt(b"\x00\x00"))
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], ErrorFrame)
        self.assertNotIn("test-secret-key", frames[0].error)

    async def test_settings_are_complete(self):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200))
        )
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpSTTService(
            base_url="http://localhost:8000/v1",
            api_key="",
            model="test-asr",
            http_client=client,
        )
        settings = service.settings
        self.assertEqual(set(settings.given_fields()), {"model", "language"})
        self.assertEqual(settings.model, "test-asr")
        self.assertIsNone(settings.language)
        settings.validate_complete()

    def test_wav_helper(self):
        data = pcm16_to_wav_bytes(b"\x01\x00", 8000, 2)
        with wave.open(io.BytesIO(data), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels()), (8000, 2))
            self.assertEqual(wav.readframes(1), b"\x01\x00")


class OpenAIHttpTTSTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_alignment_payload_and_context(self):
        payloads = []

        def handler(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, stream=ChunkStream([b"abc", b"def"]))

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="test-secret-key",
            voice=None,
            http_client=client,
        )
        frames = await collect(service.run_tts("hello", "context-1"))
        audio = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
        self.assertEqual(b"".join(f.audio for f in audio), b"abcdef")
        self.assertTrue(all(len(f.audio) % 2 == 0 for f in audio))
        self.assertTrue(all(f.sample_rate == 24000 for f in audio))
        self.assertIsInstance(frames[0], TTSStartedFrame)
        self.assertIsInstance(frames[-1], TTSStoppedFrame)
        self.assertEqual(frames[0].context_id, frames[-1].context_id)
        self.assertEqual(frames[0].context_id, "context-1")
        self.assertNotIn("voice", payloads[0])
        self.assertNotIn("speed", payloads[0])

    async def test_voice_and_speed_are_included_when_configured(self):
        payloads = []
        headers = []

        def handler(request):
            payloads.append(json.loads(request.content))
            headers.append(request.headers)
            return httpx.Response(200, content=b"\x00\x00")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="",
            voice="test-voice",
            speed=1.25,
            http_client=client,
        )
        await collect(service.run_tts("hello", "context-2"))
        self.assertEqual(payloads[0]["voice"], "test-voice")
        self.assertEqual(payloads[0]["speed"], 1.25)
        self.assertNotIn("authorization", headers[0])

    async def test_expression_voice_override_and_default_reset(self):
        payloads = []

        def handler(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, content=b"\x00\x00")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="",
            voice="grace",
            http_client=client,
        )

        await service.process_frame(
            TTSExpressionFrame(voice="james", emotion="angry", level=0),
            FrameDirection.DOWNSTREAM,
        )
        await collect(service.run_tts("first", "voice-1"))
        self.assertEqual(payloads[-1]["voice"], "james")
        self.assertEqual(payloads[-1]["emotion"], "angry")
        self.assertEqual(payloads[-1]["level"], 0)

        await service.process_frame(
            TTSExpressionFrame(voice="default", emotion=None, level=0),
            FrameDirection.DOWNSTREAM,
        )
        await collect(service.run_tts("second", "voice-2"))
        self.assertEqual(payloads[-1]["voice"], "grace")
        self.assertIsNone(service._turn_voice)
        self.assertNotIn("emotion", payloads[-1])
        self.assertEqual(payloads[-1]["level"], 0)

    async def test_expression_flushes_buffered_text_before_switch(self):
        payloads = []

        def handler(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, content=b"\x00\x00")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="",
            voice="grace",
            emotion="happy",
            level=1,
            http_client=client,
        )
        self.addAsyncCleanup(service._stop_audio_context_task)

        async def fake_push(frame, direction=FrameDirection.DOWNSTREAM):
            return None

        service.push_frame = fake_push
        await service.process_frame(
            LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM
        )
        turn_context_id = service._turn_context_id
        self.assertIsNotNone(turn_context_id)
        await service.process_frame(
            LLMTextFrame("before"), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(payloads, [])

        await service.process_frame(
            TTSExpressionFrame(voice="james", emotion="angry", level=0),
            FrameDirection.DOWNSTREAM,
        )
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["input"], "before")
        self.assertEqual(payloads[0]["voice"], "grace")
        self.assertEqual(payloads[0]["emotion"], "happy")
        self.assertEqual(payloads[0]["level"], 1)
        self.assertIn(turn_context_id, service._tts_contexts)

        await service.process_frame(
            LLMTextFrame("after"), FrameDirection.DOWNSTREAM
        )
        await service.process_frame(
            LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(payloads[1]["input"], "after")
        self.assertEqual(payloads[1]["voice"], "james")
        self.assertEqual(payloads[1]["emotion"], "angry")
        self.assertEqual(payloads[1]["level"], 0)

    async def test_settings_are_complete(self):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200))
        )
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="",
            model="test-tts",
            voice="test-voice",
            http_client=client,
        )
        settings = service.settings
        self.assertEqual(
            set(settings.given_fields()), {"model", "voice", "language"}
        )
        self.assertEqual(settings.model, "test-tts")
        self.assertEqual(settings.voice, "test-voice")
        self.assertIsNone(settings.language)
        settings.validate_complete()

    async def test_caesura_payload_fields_are_omitted_by_default(self):
        payloads = []

        def handler(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, content=b"\x00\x00")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1", api_key="", http_client=client
        )
        await collect(service.run_tts("hello", "default-payload"))
        self.assertEqual(
            payloads[0],
            {"model": "phonon-31m", "input": "hello", "response_format": "pcm"},
        )

    async def test_caesura_payload_fields_are_included_when_configured(self):
        payloads = []

        def handler(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, content=b"\x00\x00")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="",
            stream=True,
            lang="en",
            level=1,
            emotion="happy",
            strength=2.5,
            text_strength=1.5,
            http_client=client,
        )
        await collect(service.run_tts("hello", "expressive-payload"))
        self.assertEqual(
            payloads[0],
            {
                "model": "phonon-31m",
                "input": "hello",
                "response_format": "pcm",
                "stream": True,
                "lang": "en",
                "level": 1,
                "emotion": "happy",
                "strength": 2.5,
                "text_strength": 1.5,
            },
        )

    async def test_caesura_debug_logging_excludes_api_key(self):
        def handler(request):
            return httpx.Response(200, content=b"\x00\x00")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        api_key = "test-secret-key"
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key=api_key,
            voice="test-voice",
            level=1,
            emotion="happy",
            http_client=client,
        )
        with self.assertLogs("services.openai_http_tts", level="DEBUG") as logs:
            await collect(service.run_tts("hello", "expression-log"))
        output = "\n".join(logs.output)
        self.assertIn(
            "TTS request params: model=phonon-31m voice=test-voice "
            "stream=False level=1 emotion=happy strength=None text_strength=None",
            output,
        )
        self.assertNotIn(api_key, output)

    async def test_expression_frame_overrides_and_turn_boundaries_reset(self):
        payloads = []

        def handler(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, content=b"\x00\x00")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="",
            voice="grace",
            level=1,
            emotion="happy",
            strength=2.5,
            text_strength=1.5,
            http_client=client,
        )
        self.addAsyncCleanup(service._stop_audio_context_task)
        forwarded = []

        async def fake_push(frame, direction=FrameDirection.DOWNSTREAM):
            forwarded.append(frame)

        service.push_frame = fake_push
        expression = TTSExpressionFrame(
            voice="james", emotion="excited", level=4, strength=0.0
        )
        await service.process_frame(expression, FrameDirection.DOWNSTREAM)
        # TTSService queues downstream DataFrames behind audio contexts. Drain
        # that queue to verify the custom frame is forwarded downstream.
        await service._audio_context_manager.end_playback()
        await service._audio_context_task_handler()
        self.assertIs(forwarded[0], expression)

        await collect(service.run_tts("first", "turn-1"))
        self.assertEqual(payloads[-1]["voice"], "james")
        self.assertEqual(payloads[-1]["emotion"], "excited")
        self.assertEqual(payloads[-1]["level"], 4)
        self.assertEqual(payloads[-1]["strength"], 0.0)

        # End-of-response flushing must not clear the current turn's expression.
        await service.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        await collect(service.run_tts("final", "turn-1-final"))
        self.assertEqual(payloads[-1]["emotion"], "excited")
        self.assertEqual(payloads[-1]["level"], 4)

        await service.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await collect(service.run_tts("second", "turn-2"))
        self.assertEqual(payloads[-1]["voice"], "grace")
        self.assertIsNone(service._turn_voice)
        self.assertEqual(payloads[-1]["emotion"], "happy")
        self.assertEqual(payloads[-1]["level"], 1)
        self.assertEqual(payloads[-1]["strength"], 2.5)

        await service.process_frame(
            TTSExpressionFrame(emotion="sad", level=5, strength=3.0),
            FrameDirection.DOWNSTREAM,
        )
        # The base interruption handler starts processor tasks; isolate this
        # unit test from Pipecat's uninitialized pipeline TaskManager.
        async def no_op_start_interruption():
            return None

        service._start_interruption = no_op_start_interruption
        service._create_audio_context_task = lambda: None
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await service._stop_audio_context_task()
        await collect(service.run_tts("third", "turn-3"))
        self.assertEqual(payloads[-1]["voice"], "grace")
        self.assertIsNone(service._turn_voice)
        self.assertEqual(payloads[-1]["emotion"], "happy")
        self.assertEqual(payloads[-1]["level"], 1)
        self.assertEqual(payloads[-1]["strength"], 2.5)

    async def test_cancellation_closes_stream(self):
        stream = BlockingStream()

        def handler(request):
            return httpx.Response(200, stream=stream)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        service = OpenAIHttpTTSService(
            base_url="http://localhost:8000/v1",
            api_key="test-secret-key",
            http_client=client,
        )
        agen = service.run_tts("hello", "context-3")
        self.assertIsInstance(await anext(agen), TTSStartedFrame)
        self.assertIsInstance(await anext(agen), TTSAudioRawFrame)
        pending = asyncio.create_task(anext(agen))
        await asyncio.sleep(0)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(pending, timeout=1)
        self.assertTrue(stream.closed)
        await agen.aclose()


class ChatLLMTests(unittest.IsolatedAsyncioTestCase):
    async def test_settings_and_extra_body(self):
        mistral = SimpleNamespace(
            model="mistral-5-nano-95b-a7b",
            temperature=0.2,
            reasoning_effort="low",
            enable_thinking=None,
        )
        llm = create_chat_llm(
            mistral, api_key="test-secret-key", base_url="http://localhost:8000/v1"
        )
        self.addAsyncCleanup(llm._client.close)
        self.assertEqual(llm._settings.model, mistral.model)
        self.assertEqual(llm._settings.temperature, 0.2)
        self.assertEqual(
            llm._settings.extra["extra_body"], {"reasoning_effort": "low"}
        )

        qwen = SimpleNamespace(
            model="qwen4-35b-a3b",
            temperature=0.7,
            reasoning_effort=None,
            enable_thinking=False,
        )
        llm = create_chat_llm(
            qwen, api_key="test-secret-key", base_url="http://localhost:8000/v1"
        )
        self.addAsyncCleanup(llm._client.close)
        self.assertEqual(llm._settings.model, qwen.model)
        self.assertEqual(
            llm._settings.extra["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )


class CaptureSanitizer(SpokenTextSanitizerProcessor):
    def __init__(self):
        super().__init__()
        self.sent = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        self.sent.append(frame)


class SpokenTextSanitizerTests(unittest.IsolatedAsyncioTestCase):
    async def test_streamed_think_markdown_bullets_and_urls(self):
        processor = CaptureSanitizer()
        await processor.process_frame(
            LLMTextFrame("<think>hidden\n"), FrameDirection.DOWNSTREAM
        )
        await processor.process_frame(
            LLMTextFrame("</think>Hello **world**! See https://example.com"),
            FrameDirection.DOWNSTREAM,
        )
        text = "".join(f.text for f in processor.sent if isinstance(f, LLMTextFrame))
        self.assertEqual(text, "Hello world! See")

    async def test_whitespace_is_preserved_between_chunks(self):
        processor = CaptureSanitizer()
        await processor.process_frame(LLMTextFrame("Hello "), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("world"), FrameDirection.DOWNSTREAM)
        text = "".join(f.text for f in processor.sent if isinstance(f, LLMTextFrame))
        self.assertEqual(text, "Hello world")

    async def test_interruption_resets_reasoning_state(self):
        processor = CaptureSanitizer()
        await processor.process_frame(LLMTextFrame("<think>hidden"), FrameDirection.DOWNSTREAM)
        interruption = InterruptionFrame()
        await processor.process_frame(interruption, FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("Hello"), FrameDirection.DOWNSTREAM)
        self.assertIs(processor.sent[0], interruption)
        self.assertEqual(processor.sent[-1].text, "Hello")

    async def test_split_tags_and_response_boundaries(self):
        processor = CaptureSanitizer()
        start = LLMFullResponseStartFrame()
        end = LLMFullResponseEndFrame()
        await processor.process_frame(start, FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("<th"), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("ink>secret</th"), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMTextFrame("ink>- Hello `world`"), FrameDirection.DOWNSTREAM)
        await processor.process_frame(end, FrameDirection.DOWNSTREAM)
        self.assertIs(processor.sent[0], start)
        self.assertIs(processor.sent[-1], end)
        text = "".join(f.text for f in processor.sent if isinstance(f, LLMTextFrame))
        self.assertEqual(text.strip(), "Hello world")


if __name__ == "__main__":
    unittest.main()
