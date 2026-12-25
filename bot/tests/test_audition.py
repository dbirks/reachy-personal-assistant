"""Offline tests for the audition harness; no network or robot hardware."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
import wave
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from audition.asr_bakeoff import char_accuracy, run_asr_bakeoff, wer
from audition.tts_audition import AUDITION_PHRASES, CandidateSpec, run_tts_audition
from audition.web_server import create_audition_app


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        return None


def temporary_directory():
    # Keep test artifacts out of the system temporary directory.
    return tempfile.TemporaryDirectory(dir=Path.cwd())


class AuditionTests(unittest.TestCase):
    def test_phrases_and_mock_http_tts(self):
        self.assertEqual(len(AUDITION_PHRASES), 8)
        with temporary_directory() as directory:
            root = Path(directory)

            def handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    stream=ChunkStream([b"\x01\x00" * 240, b"\x02\x00" * 240]),
                )

            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                manifest = run_tts_audition(
                    [
                        CandidateSpec("local-mock", "mock", "mock-model"),
                        CandidateSpec("remote", "openai_http", "secret-model", "secret-voice"),
                    ],
                    root,
                    base_url="http://localhost:8000/v1",
                    api_key="test-secret-key",
                    phrases=[{"id": "greeting", "text": "Hello there"}],
                    http_client=client,
                )
            finally:
                asyncio.run(client.aclose())
            self.assertEqual(len(manifest["samples"]), 2)
            for sample in manifest["samples"]:
                path = root / "samples" / sample["filename"]
                with wave.open(str(path), "rb") as wav:
                    self.assertEqual(wav.getframerate(), 24000)
                    self.assertGreater(wav.getnframes(), 0)
                for key in (
                    "warm_ttfb_ms", "cold_ttfb_ms", "first_chunk_ms", "total_ms",
                    "audio_duration_s", "rtf", "cancel_stop_latency_ms",
                ):
                    self.assertIn(key, sample)
            serialized = (root / "manifest.json").read_text()
            self.assertNotIn("test-secret-key", serialized)
            self.assertNotIn("test-secret-key", b"".join(p.read_bytes() for p in (root / "samples").glob("*.wav")).decode("latin1"))

    def test_wer_and_asr_bakeoff(self):
        self.assertEqual(wer("the cat sat", "the cat"), 1 / 3)
        self.assertEqual(wer("Hello world", "hello world"), 0.0)
        self.assertEqual(char_accuracy("hello", "hello"), 1.0)
        self.assertEqual(char_accuracy("hello", "hallo"), 0.8)
        with temporary_directory():
            def handler(request: httpx.Request) -> httpx.Response:
                body = request.content.decode("latin1")
                text = "the cat" if "model-a" in body else "the cat sat"
                return httpx.Response(200, json={"text": text})

            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                result = run_asr_bakeoff(
                    [("the cat sat", b"RIFF-test-audio")],
                    ["model-a", "model-b"],
                    base_url="http://localhost:8000/v1",
                    api_key="test-secret-key",
                    http_client=client,
                )
            finally:
                asyncio.run(client.aclose())
            self.assertAlmostEqual(result["models"]["model-a"]["wer_mean"], 1 / 3)
            self.assertEqual(result["models"]["model-b"]["wer_mean"], 0.0)
            self.assertIn("latency_ms", result["models"]["model-a"])
            self.assertIn("| Model |", result["markdown"])

    def test_web_blinding_samples_and_ratings(self):
        with temporary_directory() as directory:
            root = Path(directory)
            (root / "samples").mkdir()
            (root / "samples" / "Voice_A_greeting.wav").write_bytes(b"RIFF-test")
            (root / "manifest.json").write_text(json.dumps({
                "phrases": [{"id": "greeting", "text": "Hello"}],
                "candidates": [{
                    "id": "real-id", "model": "real-model", "voice": "real-voice",
                    "blind_id": "Voice A", "metrics": {"rtf": 1.2},
                    "samples": [{"phrase_id": "greeting", "blind_id": "Voice A",
                                 "filename": "Voice_A_greeting.wav", "rtf": 1.2}],
                }],
                "samples": [{"phrase_id": "greeting", "blind_id": "Voice A",
                             "filename": "Voice_A_greeting.wav", "rtf": 1.2}],
            }))
            client = TestClient(create_audition_app(root))
            self.assertEqual(client.get("/").status_code, 200)
            blind = client.get("/api/manifest")
            self.assertEqual(blind.status_code, 200)
            self.assertNotIn("real-model", blind.text)
            self.assertNotIn("real-voice", blind.text)
            self.assertNotIn("rtf", blind.text)
            revealed = client.get("/api/manifest?reveal=1")
            self.assertIn("real-model", revealed.text)
            self.assertIn("real-voice", revealed.text)
            self.assertIn("rtf", revealed.text)
            self.assertEqual(client.get("/samples/Voice_A_greeting.wav").status_code, 200)
            self.assertIn(client.get("/samples/..%2Fsecret").status_code, (400, 404))
            response = client.post("/api/ratings", json={"ratings": [{
                "phrase_id": "greeting", "blind_id": "Voice A",
                "naturalness": 4, "conversational_rhythm": 5,
            }]})
            self.assertEqual(response.status_code, 200)
            exported = client.get("/api/export.csv")
            self.assertEqual(exported.status_code, 200)
            self.assertIn("Voice A", exported.text)
            self.assertIn("4,5", exported.text)
            self.assertNotIn("real-model", exported.text)


if __name__ == "__main__":
    unittest.main()
