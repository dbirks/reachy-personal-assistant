"""Offline unit tests for the stdlib endpoint probe helpers."""
import importlib.util
import io
import json
import unittest
import wave
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "probe_endpoints.py"
SPEC = importlib.util.spec_from_file_location("probe_endpoints", SCRIPT)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class WavHeaderTests(unittest.TestCase):
    def test_parse_wav_header(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 8 * 160)
        facts = probe.parse_wav_header(buffer.getvalue())
        self.assertEqual(facts["sample_rate"], 16000)
        self.assertEqual(facts["channels"], 2)
        self.assertEqual(facts["sampwidth"], 2)
        self.assertEqual(facts["frames"], 640)
        self.assertAlmostEqual(facts["duration_seconds"], 0.04)

    def test_invalid_wav_is_rejected(self):
        with self.assertRaises(ValueError):
            probe.parse_wav_header(b"not a wave file")


class SseDeltaTests(unittest.TestCase):
    def test_content_is_not_reasoning(self):
        event = json.dumps({"choices": [{"delta": {"content": "hello"}}]})
        self.assertEqual(probe.parse_sse_delta(event), {"content": "hello"})
        event = json.dumps({"choices": [{"delta": {"reasoning_content": "think"}}]})
        self.assertEqual(probe.parse_sse_delta(event), {"reasoning_content": "think"})

    def test_tool_calls_and_done(self):
        calls = [{"index": 0, "function": {"name": "get_weather", "arguments": "{}"}}]
        event = json.dumps({"choices": [{"delta": {"tool_calls": calls}}]})
        self.assertEqual(probe.parse_sse_delta(event)["tool_calls"], calls)
        self.assertIsNone(probe.parse_sse_delta("data: [DONE]"))

    def test_sse_lines_accept_bytes_and_multiline_data(self):
        lines = [b"data: {\"a\":\r\n", b"data: 1}\r\n", b"\r\n"]
        self.assertEqual(list(probe.iter_sse_data(lines)), ['{"a":\n1}'])


class MultipartTests(unittest.TestCase):
    def test_builder_contains_fields_file_and_boundary(self):
        body, content_type = probe.build_multipart(
            {"model": "kitten-asr-medium"},
            {"file": ("clip.wav", "audio/wav", b"RIFF-test")},
        )
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        boundary = content_type.split("boundary=", 1)[1].encode()
        self.assertIn(b'name="model"', body)
        self.assertIn(b"kitten-asr-medium", body)
        self.assertIn(b'filename="clip.wav"', body)
        self.assertIn(b"Content-Type: audio/wav", body)
        self.assertIn(b"RIFF-test", body)
        self.assertTrue(body.endswith(b"--" + boundary + b"--\r\n"))


class RedactionTests(unittest.TestCase):
    def test_keys_and_known_secret_are_redacted_recursively(self):
        secret = "test-only-secret-value"
        original = {
            "api_key": secret,
            "nested": {"authorization": "Bearer " + secret},
            "message": "prefix " + secret + " suffix",
            "usage": {"completion_tokens": 7, "output_tokens": 12},
        }
        clean = probe.redact_secrets(original, [secret])
        serialized = json.dumps(clean)
        self.assertNotIn(secret, serialized)
        self.assertEqual(clean["api_key"], probe.REDACTED)
        self.assertEqual(clean["nested"]["authorization"], probe.REDACTED)
        self.assertIn(probe.REDACTED, clean["message"])
        self.assertEqual(clean["usage"]["completion_tokens"], 7)
        self.assertEqual(clean["usage"]["output_tokens"], 12)
        self.assertEqual(original["api_key"], secret)  # input was not mutated


class PublicRepoSafetyTests(unittest.TestCase):
    """The probe script must be safe to commit to a public repository."""

    # Assembled from fragments so this test file itself never commits the
    # literal private hostnames/usernames/paths it scans the probe script for.
    PRIVATE_PATTERNS = (
        "e-" + "gineering",
        "david-" + "birks",
        "justin-" + "dickey",
        "/home/" + "david",
        "llm-" + "collective",
    )

    def _assert_clean(self, text, context):
        for pattern in self.PRIVATE_PATTERNS:
            self.assertNotIn(
                pattern, text, f"{context} contains private string {pattern!r}"
            )

    def test_module_source_has_no_private_strings(self):
        self._assert_clean(SCRIPT.read_text(encoding="utf-8"), "probe script source")

    def test_default_constants_are_generic(self):
        self._assert_clean(probe.DEFAULT_BASE_URL, "DEFAULT_BASE_URL")
        self._assert_clean(probe.DEFAULT_API_KEY_ENV, "DEFAULT_API_KEY_ENV")
        self.assertEqual(probe.DEFAULT_BASE_URL, "http://localhost:8000/v1")
        self.assertEqual(probe.DEFAULT_API_KEY_ENV, "OPENAI_API_KEY")
        self.assertEqual(probe.DEFAULT_SCRATCH.name, "probe_output")

    def test_no_owner_qualified_fallback_models(self):
        for variant in probe.LLM_VARIANTS:
            self.assertNotIn("fallback_models", variant)
            model = variant.get("model", "")
            self.assertNotIn("/", model)  # no owner/model usernames
            self._assert_clean(model, "LLM variant model")


if __name__ == "__main__":
    unittest.main()
