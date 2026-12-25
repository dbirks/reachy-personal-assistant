"""OpenAI-compatible HTTP speech-to-text adapter for Pipecat 1.x."""

from __future__ import annotations

import asyncio
import io
import logging
import wave
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

import httpx

from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService

logger = logging.getLogger(__name__)


def pcm16_to_wav_bytes(pcm: bytes, sample_rate: int = 16000, num_channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit PCM in a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(num_channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


class OpenAIHttpSTTService(SegmentedSTTService):
    """Transcribe PCM segments through an OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "nemotron-3-5-asr-0-6b",
        sample_rate: int = 16000,
        trailing_silence_secs: float = 0.5,
        timeout_s: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout_s = timeout_s
        self._owns_http_client = http_client is None
        self._http_client = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=timeout_s)
        )
        if kwargs.get("settings") is None:
            kwargs["settings"] = STTSettings(model=model, language=None)
        kwargs.setdefault("ttfs_p99_latency", 0.8)
        super().__init__(
            sample_rate=sample_rate,
            trailing_silence_secs=trailing_silence_secs,
            **kwargs,
        )
        # Direct run_stt() callers do not necessarily send a setup frame.
        self._sample_rate = sample_rate

    @property
    def wants_wav_segments(self) -> bool:
        # This adapter, rather than the base class, owns WAV encoding.
        return False

    def _redact(self, value: str) -> str:
        if self._api_key:
            return value.replace(self._api_key, "[redacted]")
        return value

    async def _close_http_client(self) -> None:
        if self._owns_http_client:
            await self._http_client.aclose()

    async def stop(self, frame: Any) -> None:
        try:
            await super().stop(frame)
        finally:
            await self._close_http_client()

    async def cancel(self, frame: Any) -> None:
        try:
            await super().cancel(frame)
        finally:
            await self._close_http_client()

    async def cleanup(self) -> None:
        try:
            await super().cleanup()
        finally:
            await self._close_http_client()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if not audio:
            return

        wav_bytes = pcm16_to_wav_bytes(audio, self.sample_rate)
        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            response = await self._http_client.post(
                f"{self._base_url}/audio/transcriptions",
                data={"model": self._model, "response_format": "json"},
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
                headers=headers,
                timeout=self._timeout_s,
            )
            if not 200 <= response.status_code < 300:
                logger.error("STT request failed with HTTP %s", response.status_code)
                yield ErrorFrame(error=f"STT request failed with HTTP {response.status_code}")
                return

            try:
                payload: Any = response.json()
            except ValueError:
                text = response.text
            else:
                if isinstance(payload, dict):
                    text = payload.get("text", "")
                elif isinstance(payload, str):
                    text = payload
                else:
                    text = ""
            text = str(text or "").strip()
            if text:
                yield TranscriptionFrame(
                    text=text,
                    user_id=self._user_id,
                    timestamp=datetime.now(UTC).isoformat(),
                )
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            message = self._redact(str(exc))
            logger.error("STT request failed: %s", message)
            yield ErrorFrame(error=f"STT request failed: {message}")
