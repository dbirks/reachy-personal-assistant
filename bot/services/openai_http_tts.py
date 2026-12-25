"""Streaming OpenAI-compatible HTTP text-to-speech adapter."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

logger = logging.getLogger(__name__)


class OpenAIHttpTTSService(TTSService):
    """Stream raw 16-bit mono PCM from an OpenAI-compatible speech endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "phonon-31m",
        voice: str | None = None,
        sample_rate: int = 24000,
        speed: float = 1.0,
        chunk_size: int = 4096,
        timeout_s: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._api_key = api_key
        self._model = model
        self._voice = voice
        self._speed = speed
        self._chunk_size = chunk_size
        self._timeout_s = timeout_s
        self._owns_http_client = http_client is None
        self._http_client = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=timeout_s)
        )
        if kwargs.get("settings") is None:
            kwargs["settings"] = TTSSettings(
                model=model, voice=voice or "default", language=None
            )
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._sample_rate = sample_rate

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

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if not text.strip():
            return

        payload: dict[str, Any] = {
            "model": self._model,
            "input": text,
            "response_format": "pcm",
        }
        if self._voice:
            payload["voice"] = self._voice
        if self._speed != 1.0:
            payload["speed"] = self._speed
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        carry = b""
        yield TTSStartedFrame(context_id=context_id)

        try:
            async with self._http_client.stream(
                "POST",
                f"{self._base_url}/audio/speech",
                json=payload,
                headers=headers,
                timeout=self._timeout_s,
            ) as response:
                if not 200 <= response.status_code < 300:
                    logger.error("TTS request failed with HTTP %s", response.status_code)
                    yield ErrorFrame(error=f"TTS request failed with HTTP {response.status_code}")
                else:
                    # No chunker here: httpx would otherwise wait to fill the
                    # requested size instead of forwarding arriving audio.
                    async for raw in response.aiter_bytes():
                        data = carry + raw
                        aligned_length = len(data) - (len(data) % 2)
                        aligned, carry = data[:aligned_length], data[aligned_length:]
                        step = max(2, (self._chunk_size // 2) * 2)
                        for offset in range(0, len(aligned), step):
                            yield TTSAudioRawFrame(
                                audio=aligned[offset : offset + step],
                                sample_rate=self.sample_rate,
                                num_channels=1,
                                context_id=context_id,
                            )
        except asyncio.CancelledError:
            # The async response context closes the stream before propagating.
            raise
        except httpx.HTTPError as exc:
            message = self._redact(str(exc))
            logger.error("TTS request failed: %s", message)
            yield ErrorFrame(error=f"TTS request failed: {message}")

        if carry:
            logger.warning("TTS stream ended with an incomplete PCM sample; dropping it")
        yield TTSStoppedFrame(context_id=context_id)
