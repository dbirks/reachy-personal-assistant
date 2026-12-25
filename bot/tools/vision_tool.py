"""On-demand camera capture and multimodal vision descriptions."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

FrameProvider = Callable[[], bytes | Awaitable[bytes]]


class OnDemandVisionTool:
    """Capture a frame only when :meth:`describe` is explicitly called."""

    def __init__(
        self,
        frame_provider: FrameProvider | Any | None = None,
        *,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "",
        model: str = "vision-model",
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = 15.0,
        enabled: bool = True,
        available: bool = True,
    ) -> None:
        self.frame_provider = frame_provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._http_client = http_client
        self.timeout_s = timeout_s
        self.enabled = enabled
        self.available = available

    async def describe(self, question: str) -> str:
        """Describe one newly captured JPEG frame, or return a useful message."""
        if not self.enabled:
            return "Camera is disabled; enable it before describing the view."
        if not self.available or self.frame_provider is None:
            return "Camera is unavailable; no frame could be captured."
        if not question.strip():
            return "Please ask a specific question about the camera view."
        try:
            return await asyncio.wait_for(self._describe(question), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            return "Camera request timed out; please try again."
        except Exception as exc:
            # Inspect only for a safe category; never return exception text.
            message = str(exc).lower()
            if "disabled" in message:
                return "Camera is disabled; enable it before describing the view."
            if "unavailable" in message or "no frame" in message:
                return "Camera is unavailable; no frame could be captured."
            return "Camera is unavailable or the vision request failed; please try again."

    async def _describe(self, question: str) -> str:
        provider = self.frame_provider
        if hasattr(provider, "get_frame_jpeg"):
            provider = provider.get_frame_jpeg
        frame = provider()
        if hasattr(frame, "__await__"):
            frame = await frame
        if not isinstance(frame, (bytes, bytearray)) or not frame:
            return "Camera is unavailable; no JPEG frame could be captured."
        encoded = base64.b64encode(bytes(frame)).decode("ascii")
        image_url = f"data:image/jpeg;base64,{encoded}"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        if self._http_client is not None:
            response = await self._http_client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            return _vision_text(response)
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            return _vision_text(response)


def _vision_text(response: httpx.Response) -> str:
    """Extract a description from an OpenAI-compatible response."""
    response.raise_for_status()
    payload = response.json()
    content = payload["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Vision backend returned an empty description")
    return content.strip()
