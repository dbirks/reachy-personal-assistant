"""Chat-model construction and spoken-text cleanup helpers."""

from __future__ import annotations

import re
from typing import Any

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService


def build_llm_extra_body(config: Any) -> dict[str, Any]:
    """Build provider-specific options without importing the bot config module."""
    extra: dict[str, Any] = {}
    reasoning_effort = getattr(config, "reasoning_effort", None)
    enable_thinking = getattr(config, "enable_thinking", None)
    if reasoning_effort and reasoning_effort != "none":
        extra["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        extra["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    return extra


def create_chat_llm(config: Any, *, api_key: str, base_url: str) -> OpenAILLMService:
    """Create a Pipecat OpenAI-compatible LLM service from runtime config."""
    extra_body = build_llm_extra_body(config)
    return OpenAILLMService(
        api_key=api_key,
        base_url=base_url,
        settings=OpenAILLMService.Settings(
            model=config.model,
            temperature=config.temperature,
            system_instruction=getattr(config, "system_prompt", None),
            extra={"extra_body": extra_body} if extra_body else {},
        ),
    )


class SpokenTextSanitizerProcessor(FrameProcessor):
    """Remove reasoning and presentation markup from streamed LLM text."""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"
    _URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
    _BULLET_RE = re.compile(r"(?m)^[ \t]*[-*][ \t]+")

    def __init__(self) -> None:
        super().__init__()
        self._in_think = False
        self._buffer = ""
        self._pending_whitespace = ""
        self._has_output = False

    def _reset(self) -> None:
        self._in_think = False
        self._buffer = ""
        self._pending_whitespace = ""
        self._has_output = False

    @staticmethod
    def _partial_tag_length(text: str, tag: str) -> int:
        for size in range(min(len(text), len(tag) - 1), 0, -1):
            if text.endswith(tag[:size]):
                return size
        return 0

    def _visible_text(self, text: str) -> str:
        """Consume streamed text, retaining only a possible split tag."""
        self._buffer += text
        output: list[str] = []
        while self._buffer:
            if self._in_think:
                end = self._buffer.find(self._CLOSE_TAG)
                if end >= 0:
                    self._buffer = self._buffer[end + len(self._CLOSE_TAG) :]
                    self._in_think = False
                    continue
                keep = self._partial_tag_length(self._buffer, self._CLOSE_TAG)
                self._buffer = self._buffer[-keep:] if keep else ""
                break

            start = self._buffer.find(self._OPEN_TAG)
            if start >= 0:
                output.append(self._buffer[:start])
                self._buffer = self._buffer[start + len(self._OPEN_TAG) :]
                self._in_think = True
                continue
            keep = self._partial_tag_length(self._buffer, self._OPEN_TAG)
            safe_end = len(self._buffer) - keep
            output.append(self._buffer[:safe_end])
            self._buffer = self._buffer[safe_end:]
            break
        return "".join(output)

    def _clean(self, text: str) -> str:
        text = self._visible_text(text)
        text = self._URL_RE.sub("", text)
        text = self._BULLET_RE.sub("", text)
        return text.replace("**", "").replace("__", "").replace("`", "")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, (LLMFullResponseStartFrame, LLMFullResponseEndFrame, InterruptionFrame)):
            self._reset()
        if isinstance(frame, InterruptionFrame) and self._task_manager is None:
            # Standalone processors have no pipeline tasks or metrics to stop.
            pass
        else:
            await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            cleaned = self._clean(frame.text)
            core = cleaned.strip()
            if not core:
                self._pending_whitespace += cleaned
                return
            leading = cleaned[: len(cleaned) - len(cleaned.lstrip())]
            trailing = cleaned[len(cleaned.rstrip()) :]
            prefix = self._pending_whitespace + leading
            self._pending_whitespace = ""
            if not self._has_output:
                prefix = ""
            self._pending_whitespace = trailing
            text = prefix + core
            if text.strip():
                await self.push_frame(LLMTextFrame(text=text), direction)
                self._has_output = True
            return
        await self.push_frame(frame, direction)
