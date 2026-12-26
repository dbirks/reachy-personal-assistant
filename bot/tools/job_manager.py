"""Background job lifecycle management for non-blocking assistant tools."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

import httpx

from .web_search import SearchResult, async_web_search, format_search_results

logger = logging.getLogger(__name__)

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled", "timed_out"]


@dataclass
class BackgroundJob:
    """A serializable snapshot of one delegated piece of work."""

    job_id: str
    query: str
    kind: str = "research"
    status: JobStatus = "queued"
    created_ts: float = field(default_factory=time.time)
    started_ts: float | None = None
    finished_ts: float | None = None
    result_summary: str | None = None
    error: str | None = None
    delivered: bool = False


def make_mock_slow_runner(delay_s: float = 3.0) -> Callable[[str, str], Awaitable[str]]:
    """Return a deterministic runner that finishes after a short delay."""

    async def run(query: str, kind: str) -> str:
        await asyncio.sleep(delay_s)
        return f"Mock {kind} result for {query!r}: Could you look that up? ... anyway, what were we talking about?"

    return run


def make_openai_backend_runner(
    base_url: str,
    api_key: str,
    model: str,
    *,
    reasoning_effort: str = "medium",
    enable_web_search: bool = True,
    max_tool_rounds: int = 3,
    timeout_s: float = 45.0,
    http_client: httpx.AsyncClient | None = None,
    search_fn: Callable[..., Awaitable[list[SearchResult]]] | None = None,
) -> Callable[[str, str], Awaitable[str]]:
    """Build a reasoning runner with an optional bounded web-search tool loop."""
    normalized_base_url = base_url.rstrip("/")
    max_tool_rounds = max(0, int(max_tool_rounds))

    async def run(query: str, kind: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    f"Answer this {kind} request for a voice assistant with a clear "
                    "spoken summary in 2-4 sentences. No markdown, no bullet "
                    "points, and no raw URLs. Use web search when useful."
                ),
            },
            {"role": "user", "content": query},
        ]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for current information.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]

        async def run_with_client(client: httpx.AsyncClient) -> str:
            current_messages = list(messages)
            tool_rounds = 0
            while True:
                payload = {
                    "model": model,
                    "messages": current_messages,
                    "reasoning_effort": reasoning_effort,
                }
                # Only offer the search tool while rounds remain; once the
                # limit is reached the request omits "tools" entirely so the
                # backend produces a normal synthesis completion instead of
                # being tempted into another tool call.
                if enable_web_search and tool_rounds < max_tool_rounds:
                    payload["tools"] = tools
                try:
                    response = await client.post(
                        f"{normalized_base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                        timeout=timeout_s,
                    )
                except httpx.HTTPError as exc:
                    error_message = str(exc).replace(api_key, "[redacted]") if api_key else str(exc)
                    raise RuntimeError(
                        f"Background backend request failed: {error_message}"
                    ) from exc
                message = _extract_message(response, api_key)
                raw_calls = message.get("tool_calls") or []
                calls = raw_calls if isinstance(raw_calls, list) else []
                web_call = next(
                    (
                        call
                        for call in calls
                        if isinstance(call, dict)
                        and isinstance(call.get("function"), dict)
                        and call["function"].get("name") == "web_search"
                    ),
                    None,
                )
                if not enable_web_search or web_call is None:
                    return _extract_completion(response, api_key)
                if tool_rounds >= max_tool_rounds:
                    # Defensive fallback: "tools" is omitted at this point, so
                    # a backend should never emit a tool call anymore. If it
                    # somehow still does, fail loudly instead of looping.
                    raise RuntimeError("Background backend exceeded its web-search rounds.")
                function = web_call["function"]
                try:
                    raw_arguments = function.get("arguments", "{}")
                    arguments = (
                        json.loads(raw_arguments)
                        if isinstance(raw_arguments, str)
                        else raw_arguments
                    )
                except (ValueError, TypeError):
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                search_query = arguments.get("query")
                if not isinstance(search_query, str) or not search_query.strip():
                    search_query = query
                assistant_message = dict(message)
                assistant_message["role"] = "assistant"
                assistant_message["tool_calls"] = [web_call]
                current_messages.append(assistant_message)
                try:
                    if search_fn is None:
                        results = await async_web_search(search_query, http_client=client)
                    else:
                        results = await search_fn(search_query)
                except Exception as exc:
                    logger.warning("Web search tool failed: %s", exc)
                    results = []
                current_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(web_call.get("id", "")),
                        "content": format_search_results(results),
                    }
                )
                tool_rounds += 1
                if enable_web_search and tool_rounds == max_tool_rounds:
                    # Nudge the model once into a final spoken summary so it
                    # does not emit tool-call syntax in plain text.
                    current_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You have reached the search limit. Summarize "
                                "your answer now in 2-4 spoken sentences."
                            ),
                        }
                    )

        if http_client is not None:
            return await run_with_client(http_client)
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            return await run_with_client(client)

    return run


def _extract_message(response: httpx.Response, api_key: str = "") -> dict:
    """Extract a chat message while keeping credentials out of errors."""
    try:
        response.raise_for_status()
        payload = response.json()
        message = payload["choices"][0]["message"]
        if not isinstance(message, dict):
            raise TypeError("The backend returned an invalid message.")
        return message
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        error_message = str(exc).replace(api_key, "[redacted]") if api_key else str(exc)
        raise RuntimeError(f"Background backend request failed: {error_message}") from exc


def _extract_completion(response: httpx.Response, api_key: str = "") -> str:
    """Extract text from a chat completion without exposing credentials."""
    message = _extract_message(response, api_key)
    try:
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The backend returned an empty completion.")
        return content.strip()
    except (ValueError, TypeError) as exc:
        error_message = str(exc).replace(api_key, "[redacted]") if api_key else str(exc)
        raise RuntimeError(f"Background backend request failed: {error_message}") from exc


class BackgroundJobManager:
    """Run delegated requests without blocking the conversation loop."""

    def __init__(
        self,
        *,
        runner: Callable[[str, str], Awaitable[str]] | None = None,
        default_timeout_s: float = 45.0,
        max_concurrent: int = 4,
        dedup_window_s: float = 5.0,
        on_job_finished: Callable[[BackgroundJob], Awaitable[None] | None] | None = None,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        self._runner = runner or make_mock_slow_runner()
        self._default_timeout_s = default_timeout_s
        self._dedup_window_s = dedup_window_s
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._jobs: dict[str, BackgroundJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._next_id = 0
        self._on_job_finished = on_job_finished

    def set_on_job_finished(
        self, callback: Callable[[BackgroundJob], Awaitable[None] | None] | None
    ) -> None:
        """Subscribe to terminal job notifications after construction."""
        self._on_job_finished = callback

    async def _notify_job_finished(self, job: BackgroundJob) -> None:
        callback = self._on_job_finished
        if callback is None:
            return
        try:
            result = callback(job)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("Background job finished callback failed for %s", job.job_id)

    def submit(
        self, query: str, kind: str = "research", timeout_s: float | None = None
    ) -> BackgroundJob:
        """Create and schedule a job, returning before its runner finishes."""
        now = time.time()
        for existing in self._jobs.values():
            if (
                existing.query == query
                and existing.status in {"queued", "running"}
                and now - existing.created_ts <= self._dedup_window_s
            ):
                return existing

        self._next_id += 1
        job = BackgroundJob(
            job_id=f"job-{self._next_id}", query=query, kind=kind, created_ts=now
        )
        self._jobs[job.job_id] = job
        timeout = self._default_timeout_s if timeout_s is None else timeout_s
        self._tasks[job.job_id] = asyncio.create_task(self._execute(job, timeout))
        return job

    async def _run(self, job: BackgroundJob) -> None:
        async with self._semaphore:
            job.status = "running"
            job.started_ts = time.time()
            job.result_summary = await self._runner(job.query, job.kind)

    async def _execute(self, job: BackgroundJob, timeout_s: float) -> None:
        try:
            await asyncio.wait_for(self._run(job), timeout=timeout_s)
            job.status = "completed"
        except asyncio.TimeoutError:
            job.status = "timed_out"
            job.error = f"Background job exceeded {timeout_s:g} seconds."
        except asyncio.CancelledError:
            job.status = "cancelled"
            raise
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc) or exc.__class__.__name__
        finally:
            if job.status in {"completed", "failed", "cancelled", "timed_out"}:
                job.finished_ts = time.time()
            if job.status in {"completed", "failed", "timed_out"}:
                await self._notify_job_finished(job)

    def cancel(self, job_id: str) -> bool:
        """Cancel an active job; return False for unknown or finished jobs."""
        job = self._jobs.get(job_id)
        task = self._tasks.get(job_id)
        if job is None or job.status not in {"queued", "running"}:
            return False
        job.status = "cancelled"
        job.finished_ts = time.time()
        if task is not None:
            task.cancel()
        return True

    def cancel_all(self) -> int:
        """Cancel all active jobs, returning the number cancelled."""
        active = [
            job.job_id
            for job in self._jobs.values()
            if job.status in {"queued", "running"}
        ]
        for job_id in active:
            self.cancel(job_id)
        return len(active)

    def get(self, job_id: str) -> BackgroundJob | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[BackgroundJob]:
        return list(self._jobs.values())

    def pop_ready_results(self) -> list[BackgroundJob]:
        """Return each finished, undelivered result exactly once."""
        ready = [
            job
            for job in self._jobs.values()
            if job.status in {"completed", "failed", "timed_out"} and not job.delivered
        ]
        for job in ready:
            job.delivered = True
        return ready
