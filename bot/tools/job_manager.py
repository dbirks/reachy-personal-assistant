"""Background job lifecycle management for non-blocking assistant tools."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

import httpx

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
    reasoning_effort: str = "medium",
    http_client: httpx.AsyncClient | None = None,
) -> Callable[[str, str], Awaitable[str]]:
    """Build a runner for an OpenAI-compatible chat-completions backend.

    The key is used only in the authorization header and is never logged.
    """
    normalized_base_url = base_url.rstrip("/")

    async def run(query: str, kind: str) -> str:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": f"Complete this {kind} request concisely for a voice assistant.",
                },
                {"role": "user", "content": query},
            ],
            "reasoning_effort": reasoning_effort,
        }
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        if http_client is not None:
            response = await http_client.post(
                f"{normalized_base_url}/chat/completions", json=payload, headers=headers
            )
            return _extract_completion(response, api_key)
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                f"{normalized_base_url}/chat/completions", json=payload, headers=headers
            )
            return _extract_completion(response, api_key)

    return run


def _extract_completion(response: httpx.Response, api_key: str = "") -> str:
    """Extract text from a chat completion without exposing credentials."""
    try:
        response.raise_for_status()
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = " ".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The backend returned an empty completion.")
        return content.strip()
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        message = str(exc).replace(api_key, "[redacted]") if api_key else str(exc)
        raise RuntimeError(f"Background backend request failed: {message}") from exc


class BackgroundJobManager:
    """Run delegated requests without blocking the conversation loop."""

    def __init__(
        self,
        *,
        runner: Callable[[str, str], Awaitable[str]] | None = None,
        default_timeout_s: float = 45.0,
        max_concurrent: int = 4,
        dedup_window_s: float = 5.0,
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
