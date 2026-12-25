"""Offline tests for non-blocking tools and on-demand vision."""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from tools.async_tools import (
    NaturalPauseResultInjector,
    build_async_tools_schema,
    register_async_tools,
)
from tools.job_manager import (
    BackgroundJobManager,
    make_mock_slow_runner,
    make_openai_backend_runner,
)
from tools.vision_tool import OnDemandVisionTool


async def wait_for_status(job, status: str) -> None:
    async with asyncio.timeout(1):
        while job.status != status:
            await asyncio.sleep(0.001)


class BackgroundJobManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_submit_is_immediate_and_deduplicates_active_query(self) -> None:
        release = asyncio.Event()

        async def runner(query: str, kind: str) -> str:
            await release.wait()
            return "finished"

        manager = BackgroundJobManager(runner=runner)
        before = time.perf_counter()
        job = manager.submit("find the manual")
        elapsed = time.perf_counter() - before
        self.assertLess(elapsed, 0.05)
        self.assertIs(manager.submit("find the manual"), job)
        self.assertEqual(len(manager.list_jobs()), 1)
        release.set()
        await wait_for_status(job, "completed")
        self.assertEqual(job.result_summary, "finished")

    async def test_cancel_stops_runner_and_cancel_all_cleans_up(self) -> None:
        cancelled = asyncio.Event()

        async def runner(query: str, kind: str) -> str:
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()
            return "unreachable"

        manager = BackgroundJobManager(runner=runner)
        first = manager.submit("first")
        second = manager.submit("second")
        third = manager.submit("third")
        await asyncio.sleep(0)
        self.assertTrue(manager.cancel(first.job_id))
        self.assertEqual(manager.cancel_all(), 2)
        await asyncio.wait_for(cancelled.wait(), 1)
        self.assertEqual(first.status, "cancelled")
        self.assertEqual(second.status, "cancelled")
        self.assertEqual(third.status, "cancelled")
        self.assertFalse(manager.cancel(first.job_id))

    async def test_timeout_failure_and_one_time_results(self) -> None:
        async def slow(query: str, kind: str) -> str:
            await asyncio.sleep(1)
            return "too late"

        manager = BackgroundJobManager(runner=slow)
        job = manager.submit("slow", timeout_s=0.01)
        await wait_for_status(job, "timed_out")
        self.assertIsNotNone(job.finished_ts)
        self.assertEqual(manager.pop_ready_results(), [job])
        self.assertEqual(manager.pop_ready_results(), [])
        self.assertTrue(job.delivered)

        async def fail(query: str, kind: str) -> str:
            raise RuntimeError("backend unavailable")

        failing_manager = BackgroundJobManager(runner=fail)
        failed = failing_manager.submit("failure")
        await wait_for_status(failed, "failed")
        self.assertIn("backend unavailable", failed.error or "")
        self.assertEqual(failing_manager.pop_ready_results(), [failed])

    async def test_default_mock_runner_is_deterministic(self) -> None:
        manager = BackgroundJobManager(runner=make_mock_slow_runner(0))
        job = manager.submit("question")
        await wait_for_status(job, "completed")
        self.assertIn("what were we talking about?", job.result_summary or "")

    async def test_openai_backend_runner_uses_mock_transport(self) -> None:
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "Research complete."}}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            runner = make_openai_backend_runner(
                "http://localhost:8000/v1",
                "test-key",
                "heavy-test",
                http_client=client,
            )
            result = await runner("Find a manual", "research")

        self.assertEqual(result, "Research complete.")
        self.assertEqual(len(requests), 1)
        payload = json.loads(requests[0].content)
        self.assertEqual(payload["model"], "heavy-test")
        self.assertEqual(payload["messages"][-1]["content"], "Find a manual")
        self.assertEqual(requests[0].headers["Authorization"], "Bearer test-key")


class FakeLLM:
    def __init__(self) -> None:
        self.registrations = {}

    def register_function(self, name, handler, *, cancel_on_interruption=False, timeout_secs=None):
        self.registrations[name] = {
            "handler": handler,
            "cancel_on_interruption": cancel_on_interruption,
            "timeout_secs": timeout_secs,
        }


class AsyncToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_schema_and_registration_preserve_background_work(self) -> None:
        schema = build_async_tools_schema(include_vision=True)
        names = {tool.name for tool in schema.standard_tools}
        self.assertEqual(
            names,
            {
                "delegate_background_task",
                "check_background_jobs",
                "cancel_background_job",
                "describe_camera_view",
            },
        )

        async def runner(query: str, kind: str) -> str:
            await asyncio.sleep(0.02)
            return "done"

        manager = BackgroundJobManager(runner=runner)
        llm = FakeLLM()
        register_async_tools(llm, manager)
        self.assertTrue(all(item["cancel_on_interruption"] is False for item in llm.registrations.values()))
        callback = AsyncMock()
        params = SimpleNamespace(
            arguments={"query": "research this", "kind": "research"},
            result_callback=callback,
        )
        await llm.registrations["delegate_background_task"]["handler"](params)
        result = callback.await_args.args[0]
        self.assertEqual(result["status"], "started")
        self.assertNotEqual(result["status"], "completed")
        self.assertIn("keep chatting", result["message"])
        manager.cancel_all()
        await asyncio.sleep(0)

    async def test_pause_injector_waits_for_both_speakers_and_delivers_once(self) -> None:
        async def runner(query: str, kind: str) -> str:
            return "The answer is ready."

        manager = BackgroundJobManager(runner=runner)
        job = manager.submit("question")
        await wait_for_status(job, "completed")
        context = LLMContext()
        callback = AsyncMock()
        injector = NaturalPauseResultInjector(
            manager, context=context, callback=callback, enable_direct_mode=True
        )

        injector.user_speaking = True
        await injector.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        callback.assert_not_awaited()
        injector.user_speaking = False
        injector.bot_speaking = True
        await injector.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        callback.assert_not_awaited()

        injector.bot_speaking = False
        await injector.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        callback.assert_awaited_once()
        self.assertEqual(len(context.messages), 1)
        self.assertIn("The answer is ready.", context.messages[0]["content"])
        await injector.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        callback.assert_awaited_once()


class VisionToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_or_missing_camera_does_not_capture(self) -> None:
        calls = 0

        def provider() -> bytes:
            nonlocal calls
            calls += 1
            return b"jpeg"

        disabled = OnDemandVisionTool(provider, enabled=False)
        self.assertIn("disabled", (await disabled.describe("what is this?")).lower())
        missing = OnDemandVisionTool()
        self.assertIn("unavailable", (await missing.describe("what is this?")).lower())
        self.assertEqual(calls, 0)

    async def test_vision_sends_one_jpeg_data_url_through_mock_transport(self) -> None:
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "A red cup is on the table."}}]}
            )

        captures = 0

        def provider() -> bytes:
            nonlocal captures
            captures += 1
            return b"\xff\xd8jpeg\xff\xd9"

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            tool = OnDemandVisionTool(
                provider,
                base_url="http://localhost:8000/v1",
                api_key="test-key",
                model="vision-test",
                http_client=client,
            )
            self.assertEqual(captures, 0)
            description = await tool.describe("What is on the table?")

        self.assertEqual(description, "A red cup is on the table.")
        self.assertEqual(captures, 1)
        self.assertEqual(len(requests), 1)
        payload = json.loads(requests[0].content)
        content = payload["messages"][0]["content"]
        self.assertEqual(content[0]["text"], "What is on the table?")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
