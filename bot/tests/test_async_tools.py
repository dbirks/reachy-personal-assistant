"""Offline tests for non-blocking tools and on-demand vision."""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    LLMRunFrame,
    StartFrame,
    TextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from tools.async_tools import (
    ROBOT_MOTION_TOOLS_INSTRUCTION,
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
from tools.web_search import SearchResult, async_web_search, format_search_results
from tools.volume_tool import SpeakerVolumeController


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


    async def test_openai_backend_runner_runs_bounded_search_tool_loop(self) -> None:
        requests = []
        search_calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call-1",
                                            "type": "function",
                                            "function": {
                                                "name": "web_search",
                                                "arguments": json.dumps({"query": "latest news"}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "A clean spoken answer."}}]}
            )

        async def search_fn(query: str):
            search_calls.append(query)
            return [SearchResult("Latest", "Current information", "https://example.com", "test")]

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            runner = make_openai_backend_runner(
                "http://localhost:8000/v1",
                "test-key",
                "reasoning-test",
                reasoning_effort="medium",
                enable_web_search=True,
                search_fn=search_fn,
                http_client=client,
            )
            result = await runner("Find latest news", "research")

        self.assertEqual(result, "A clean spoken answer.")
        self.assertEqual(search_calls, ["latest news"])
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["reasoning_effort"], "medium")
        self.assertEqual(requests[0]["tools"][0]["function"]["name"], "web_search")
        self.assertEqual(
            [message["role"] for message in requests[1]["messages"]],
            ["system", "user", "assistant", "tool"],
        )
        self.assertIn("Current information", requests[1]["messages"][-1]["content"])

    async def test_openai_backend_runner_synthesizes_when_search_rounds_exhausted(self) -> None:
        requests = []
        search_calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            requests.append(payload)
            if len(requests) <= 2:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": f"call-{len(requests)}",
                                            "type": "function",
                                            "function": {
                                                "name": "web_search",
                                                "arguments": json.dumps(
                                                    {"query": "first" if len(requests) == 1 else "second"}
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Here is the synthesized answer."}}]}
            )

        async def search_fn(query: str):
            search_calls.append(query)
            return [SearchResult("Latest", "Current information", "https://example.com", "test")]

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            runner = make_openai_backend_runner(
                "http://localhost:8000/v1",
                "test-key",
                "reasoning-test",
                reasoning_effort="medium",
                enable_web_search=True,
                max_tool_rounds=2,
                search_fn=search_fn,
                http_client=client,
            )
            result = await runner("Find the latest news", "research")

        self.assertEqual(result, "Here is the synthesized answer.")
        self.assertEqual(search_calls, ["first", "second"])
        self.assertEqual(len(requests), 3)
        self.assertIn("tools", requests[0])
        self.assertIn("tools", requests[1])
        self.assertNotIn("tools", requests[2])


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_duckduckgo_html_is_normalized_and_formatted(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            return httpx.Response(
                200,
                text="""
                <div class="result"><a class="result__a"
                  href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle">
                  Example <b>title</b></a>
                  <a class="result__snippet">A &amp; <b>useful</b> snippet</a></div>
                """,
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results = await async_web_search("example", http_client=client)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Example title")
        self.assertEqual(results[0].snippet, "A & useful snippet")
        self.assertEqual(results[0].url, "https://example.com/article")
        self.assertEqual(results[0].source, "DuckDuckGo")
        self.assertIn("- Example title:", format_search_results(results))

    async def test_duckduckgo_json_is_normalized(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "RelatedTopics": [
                        {"Text": "Python - language", "FirstURL": "https://python.org"}
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results = await async_web_search("Python", http_client=client)
        self.assertEqual(results[0].title, "Python")
        self.assertEqual(results[0].url, "https://python.org")

    async def test_wikipedia_fallback_handles_empty_and_error_responses(self) -> None:
        for status in (200, 500):
            with self.subTest(status=status):
                def handler(request: httpx.Request, status: int = status) -> httpx.Response:
                    if "duckduckgo" in str(request.url):
                        return httpx.Response(status, text="" if status == 200 else "error")
                    return httpx.Response(
                        200,
                        json={
                            "query": {
                                "search": [
                                    {
                                        "title": "Example",
                                        "snippet": "<b>Wikipedia</b> summary",
                                        "pageid": 42,
                                    }
                                ]
                            }
                        },
                    )

                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                    results = await async_web_search("example", http_client=client)
                self.assertEqual(results[0].source, "Wikipedia")
                self.assertEqual(results[0].snippet, "Wikipedia summary")
                self.assertEqual(results[0].url, "https://en.wikipedia.org/?curid=42")

    async def test_network_errors_return_an_empty_list(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            self.assertEqual(await async_web_search("offline", http_client=client), [])

    async def test_requests_carry_honest_descriptive_user_agent(self) -> None:
        captured: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append((str(request.url), request.headers.get("User-Agent", "")))
            if "duckduckgo" in str(request.url):
                # Return no results so the search falls through to Wikipedia.
                return httpx.Response(200, text="")
            return httpx.Response(
                200,
                json={"query": {"search": [{"title": "Example", "pageid": 1}]}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results = await async_web_search("example", http_client=client)

        # Both DuckDuckGo and Wikipedia must have been contacted.
        self.assertEqual({source for source in ("duckduckgo", "wikipedia")
                          if any(source in url for url, _ in captured)},
                         {"duckduckgo", "wikipedia"})
        self.assertEqual(results[0].source, "Wikipedia")
        # Every request must advertise an honest descriptive User-Agent.
        self.assertTrue(captured)
        for url, user_agent in captured:
            self.assertTrue(
                user_agent.startswith("ReachyPersonalAssistant/"),
                f"missing descriptive User-Agent for {url}: {user_agent!r}",
            )
        # The constant is exported and matches the prefix we assert on.
        from tools.web_search import DEFAULT_USER_AGENT

        self.assertTrue(DEFAULT_USER_AGENT.startswith("ReachyPersonalAssistant/"))


class FakeLLM:
    def __init__(self) -> None:
        self.registrations = {}

    def register_function(self, name, handler, *, cancel_on_interruption=False, timeout_secs=None):
        self.registrations[name] = {
            "handler": handler,
            "cancel_on_interruption": cancel_on_interruption,
            "timeout_secs": timeout_secs,
        }


class RecordingInjector(NaturalPauseResultInjector):
    """Injector that records pushed frames instead of forwarding them."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pushed_frames: list[tuple] = []

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM) -> None:
        self.pushed_frames.append((frame, direction))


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


    async def test_process_frame_forwards_start_and_arbitrary_frames_downstream(self) -> None:
        manager = BackgroundJobManager(runner=make_mock_slow_runner(0))
        injector = RecordingInjector(manager, enable_direct_mode=True)
        start = StartFrame()
        text = TextFrame(text="hello")
        await injector.process_frame(start, FrameDirection.DOWNSTREAM)
        await injector.process_frame(text, FrameDirection.DOWNSTREAM)
        self.assertEqual(
            injector.pushed_frames,
            [(start, FrameDirection.DOWNSTREAM), (text, FrameDirection.DOWNSTREAM)],
        )

    async def test_inject_ready_results_pushes_llm_run_frame_upstream(self) -> None:
        async def runner(query: str, kind: str) -> str:
            return "done"

        manager = BackgroundJobManager(runner=runner)
        job = manager.submit("question")
        await wait_for_status(job, "completed")
        injector = RecordingInjector(manager, callback=None, enable_direct_mode=True)
        await injector.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await injector.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        runs = [
            (frame, direction)
            for frame, direction in injector.pushed_frames
            if isinstance(frame, LLMRunFrame)
        ]
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0][1], FrameDirection.UPSTREAM)

    async def test_job_finished_delivers_immediately_when_room_is_quiet(self) -> None:
        async def runner(query: str, kind: str) -> str:
            return "Ready now."

        manager = BackgroundJobManager(runner=runner)
        context = LLMContext()
        callback = AsyncMock()
        injector = NaturalPauseResultInjector(
            manager, context=context, callback=callback, enable_direct_mode=True
        )
        await injector.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        job = manager.submit("question")
        await wait_for_status(job, "completed")
        async with asyncio.timeout(1):
            while callback.await_count == 0:
                await asyncio.sleep(0.001)
        callback.assert_awaited_once()
        self.assertIn("Ready now.", context.messages[0]["content"])

    async def test_notify_job_finished_is_safe_before_pipeline_starts(self) -> None:
        async def runner(query: str, kind: str) -> str:
            return "Ready later."

        manager = BackgroundJobManager(runner=runner)
        context = LLMContext()
        callback = AsyncMock()
        injector = NaturalPauseResultInjector(
            manager, context=context, callback=callback, enable_direct_mode=True
        )
        job = manager.submit("question")
        await wait_for_status(job, "completed")
        # Must not raise (no TaskManager yet) and must keep the result queued
        # for the next natural pause.
        await injector.notify_job_finished()
        callback.assert_not_awaited()
        self.assertEqual(manager.pop_ready_results(), [job])

    async def test_job_finished_defers_until_user_stops_speaking(self) -> None:
        async def runner(query: str, kind: str) -> str:
            return "Ready after pause."

        manager = BackgroundJobManager(runner=runner)
        context = LLMContext()
        callback = AsyncMock()
        injector = NaturalPauseResultInjector(
            manager, context=context, callback=callback, enable_direct_mode=True
        )
        injector.user_speaking = True
        job = manager.submit("question")
        await wait_for_status(job, "completed")
        await asyncio.sleep(0)
        callback.assert_not_awaited()
        await injector.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        callback.assert_awaited_once()
        await injector.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        callback.assert_awaited_once()
        self.assertEqual(len(context.messages), 1)


class VolumeToolTests(unittest.IsolatedAsyncioTestCase):
    @patch("tools.volume_tool.subprocess.run", side_effect=AssertionError("real pactl"))
    def test_volume_up_down_set_and_clamp_with_fake_pactl(self, _run) -> None:
        state = {"volume": 95}
        commands = []

        def runner(command):
            commands.append(command)
            if command[1] == "get-sink-volume":
                return SimpleNamespace(
                    returncode=0, stdout=f"Volume: {state['volume']}%"
                )
            if command[1] == "set-sink-volume":
                state["volume"] = int(command[-1].rstrip("%"))
            return SimpleNamespace(returncode=0, stdout="")

        controller = SpeakerVolumeController(sink="test-sink", runner=runner)
        self.assertEqual(
            controller.adjust("get"), {"status": "ok", "volume_percent": 95}
        )
        self.assertEqual(
            controller.adjust("up"),
            {"status": "ok", "action": "up", "volume_percent": 110},
        )
        state["volume"] = 140
        self.assertEqual(
            controller.adjust("up"),
            {"status": "ok", "action": "up", "volume_percent": 150},
        )
        state["volume"] = 15
        self.assertEqual(
            controller.adjust("down", step=50),
            {"status": "ok", "action": "down", "volume_percent": 10},
        )
        self.assertEqual(
            controller.adjust("set", level=5),
            {"status": "ok", "action": "set", "volume_percent": 10},
        )
        self.assertEqual(
            controller.adjust("set", level=200),
            {"status": "ok", "action": "set", "volume_percent": 150},
        )
        self.assertEqual(
            commands,
            [
                ["pactl", "get-sink-volume", "test-sink"],
                ["pactl", "get-sink-volume", "test-sink"],
                ["pactl", "set-sink-mute", "test-sink", "0"],
                ["pactl", "set-sink-volume", "test-sink", "110%"],
                ["pactl", "get-sink-volume", "test-sink"],
                ["pactl", "set-sink-mute", "test-sink", "0"],
                ["pactl", "set-sink-volume", "test-sink", "150%"],
                ["pactl", "get-sink-volume", "test-sink"],
                ["pactl", "set-sink-mute", "test-sink", "0"],
                ["pactl", "set-sink-volume", "test-sink", "10%"],
                ["pactl", "set-sink-mute", "test-sink", "0"],
                ["pactl", "set-sink-volume", "test-sink", "10%"],
                ["pactl", "set-sink-mute", "test-sink", "0"],
                ["pactl", "set-sink-volume", "test-sink", "150%"],
            ],
        )

    async def test_schema_and_registration_include_volume_tool(self) -> None:
        schema = build_async_tools_schema(include_volume=True)
        volume_schema = next(
            tool for tool in schema.standard_tools
            if tool.name == "adjust_speaker_volume"
        )
        self.assertEqual(volume_schema.required, ["action"])
        self.assertEqual(
            volume_schema.properties["action"]["enum"],
            ["up", "down", "set", "get"],
        )

        calls = []

        def volume_handler(*, action, level, step):
            calls.append((action, level, step))
            return {"status": "ok", "volume_percent": 60}

        llm = FakeLLM()
        register_async_tools(llm, object(), volume_handler=volume_handler)
        registration = llm.registrations["adjust_speaker_volume"]
        self.assertFalse(registration["cancel_on_interruption"])
        callback = AsyncMock()
        params = SimpleNamespace(
            arguments={"action": "set", "level": 60},
            result_callback=callback,
        )
        await registration["handler"](params)
        self.assertEqual(calls, [("set", 60, None)])
        self.assertEqual(
            callback.await_args.args[0],
            {"status": "ok", "volume_percent": 60},
        )


class MotionToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_schema_includes_motion_tools_only_when_requested(self) -> None:
        default_names = {
            tool.name for tool in build_async_tools_schema().standard_tools
        }
        self.assertNotIn("do_dance", default_names)
        self.assertNotIn("play_emotion", default_names)
        self.assertNotIn("play_peekaboo", default_names)

        schema = build_async_tools_schema(include_motion=True)
        motion = {
            tool.name: tool
            for tool in schema.standard_tools
            if tool.name in {"do_dance", "play_emotion", "play_peekaboo"}
        }
        self.assertEqual(set(motion), {"do_dance", "play_emotion", "play_peekaboo"})
        self.assertEqual(motion["do_dance"].required, [])
        self.assertIn("random", motion["do_dance"].properties["dance_name"]["description"])
        self.assertEqual(motion["play_emotion"].required, ["emotion_name"])
        self.assertEqual(
            motion["play_peekaboo"].properties["rounds"]["type"], "integer"
        )
        self.assertEqual(motion["play_peekaboo"].required, [])
        self.assertIn("never claim", ROBOT_MOTION_TOOLS_INSTRUCTION.lower())

    async def test_motion_registrations_and_handlers(self) -> None:
        dance_calls = []
        emotion_calls = []
        peekaboo_calls = []

        def dance_handler(*, dance_name):
            dance_calls.append(dance_name)
            return {"status": "ok", "dance": dance_name}

        async def emotion_handler(*, emotion_name):
            emotion_calls.append(emotion_name)
            return {"status": "ok", "emotion": emotion_name}

        async def peekaboo_handler(*, rounds):
            peekaboo_calls.append(rounds)
            return {"status": "completed", "rounds": rounds}

        llm = FakeLLM()
        register_async_tools(
            llm,
            object(),
            dance_handler=dance_handler,
            emotion_handler=emotion_handler,
            peekaboo_handler=peekaboo_handler,
        )
        self.assertFalse(llm.registrations["do_dance"]["cancel_on_interruption"])
        self.assertFalse(llm.registrations["play_emotion"]["cancel_on_interruption"])
        self.assertTrue(llm.registrations["play_peekaboo"]["cancel_on_interruption"])

        async def invoke(name, arguments):
            callback = AsyncMock()
            params = SimpleNamespace(arguments=arguments, result_callback=callback)
            await llm.registrations[name]["handler"](params)
            return callback.await_args.args[0]

        self.assertEqual(
            await invoke("do_dance", {"dance_name": "jackson_square"}),
            {"status": "ok", "dance": "jackson_square"},
        )
        self.assertEqual(
            await invoke("play_emotion", {"emotion_name": "happy"}),
            {"status": "ok", "emotion": "happy"},
        )
        self.assertEqual(
            await invoke("play_peekaboo", {"rounds": 4}),
            {"status": "completed", "rounds": 4},
        )
        self.assertEqual(dance_calls, ["jackson_square"])
        self.assertEqual(emotion_calls, ["happy"])
        self.assertEqual(peekaboo_calls, [4])

        missing = await invoke("play_emotion", {})
        self.assertEqual(missing["status"], "error")
        self.assertEqual(emotion_calls, ["happy"])


class SleepToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_schema_includes_go_to_sleep_only_when_requested(self) -> None:
        schema = build_async_tools_schema(include_sleep=True)
        sleep_schema = next(
            tool for tool in schema.standard_tools if tool.name == "go_to_sleep"
        )
        self.assertEqual(sleep_schema.properties, {})
        self.assertEqual(sleep_schema.required, [])
        self.assertIn("sleep mode", sleep_schema.description)
        self.assertIn("Hey Reachy, wake up", sleep_schema.description)
        # The default schema must stay unchanged for existing callers/tests.
        default_names = {
            tool.name for tool in build_async_tools_schema().standard_tools
        }
        self.assertNotIn("go_to_sleep", default_names)

    async def test_registration_calls_sync_sleep_handler_and_returns_dict(self) -> None:
        calls = []

        def sleep_handler():
            calls.append(True)
            return {"status": "sleeping", "message": "tucking head down"}

        llm = FakeLLM()
        register_async_tools(llm, object(), sleep_handler=sleep_handler)
        registration = llm.registrations["go_to_sleep"]
        self.assertFalse(registration["cancel_on_interruption"])
        callback = AsyncMock()
        params = SimpleNamespace(arguments={}, result_callback=callback)
        await registration["handler"](params)
        self.assertEqual(calls, [True])
        self.assertEqual(
            callback.await_args.args[0],
            {"status": "sleeping", "message": "tucking head down"},
        )

    async def test_handler_supports_awaitable_and_non_dict_returns(self) -> None:
        async def async_sleep():
            return None

        llm = FakeLLM()
        register_async_tools(llm, object(), sleep_handler=async_sleep)
        callback = AsyncMock()
        params = SimpleNamespace(arguments={}, result_callback=callback)
        await llm.registrations["go_to_sleep"]["handler"](params)
        self.assertEqual(callback.await_args.args[0], {"status": "sleeping"})

    async def test_failing_sleep_handler_reports_error_status(self) -> None:
        def broken():
            raise RuntimeError("servo jam")

        llm = FakeLLM()
        register_async_tools(llm, object(), sleep_handler=broken)
        callback = AsyncMock()
        params = SimpleNamespace(arguments={}, result_callback=callback)
        await llm.registrations["go_to_sleep"]["handler"](params)
        self.assertEqual(callback.await_args.args[0]["status"], "error")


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
