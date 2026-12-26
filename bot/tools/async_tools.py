"""Pipecat function tools for delegating work without interrupting chat."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMContextFrame,
    LLMRunFrame,
    StartFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

from .job_manager import BackgroundJob, BackgroundJobManager


ASYNC_WEB_TOOLS_INSTRUCTION = (
    "You have live web search and background research available through the "
    "delegate_background_task tool. Whenever the user asks you to look "
    "something up, asks about recent or current events, people, books, "
    "talks, releases, or anything you are unsure about, call "
    "delegate_background_task immediately and briefly tell the user you are "
    "looking it up in the background. Never claim you lack a search tool or "
    "real-time internet access while delegate_background_task is available."
)

ROBOT_MOTION_TOOLS_INSTRUCTION = (
    "You have real motorized head, antenna, and body movements available; "
    "never claim you cannot move your head or body. Call do_dance whenever "
    "asked to dance, celebrate, or bust a move. Call play_emotion when asked "
    "to act out or show a physical emotion such as happy, laughing, surprised, "
    "curious, shy, sad, proud, or tired. Call play_peekaboo whenever a kid or "
    "user asks to play peekaboo; let it run 3 to 5 physical and spoken rounds, "
    "then wrap up with one cheerful line."
)


def build_async_tools_schema(
    include_vision: bool = False,
    include_volume: bool = False,
    include_sleep: bool = False,
    include_motion: bool = False,
) -> ToolsSchema:
    """Describe background, vision, volume, sleep, and optional motion tools."""
    functions = [
        FunctionSchema(
            name="delegate_background_task",
            description=(
                "Run a background web search, lookup, or deep reasoning task "
                "with live internet access. Use this whenever the user asks "
                "about recent news, current events, people, books, talks, or "
                "facts you are unsure of, instead of saying you cannot search "
                "the web. Returns immediately so you can keep chatting."
            ),
            properties={
                "query": {
                    "type": "string",
                    "description": (
                        "Specific question or topic to look up on the web or "
                        "research in the background."
                    ),
                },
                "kind": {
                    "type": "string",
                    "description": "Kind of work: web_search, research, or reasoning.",
                    "default": "research",
                },
            },
            required=["query"],
        ),
        FunctionSchema(
            name="check_background_jobs",
            description="Check the status of delegated background tasks.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="cancel_background_job",
            description="Cancel an active background task by job ID.",
            properties={
                "job_id": {"type": "string", "description": "The background job ID."}
            },
            required=["job_id"],
        ),
    ]
    if include_vision:
        functions.append(
            FunctionSchema(
                name="describe_camera_view",
                description="Capture one camera frame and describe it for this question.",
                properties={
                    "question": {
                        "type": "string",
                        "description": "What to look for or explain in the camera view.",
                    }
                },
                required=["question"],
            )
        )
    if include_volume:
        functions.append(
            FunctionSchema(
                name="adjust_speaker_volume",
                description=(
                    "Turn Reachy's speaker volume up or down, set it to a "
                    "percentage (10 to 150), or check the current volume."
                ),
                properties={
                    "action": {
                        "type": "string",
                        "enum": ["up", "down", "set", "get"],
                        "description": "Volume action to take.",
                    },
                    "level": {
                        "type": "integer",
                        "description": (
                            "Target volume percentage (10 to 150) when action is set."
                        ),
                    },
                    "step": {
                        "type": "integer",
                        "description": (
                            "Optional step size in percent (default 15) for up or down."
                        ),
                    },
                },
                required=["action"],
            )
        )
    if include_sleep:
        functions.append(
            FunctionSchema(
                name="go_to_sleep",
                description=(
                    "Put Reachy into sleep mode so it tucks its head down and "
                    "ignores all background room, TV, and YouTube audio until "
                    "the user explicitly says 'Hey Reachy, wake up'. Call this "
                    "whenever the user tells Reachy to go to sleep, take a nap, "
                    "or sleep while they watch YouTube or TV."
                ),
                properties={},
                required=[],
            )
        )
    if include_motion:
        functions.extend(
            [
                FunctionSchema(
                    name="do_dance",
                    description="Make Reachy physically dance or celebrate.",
                    properties={
                        "dance_name": {
                            "type": "string",
                            "description": (
                                "Optional dance: groovy_sway_and_roll, "
                                "jackson_square, headbanger_combo, "
                                "side_to_side_sway, pendulum_swing, chicken_peck, "
                                "polyrhythm_combo, or side_peekaboo. Omit or use "
                                "random to pick a fun dance."
                            ),
                        }
                    },
                    required=[],
                ),
                FunctionSchema(
                    name="play_emotion",
                    description="Act out a physical emotion with Reachy's body.",
                    properties={
                        "emotion_name": {
                            "type": "string",
                            "description": (
                                "Emotion to show: happy, laugh, surprised, curious, "
                                "shy, sad, proud, loving, excited, thoughtful, or tired."
                            ),
                        }
                    },
                    required=["emotion_name"],
                ),
                FunctionSchema(
                    name="play_peekaboo",
                    description=(
                        "Play synchronized physical and spoken peekaboo rounds."
                    ),
                    properties={
                        "rounds": {
                            "type": "integer",
                            "description": (
                                "Optional rounds from 3 to 5; omit for a random "
                                "3 to 5 varied rounds."
                            ),
                        }
                    },
                    required=[],
                ),
            ]
        )
    return ToolsSchema(standard_tools=functions)


async def _result(params: FunctionCallParams, value: dict[str, Any]) -> None:
    await params.result_callback(value)


async def _invoke_motion_handler(
    handler: Callable[..., Any], **kwargs: Any
) -> Any:
    """Run sync motion handlers off-loop and await async handlers directly."""
    if inspect.iscoroutinefunction(handler) or inspect.iscoroutinefunction(
        getattr(handler, "__call__", None)
    ):
        result = handler(**kwargs)
    else:
        result = await asyncio.to_thread(handler, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


def register_async_tools(
    llm: Any,
    job_manager: BackgroundJobManager,
    *,
    vision_handler: Callable[[str], Awaitable[str]] | None = None,
    volume_handler: Callable[..., Any] | None = None,
    sleep_handler: Callable[[], Any] | None = None,
    dance_handler: Callable[..., Any] | None = None,
    emotion_handler: Callable[..., Any] | None = None,
    peekaboo_handler: Callable[..., Any] | None = None,
) -> None:
    """Register background tools and optional bounded robot motion tools."""

    async def delegate(params: FunctionCallParams) -> None:
        raw_query = params.arguments.get("query")
        query = raw_query.strip() if isinstance(raw_query, str) else ""
        kind = str(params.arguments.get("kind", "research") or "research")
        if not query:
            await _result(params, {"status": "error", "error": "query is required"})
            return
        job = job_manager.submit(query, kind)
        await _result(
            params,
            {
                "status": "started",
                "job_id": job.job_id,
                "message": "Started in the background; keep chatting normally.",
            },
        )

    async def check(params: FunctionCallParams) -> None:
        jobs = job_manager.list_jobs()
        await _result(
            params,
            {
                "status": "ok",
                "jobs": [
                    {
                        "job_id": job.job_id,
                        "status": job.status,
                        "query": job.query,
                        "result_summary": job.result_summary,
                        "error": job.error,
                    }
                    for job in jobs
                ],
            },
        )

    async def cancel(params: FunctionCallParams) -> None:
        job_id = str(params.arguments.get("job_id", ""))
        cancelled = job_manager.cancel(job_id)
        await _result(
            params,
            {"status": "cancelled" if cancelled else "not_found", "job_id": job_id},
        )

    registrations = [
        ("delegate_background_task", delegate),
        ("check_background_jobs", check),
        ("cancel_background_job", cancel),
    ]
    if vision_handler is not None:

        async def vision(params: FunctionCallParams) -> None:
            raw_question = params.arguments.get("question")
            question = raw_question.strip() if isinstance(raw_question, str) else ""
            if not question:
                await _result(params, {"status": "error", "error": "question is required"})
                return
            try:
                description = await vision_handler(question)
                await _result(params, {"status": "ok", "description": description})
            except Exception:
                await _result(params, {"status": "error", "error": "Vision request failed."})

        registrations.append(("describe_camera_view", vision))

    if volume_handler is not None:

        async def volume(params: FunctionCallParams) -> None:
            arguments = params.arguments or {}
            try:
                result = await asyncio.to_thread(
                    volume_handler,
                    action=arguments.get("action"),
                    level=arguments.get("level"),
                    step=arguments.get("step"),
                )
                if inspect.isawaitable(result):
                    result = await result
                await _result(params, result)
            except Exception:
                await _result(
                    params,
                    {"status": "error", "error": "Volume adjustment failed."},
                )

        registrations.append(("adjust_speaker_volume", volume))

    if sleep_handler is not None:

        async def sleep(params: FunctionCallParams) -> None:
            try:
                result = sleep_handler()
                if inspect.isawaitable(result):
                    result = await result
                if isinstance(result, dict):
                    await _result(params, result)
                else:
                    await _result(params, {"status": "sleeping"})
            except Exception:
                await _result(
                    params,
                    {"status": "error", "error": "Sleep transition failed."},
                )

        registrations.append(("go_to_sleep", sleep))

    if dance_handler is not None:

        async def dance(params: FunctionCallParams) -> None:
            arguments = params.arguments or {}
            try:
                kwargs = {}
                dance_name = arguments.get("dance_name")
                if dance_name is not None:
                    kwargs["dance_name"] = dance_name
                result = await _invoke_motion_handler(dance_handler, **kwargs)
                await _result(params, result)
            except Exception:
                await _result(params, {"status": "error", "error": "Dance failed."})

        registrations.append(("do_dance", dance))

    if emotion_handler is not None:

        async def emotion(params: FunctionCallParams) -> None:
            arguments = params.arguments or {}
            raw_emotion = arguments.get("emotion_name")
            emotion_name = raw_emotion.strip() if isinstance(raw_emotion, str) else ""
            if not emotion_name:
                await _result(
                    params,
                    {"status": "error", "error": "emotion_name is required"},
                )
                return
            try:
                result = await _invoke_motion_handler(
                    emotion_handler, emotion_name=emotion_name
                )
                await _result(params, result)
            except Exception:
                await _result(
                    params, {"status": "error", "error": "Emotion request failed."}
                )

        registrations.append(("play_emotion", emotion))

    if peekaboo_handler is not None:

        async def peekaboo(params: FunctionCallParams) -> None:
            arguments = params.arguments or {}
            try:
                kwargs = {}
                rounds = arguments.get("rounds")
                if rounds is not None:
                    kwargs["rounds"] = rounds
                result = await _invoke_motion_handler(peekaboo_handler, **kwargs)
                await _result(params, result)
            except Exception:
                await _result(
                    params,
                    {"status": "error", "error": "Peekaboo game failed."},
                )

        registrations.append(("play_peekaboo", peekaboo))

    for name, handler in registrations:
        llm.register_function(
            name,
            handler,
            cancel_on_interruption=(name == "play_peekaboo"),
        )


class NaturalPauseResultInjector(FrameProcessor):
    """Deliver finished background results only during a natural pause."""

    def __init__(
        self,
        job_manager: BackgroundJobManager,
        context: LLMContext | None = None,
        callback: Callable[[list[BackgroundJob]], Awaitable[None] | None] | None = None,
        *,
        on_results: Callable[[list[BackgroundJob]], Awaitable[None] | None] | None = None,
        result_callback: Callable[[list[BackgroundJob]], Awaitable[None] | None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.job_manager = job_manager
        self.context = context
        self.callback = callback or on_results or result_callback
        self._user_speaking = False
        self._bot_speaking = False
        self._started = False
        self._delivery_lock = asyncio.Lock()
        set_callback = getattr(job_manager, "set_on_job_finished", None)
        if callable(set_callback):
            set_callback(self.notify_job_finished)

    @property
    def user_speaking(self) -> bool:
        return self._user_speaking

    @user_speaking.setter
    def user_speaking(self, value: bool) -> None:
        self._user_speaking = value

    @property
    def bot_speaking(self) -> bool:
        return self._bot_speaking

    @bot_speaking.setter
    def bot_speaking(self, value: bool) -> None:
        self._bot_speaking = value

    async def notify_job_finished(self, job: BackgroundJob | None = None) -> None:
        """Deliver now when quiet, or leave the result for the next pause."""
        if not self._started:
            # The pipeline has not started (or this processor is not linked
            # yet), so there is no task manager to push frames through. Leave
            # the result in the manager queue; the next natural pause delivers
            # it.
            return
        if self._user_speaking or self._bot_speaking:
            return
        await self._inject_ready_results()

    async def process_frame(self, frame: Any, direction: FrameDirection) -> None:
        """Forward frames, update speaking state, and deliver at a true pause.

        The base ``process_frame`` only handles lifecycle bookkeeping, so this
        processor must forward every frame itself; swallowing frames here (for
        example ``StartFrame``) stalls the whole pipeline.
        """
        if isinstance(frame, StartFrame):
            self._started = True
        if isinstance(frame, UserStartedSpeakingFrame):
            self.user_speaking = True
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self.user_speaking = False
        elif isinstance(frame, BotStartedSpeakingFrame):
            self.bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.bot_speaking = False

        if isinstance(frame, LLMContextFrame):
            self.context = frame.context
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, (BotStoppedSpeakingFrame, UserStoppedSpeakingFrame)):
            if not self.user_speaking and not self.bot_speaking:
                await self._inject_ready_results()

    async def _inject_ready_results(self) -> None:
        async with self._delivery_lock:
            if self._user_speaking or self._bot_speaking:
                return
            ready = self.job_manager.pop_ready_results()
            if not ready:
                return
            if self.context is not None:
                lines = ["Background task update(s):"]
                for job in ready:
                    if job.status == "completed":
                        detail = job.result_summary or "Completed."
                    else:
                        detail = job.error or f"Status: {job.status}."
                    lines.append(f"{job.job_id} ({job.status}): {detail}")
                self.context.add_message({"role": "system", "content": "\n".join(lines)})
            if self.callback is not None:
                result = self.callback(ready)
                if inspect.isawaitable(result):
                    await result
            else:
                # This injector sits downstream of the output transport, so an
                # LLMRunFrame must travel UPSTREAM to reach the LLM user
                # aggregator and trigger a reply; pushing it downstream would
                # send it to the pipeline sink instead.
                await self.push_frame(LLMRunFrame(), FrameDirection.UPSTREAM)
