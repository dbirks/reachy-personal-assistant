"""Non-blocking assistant tools for background work and on-demand vision."""

from .async_tools import (
    NaturalPauseResultInjector,
    build_async_tools_schema,
    register_async_tools,
)
from .job_manager import (
    BackgroundJob,
    BackgroundJobManager,
    JobStatus,
    make_mock_slow_runner,
    make_openai_backend_runner,
)
from .vision_tool import OnDemandVisionTool

__all__ = [
    "BackgroundJob",
    "BackgroundJobManager",
    "JobStatus",
    "NaturalPauseResultInjector",
    "OnDemandVisionTool",
    "build_async_tools_schema",
    "make_mock_slow_runner",
    "make_openai_backend_runner",
    "register_async_tools",
]
