#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Command-line and Pipecat runner entrypoint for the voice assistant."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import os
import sys
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import LLMRunFrame
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams

try:  # Support both ``python main.py`` and ``import bot.main``.
    from . import pipeline_factory as factory
except ImportError:  # pragma: no cover - exercised by the script entrypoint
    import pipeline_factory as factory


# VAD and turn detection belong to LLMUserAggregatorParams, not transport
# params.  Keep this mapping compatible with Pipecat's runner utilities.
transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        video_in_enabled=False,
    )
}


def _config_module() -> Any:
    try:
        from . import config
    except ImportError:  # pragma: no cover - script import mode
        import config
    return config


def _load_config(profile: str | None = None) -> Any:
    return _config_module().load_config(profile=profile, environ=os.environ)


def _cli_args(runner_args: RunnerArguments | None) -> Any:
    return getattr(runner_args, "cli_args", None) if runner_args else None


def _reachy_requested(config: Any, runner_args: RunnerArguments | None = None) -> bool:
    args = _cli_args(runner_args)
    return bool(
        getattr(args, "reachy_audio", False)
        or os.getenv("REACHY_AUDIO_MODE") in {"reachy", "reachy_local"}
        or os.getenv("BOT_TRANSPORT") == "reachy_local"
        or config.transport == "reachy_local"
        or config.robot.audio_mode == "reachy"
    )


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _reset_wobbler(built: factory.BuiltPipeline) -> None:
    wobbler = getattr(built, "wobbler", None)
    if wobbler is not None and hasattr(wobbler, "reset_state"):
        await _maybe_await(wobbler.reset_state())
        if built.reachy_service is not None:
            await _maybe_await(built.reachy_service.set_listening_pose(True))
        return
    service = built.reachy_service
    if service is not None:
        await _maybe_await(service.stop_speaking_motion())
        await _maybe_await(service.set_listening_pose(True))


async def _disconnect_reachy(service: Any) -> None:
    if service is not None and hasattr(service, "disconnect"):
        await _maybe_await(service.disconnect())


def _message_role(message: Any) -> Any:
    if isinstance(message, dict):
        return message.get("role")
    return getattr(message, "role", None)


def _should_autostart(built: factory.BuiltPipeline) -> bool:
    """Whether a fresh client connection may immediately kick off the LLM.

    Empty-context hallucination guard: prompting the LLM with no user
    messages makes it invent a conversation (e.g. an apology about a report
    that was never requested), so we only autostart when there is something
    to say or a deterministic mock that consumes its initial system message.
    When the attention gate is active we always wait for wake-word speech.
    """
    if getattr(built, "attention_gate", None) is not None:
        return False
    config = getattr(built, "config", None)
    if getattr(getattr(config, "llm", None), "provider", None) == "mock":
        return True
    context = getattr(built, "context", None)
    if context is None:
        return True
    messages = list(getattr(context, "messages", None) or [])
    return any(_message_role(message) != "system" for message in messages)


def _wire_transport_events(transport: BaseTransport, built: factory.BuiltPipeline) -> None:
    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport: Any, _client: Any = None) -> None:
        if not _should_autostart(built):
            logger.info("Client connected; waiting for the user to speak")
            return
        logger.info("Client connected; starting the conversation")
        await built.worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport: Any, _client: Any = None) -> None:
        logger.info("Client disconnected; cancelling the worker")
        await built.worker.cancel()
        await _reset_wobbler(built)


async def run_bot(
    transport: BaseTransport,
    runner_args: RunnerArguments,
    config: Any | None = None,
) -> None:
    """Build and run a browser/WebRTC pipeline with clean shutdown."""
    load_dotenv()
    config = config or _load_config(
        getattr(_cli_args(runner_args), "profile", None)
    )
    built = None
    try:
        built = factory.build_pipeline(
            config,
            transport,
            handle_sigint=getattr(runner_args, "handle_sigint", True),
            idle_timeout_secs=getattr(
                runner_args, "pipeline_idle_timeout_secs", 300.0
            ),
            environ=os.environ,
        )
        _wire_transport_events(transport, built)
        await factory.run_built_pipeline(built)
    finally:
        if built is not None:
            await _disconnect_reachy(built.reachy_service)


async def bot(runner_args: RunnerArguments) -> None:
    """Pipecat runner entrypoint, including direct Reachy audio mode."""
    load_dotenv()
    args = _cli_args(runner_args)
    config = _load_config(getattr(args, "profile", None))
    if _reachy_requested(config, runner_args):
        await run_reachy(config, runner_args)
        return
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args, config=config)


def _reachy_idle_timeout(runner_args: RunnerArguments | None) -> float | None:
    """Keep persistent tabletop hardware alive through quiet periods."""
    configured = getattr(runner_args, "pipeline_idle_timeout_secs", 300.0)
    # Pipecat's browser-session default would end a sleeping Reachy after five
    # minutes.  Preserve an explicitly non-default custom timeout instead.
    return None if configured == 300.0 else configured


async def run_reachy(config: Any, runner_args: RunnerArguments | None = None) -> None:
    """Run directly through the Reachy daemon's media manager."""
    # A CLI flag must override browser settings from the selected profile.
    config.transport = "reachy_local"
    config.robot.audio_mode = "reachy"
    service_cls = factory._load(
        "ReachyService", "services.reachy_service", "bot.services.reachy_service"
    )
    transport_cls = factory._load(
        "ReachyLocalTransport",
        "services.reachy_transport",
        "bot.services.reachy_transport",
    )
    robot = config.robot
    # The Reachy SDK's GStreamer ``pulsesrc`` audio hangs under PipeWire and
    # returns zero bytes.  The working pattern is ``reachy-mini-daemon
    # --no-media`` (motors only) plus our native PipeWireReachyMedia adapter,
    # so ``media_backend == "pipewire"`` selects that combination here and no
    # external launcher script is needed.
    use_pipewire = robot.media_backend == "pipewire"
    pipewire_cls = None
    if use_pipewire:
        pipewire_cls = factory._load(
            "PipeWireReachyMedia",
            "services.pipewire_media",
            "bot.services.pipewire_media",
        )
    attention = getattr(config, "attention", None)
    room_providers_needed = robot.mode != "mock" and (
        getattr(robot, "enable_gaze_tracking", False)
        or getattr(attention, "use_usb_camera_gaze", False)
        or getattr(attention, "use_doa", False)
    )
    gaze_provider = None
    doa_provider = None
    service_kwargs = {
        "mode": robot.mode,
        "host": robot.host,
        "port": robot.port,
        "media_backend": "no_media" if use_pipewire else robot.media_backend,
    }
    if room_providers_needed:
        gaze_provider, doa_provider = factory._make_room_providers(config)
        service_kwargs.update(
            enable_gaze_tracking=bool(
                getattr(robot, "enable_gaze_tracking", False)
            ),
            gaze_provider=gaze_provider,
            doa_provider=doa_provider,
        )
    pipewire_media = None
    service = None
    try:
        service = service_cls(
            **factory._supported_kwargs(service_cls, service_kwargs)
        )
        connected = await _maybe_await(service.connect())
        if connected is False:
            raise RuntimeError("Reachy daemon connection failed")
        if use_pipewire:
            pipewire_media = pipewire_cls(
                sample_rate=16000,
                echo_duck_gain=getattr(robot, "echo_duck_gain", 0.0),
                echo_tail_ms=getattr(robot, "echo_tail_ms", 500.0),
            )
            media: Any = pipewire_media
        else:
            media = getattr(getattr(service, "robot", None), "media", None)
            if media is None:
                media = getattr(service, "media", None)
            if media is None:
                raise RuntimeError("Reachy service did not expose a media manager")

        params = TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            video_in_enabled=False,
            audio_in_sample_rate=config.stt.sample_rate,
            audio_out_sample_rate=config.tts.sample_rate,
        )
        transport = transport_cls(
            media,
            params,
            input_sample_rate=config.stt.sample_rate,
            output_sample_rate=config.tts.sample_rate,
        )
        built = factory.build_pipeline(
            config,
            transport,
            handle_sigint=getattr(runner_args, "handle_sigint", True),
            idle_timeout_secs=_reachy_idle_timeout(runner_args),
            environ=os.environ,
            reachy_service=service,
            gaze_provider=gaze_provider,
            doa_provider=doa_provider,
        )
        _wire_transport_events(transport, built)
        await factory.run_built_pipeline(built)
    finally:
        try:
            if pipewire_media is not None:
                pipewire_media.close()
        finally:
            close = getattr(gaze_provider, "close", None)
            if callable(close):
                try:
                    await _maybe_await(close())
                except Exception as exc:
                    logger.warning(
                        f"Gaze provider cleanup failed ({type(exc).__name__})"
                    )
            await _disconnect_reachy(service)


def create_parser() -> argparse.ArgumentParser:
    """Create the custom arguments accepted by the Pipecat runner."""
    parser = argparse.ArgumentParser(
        description="Local-first Reachy voice assistant"
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Configuration profile (default: BOT_PROFILE or mock)",
    )
    parser.add_argument(
        "--reachy-audio",
        action="store_true",
        help="Use Reachy microphone and speaker instead of a browser",
    )
    return parser


def cli_main() -> None:
    """Run direct Reachy mode or delegate browser serving to Pipecat."""
    load_dotenv()
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        from pipecat.runner.run import main

        main(create_parser())
        return
    args, _unknown = create_parser().parse_known_args()
    config = _load_config(args.profile)
    if args.reachy_audio or _reachy_requested(config):
        asyncio.run(run_reachy(config))
        return

    # Pipecat adds -t/--transport, /client mounting, and runner arguments.
    from pipecat.runner.run import main

    main(create_parser())


if __name__ == "__main__":
    cli_main()
