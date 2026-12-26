"""Pipecat 1.19 pipeline construction for the local-first assistant.

The factory deliberately keeps optional integrations lazy.  Importing this
module (or asking the CLI for help) does not require credentials, model files,
or a Reachy daemon.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import inspect
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from loguru import logger
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi import RTVIObserver, RTVIProcessor
from pipecat.transports.base_transport import BaseTransport
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.runner import WorkerRunner

# Optional project integrations are resolved on first use.  Tests and callers
# can inject replacements by assigning these module attributes.
MockSTTService = None
MockLLMService = None
MockTTSService = None
OpenAIHttpSTTService = None
OpenAIHttpTTSService = None
create_chat_llm = None
SpokenTextSanitizerProcessor = None
TTSExpressionProcessor = None
TTSExpressionFrame = None
EXPRESSIVE_TTS_INSTRUCTION = None
ReachyService = None
ReachyWobblerProcessor = None
ReachyLocalTransport = None
EuphonVADR = None
DuplexTurnNanoTurnAnalyzer = None
WhiskerServer = None
resolve_api_key = None
resolve_base_url = None
AlwaysUserMuteStrategy = None
build_turn_bundle = None
TurnTelemetryProcessor = None
BackchannelReactionProcessor = None
BackgroundJobManager = None
make_openai_backend_runner = None
make_mock_slow_runner = None
build_async_tools_schema = None
ASYNC_WEB_TOOLS_INSTRUCTION = None
ROBOT_MOTION_TOOLS_INSTRUCTION = None
PeekabooGame = None
register_async_tools = None
SpeakerVolumeController = None
NaturalPauseResultInjector = None
AttentionGateProcessor = None
SleepGateProcessor = None
UsbCameraGazeProvider = None
RoomCueAnnotatorProcessor = None
SemanticIgnoreProcessor = None
SEMANTIC_IGNORE_INSTRUCTION = None
prune_ignored_turn_from_context = None
ReachyDaemonGazeProvider = None
ReachyDoAProvider = None
SpokenBackchannelProcessor = None
BackchannelClipBank = None
DEFAULT_BACKCHANNEL_PHRASES = None
DEFAULT_THINKING_FILLERS = None
RNNoiseFilter = None


@dataclass
class BuiltPipeline:
    """The objects needed to run and control a constructed pipeline."""

    pipeline: Pipeline
    worker: PipelineWorker
    runner: WorkerRunner
    context: LLMContext
    rtvi: RTVIProcessor | None
    whisker_server: Any | None
    reachy_service: Any | None
    euphon: Any | None
    config: Any
    telemetry: Any | None = None
    backchannel: Any | None = None
    job_manager: Any | None = None
    attention_gate: Any | None = None
    audio_in_filter: Any | None = None
    spoken_backchannel: Any | None = None
    room_cue_annotator: Any | None = None
    semantic_ignore: Any | None = None
    gaze_provider: Any | None = None
    doa_provider: Any | None = None
    sleep_gate: Any | None = None
    tts_expression: Any | None = None


def _load(name: str, *module_names: str) -> Any:
    """Load an optional symbol, honoring an injected module attribute first."""
    value = globals().get(name)
    if value is not None:
        return value
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        value = getattr(module, name, None)
        if value is not None:
            globals()[name] = value
            return value
    raise ImportError(f"Optional integration {name!r} is not installed")


def _project_modules(module: str) -> tuple[str, ...]:
    return (f"services.{module}", f"bot.services.{module}")


def _settings(cls: Any, **values: Any) -> Any:
    settings_type = getattr(cls, "Settings", None)
    return settings_type(**values) if settings_type is not None else values


def _shallow_copy_config(config: Any, **updates: Any) -> Any:
    """Copy caller-owned configuration without mutating the original."""
    model_copy = getattr(config, "model_copy", None)
    if callable(model_copy):
        return model_copy(update=updates)
    copied = copy.copy(config)
    for key, value in updates.items():
        setattr(copied, key, value)
    return copied


def _supported_kwargs(func: Any, values: dict[str, Any]) -> dict[str, Any]:
    """Keep options supported by older optional tool integrations."""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return values
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return values
    return {key: value for key, value in values.items() if key in parameters}


def build_stt(config: Any, *, api_key: str, base_url: str) -> Any:
    """Build the configured speech-to-text service."""
    provider = config.provider
    if provider == "mock":
        return _load("MockSTTService", *_project_modules("mock_services"))()
    if provider == "openai_http":
        cls = _load("OpenAIHttpSTTService", *_project_modules("openai_http_stt"))
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=config.model,
            sample_rate=config.sample_rate,
            trailing_silence_secs=config.trailing_silence_secs,
        )
    if provider == "moonshine":
        cls = _load(
            "MoonshineSTTService", "pipecat.services.moonshine.stt"
        )
        return cls(
            settings=_settings(cls, model=config.model),
            sample_rate=config.sample_rate,
        )
    raise ValueError(f"Unsupported STT provider: {provider}")


def build_tts(config: Any, *, api_key: str, base_url: str) -> Any:
    """Build the configured text-to-speech service."""
    provider = config.provider
    if provider == "mock":
        return _load("MockTTSService", *_project_modules("mock_services"))()
    if provider == "openai_http":
        cls = _load("OpenAIHttpTTSService", *_project_modules("openai_http_tts"))
        return cls(
            **_supported_kwargs(
                cls,
                {
                    "base_url": base_url,
                    "api_key": api_key,
                    "model": config.model,
                    "voice": config.voice,
                    "sample_rate": config.sample_rate,
                    "speed": config.speed,
                    "stream": bool(getattr(config, "stream", False)),
                    "lang": getattr(config, "lang", None),
                    "level": getattr(config, "level", None),
                    "emotion": getattr(config, "emotion", None),
                    "strength": getattr(config, "strength", None),
                    "text_strength": getattr(config, "text_strength", None),
                },
            )
        )
    if provider == "kokoro":
        cls = _load("KokoroTTSService", "pipecat.services.kokoro.tts")
        return cls(
            settings=_settings(
                cls, model=config.model, voice=config.voice, speed=config.speed
            ),
            sample_rate=config.sample_rate,
        )
    raise ValueError(f"Unsupported TTS provider: {provider}")


def build_llm(config: Any, *, api_key: str, base_url: str) -> Any:
    """Build the configured chat model service."""
    if config.provider == "mock":
        return _load("MockLLMService", *_project_modules("mock_services"))()
    if config.provider == "openai":
        factory = _load("create_chat_llm", *_project_modules("chat_llm"))
        return factory(config, api_key=api_key, base_url=base_url)
    raise ValueError(f"Unsupported LLM provider: {config.provider}")


def build_turn_components(turn_config: Any, *, return_bundle: bool = False) -> Any:
    """Build turn components through the shared Wave 2 turn factory.

    The three-item return remains available for callers of the old helper;
    the pipeline requests the complete bundle so DuplexTurn post-processors
    and interruption ownership are preserved.
    """
    bundle = _load(
        "build_turn_bundle", "turn.factory", "bot.turn.factory"
    )(turn_config)
    if return_bundle:
        return bundle
    return bundle.vad_analyzer, bundle.user_turn_strategies, bundle.euphon


def _config_resolver(name: str) -> Any:
    return _load(name, "config", "bot.config")


def _make_room_providers(
    config: Any, *, gaze_provider: Any = None, doa_provider: Any = None
) -> tuple[Any | None, Any | None]:
    """Create room inputs without starting hardware or opening a camera."""
    attention = getattr(config, "attention", None)
    robot = getattr(config, "robot", None)
    robot_mode = getattr(robot, "mode", "mock")
    if gaze_provider is None:
        if (
            getattr(attention, "use_usb_camera_gaze", False)
            and robot_mode != "mock"
        ):
            provider_cls = _load(
                "UsbCameraGazeProvider",
                "attention.usb_camera_gaze",
                "bot.attention.usb_camera_gaze",
            )
            gaze_provider = provider_cls()
        elif (
            getattr(attention, "use_daemon_gaze", False)
            and robot_mode != "mock"
        ):
            provider_cls = _load(
                "ReachyDaemonGazeProvider",
                "attention.gaze_source",
                "bot.attention.gaze_source",
            )
            gaze_provider = provider_cls(
                host=getattr(robot, "host", "localhost"),
                port=getattr(robot, "port", 8000),
            )
    if doa_provider is None:
        if (
            getattr(attention, "use_doa", False)
            and robot_mode == "robot"
        ):
            try:
                provider_cls = _load(
                    "ReachyDoAProvider",
                    "attention.doa_source",
                    "bot.attention.doa_source",
                )
                doa_provider = provider_cls()
            except Exception as exc:
                logger.warning(
                    f"DoA input unavailable ({type(exc).__name__}); "
                    "continuing without DoA"
                )
    return gaze_provider, doa_provider


def _make_attention_gate(
    config: Any, *, gaze_provider: Any = None, doa_provider: Any = None
) -> Any:
    """Build the optional transcript gate without importing it in open mode."""
    attention = getattr(config, "attention", None)
    mode = getattr(attention, "mode", "open") or "open"
    if mode == "open":
        return None

    gaze_provider, doa_provider = _make_room_providers(
        config, gaze_provider=gaze_provider, doa_provider=doa_provider
    )
    gate_cls = _load(
        "AttentionGateProcessor",
        "attention.attention_gate",
        "bot.attention.attention_gate",
    )
    kwargs = {
        "mode": mode,
        "gaze_provider": gaze_provider,
        "doa_provider": doa_provider,
        "wake_names": getattr(attention, "wake_names", None),
        "engagement_window_secs": getattr(
            attention, "engagement_window_secs", 20.0
        ),
    }
    if kwargs["wake_names"] is None:
        del kwargs["wake_names"]
    if kwargs["engagement_window_secs"] is None:
        kwargs["engagement_window_secs"] = 20.0
    return gate_cls(**_supported_kwargs(gate_cls, kwargs))


def _make_spoken_backchannel(config: Any) -> Any:
    """Create the optional cached-audio processor without warming it yet."""
    turn = getattr(config, "turn", None)
    enabled = bool(getattr(turn, "spoken_backchannel", False))
    thinking = bool(getattr(turn, "thinking_filler_enabled", False))
    if not enabled and not thinking:
        return None
    bank_cls = _load(
        "BackchannelClipBank",
        "turn.spoken_backchannel",
        "bot.turn.spoken_backchannel",
    )
    processor_cls = _load(
        "SpokenBackchannelProcessor",
        "turn.spoken_backchannel",
        "bot.turn.spoken_backchannel",
    )
    kwargs = {
        "enabled": enabled,
        "thinking_filler_enabled": thinking,
        "thinking_delay_ms": getattr(turn, "thinking_delay_ms", 750.0),
    }
    return processor_cls(
        bank_cls(), **_supported_kwargs(processor_cls, kwargs)
    )


async def _warm_spoken_backchannel(built: BuiltPipeline) -> None:
    """Warm cached clips once, immediately before the pipeline starts."""
    processor = getattr(built, "spoken_backchannel", None)
    if processor is None or getattr(built, "_spoken_backchannel_warmed", False):
        return
    built._spoken_backchannel_warmed = True
    bank = getattr(processor, "clip_bank", None)
    if bank is None:
        return
    config = getattr(built, "config", None)
    turn = getattr(config, "turn", None)
    tts = getattr(config, "tts", None)
    try:
        backchannel_phrases: tuple[str, ...] = ()
        thinking_phrases: tuple[str, ...] = ()
        if getattr(turn, "spoken_backchannel", False):
            backchannel_phrases = tuple(
                _load(
                    "DEFAULT_BACKCHANNEL_PHRASES",
                    "turn.spoken_backchannel",
                    "bot.turn.spoken_backchannel",
                )
            )
        if getattr(turn, "thinking_filler_enabled", False):
            thinking_phrases = tuple(
                _load(
                    "DEFAULT_THINKING_FILLERS",
                    "turn.spoken_backchannel",
                    "bot.turn.spoken_backchannel",
                )
            )
        if getattr(tts, "provider", "mock") == "openai_http":
            env = getattr(built, "_environ", None)
            if env is None:
                env = os.environ
            resolve_key = _config_resolver("resolve_api_key")
            resolve_url = _config_resolver("resolve_base_url")
            warm_kwargs = {
                "base_url": resolve_url(getattr(tts, "base_url", None), env),
                "api_key": resolve_key(
                    getattr(tts, "api_key_env", "OPENAI_API_KEY"), env
                ),
                "model": getattr(tts, "model", "phonon-31m"),
                "voice": getattr(tts, "voice", None) or "default",
                "sample_rate": getattr(tts, "sample_rate", 24000),
                "lang": getattr(tts, "lang", None),
                "level": (
                    0
                    if "caesura" in str(getattr(tts, "model", "")).lower()
                    else None
                ),
            }
            await bank.warm_from_http_tts(
                backchannel_phrases + thinking_phrases,
                **_supported_kwargs(bank.warm_from_http_tts, warm_kwargs),
            )
        else:
            # Mock and non-HTTP local backends use deterministic offline clips.
            bank.populate_mock_clips(
                phrases=backchannel_phrases,
                thinking=thinking_phrases,
                sample_rate=getattr(tts, "sample_rate", 24000),
            )
    except Exception as exc:
        # Warm-up is best-effort; never prevent the voice pipeline from starting.
        logger.warning(
            f"Spoken backchannel warm-up unavailable ({type(exc).__name__}); "
            "continuing without cached clips"
        )


def build_audio_in_filter(config: Any) -> Any:
    """Return the configured input filter, or ``None`` when unavailable."""
    filter_config = getattr(config, "audio_filter", None)
    if getattr(filter_config, "provider", "none") != "rnnoise":
        return None
    try:
        # An injected class is useful for offline tests and alternate builds.
        injected = globals().get("RNNoiseFilter")
        if injected is not None:
            return injected()
        module = importlib.import_module("pipecat.audio.filters.rnnoise_filter")
        # Pipecat sets this to None when the optional wheel is absent.
        if getattr(module, "RNNoise", True) is None:
            raise ImportError("pyrnnoise is not installed")
        return module.RNNoiseFilter()
    except (ImportError, AttributeError) as exc:
        logger.warning(
            f"RNNoise audio input filtering is unavailable ({exc}); "
            "continuing without audio filtering"
        )
        return None


def _attach_audio_in_filter(
    transport: BaseTransport, input_processor: Any, audio_filter: Any
) -> None:
    """Attach a filter before Pipecat starts the input transport."""
    if audio_filter is None:
        return
    setter = getattr(input_processor, "set_audio_in_filter", None)
    if callable(setter):
        setter(audio_filter)
        return
    # Lightweight test transports often expose params but no input setter.
    for owner in (input_processor, transport):
        params = getattr(owner, "params", None)
        if params is None:
            params = getattr(owner, "_params", None)
        if params is not None and hasattr(params, "audio_in_filter"):
            params.audio_in_filter = audio_filter
            return


def _make_reachy_service(
    config: Any, *, gaze_provider: Any = None, doa_provider: Any = None
) -> Any:
    cls = _load("ReachyService", *_project_modules("reachy_service"))
    robot = config.robot
    kwargs = {
        "mode": robot.mode,
        "host": robot.host,
        "port": robot.port,
        "media_backend": robot.media_backend,
        "enable_gaze_tracking": bool(
            getattr(robot, "enable_gaze_tracking", False)
        ),
        "gaze_provider": gaze_provider,
        "doa_provider": doa_provider,
    }
    return cls(**_supported_kwargs(cls, kwargs))


def _make_wobbler(service: Any) -> Any:
    cls = _load("ReachyWobblerProcessor", *_project_modules("processor"))
    kwargs: dict[str, Any] = {"service": service}
    # Pipeline construction must not implicitly connect or move hardware.
    if "auto_connect" in inspect.signature(cls).parameters:
        kwargs["auto_connect"] = False
    return cls(**kwargs)


def _rtvi_enabled(config: Any, transport: BaseTransport) -> bool:
    explicit = getattr(config, "enable_rtvi", None)
    if explicit is not None:
        return bool(explicit)
    if getattr(config, "transport", "webrtc") == "reachy_local":
        return False
    transport_type = type(transport)
    return (
        "smallwebrtc" in transport_type.__module__
        or "webrtc" in transport_type.__name__.lower()
    )


def _create_runner(handle_sigint: bool) -> WorkerRunner:
    try:
        return WorkerRunner(handle_sigint=handle_sigint)
    except RuntimeError as exc:
        if "no running event loop" not in str(exc):
            raise
        # WorkerRunner 1.19 requires a loop even for construction.  Normal
        # entrypoints take the first branch; this keeps offline inspection and
        # synchronous unit tests usable too.
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return WorkerRunner(
            handle_sigint=handle_sigint, task_manager=TaskManager(loop=loop)
        )


def build_pipeline(
    config: Any,
    transport: BaseTransport,
    *,
    handle_sigint: bool = True,
    idle_timeout_secs: float | None = 300.0,
    environ: Mapping[str, str] | None = None,
    stt: Any = None,
    llm: Any = None,
    tts: Any = None,
    reachy_service: Any = None,
    enable_async_tools: bool = False,
    job_manager: Any = None,
    gaze_provider: Any = None,
    doa_provider: Any = None,
) -> BuiltPipeline:
    """Construct a Pipecat 1.19 worker pipeline from a bot configuration."""
    env = os.environ if environ is None else environ
    expressive_tts_active = (
        config.llm.provider != "mock"
        and getattr(config.tts, "provider", "mock") == "openai_http"
        and bool(getattr(config.tts, "expressive_tags", False))
    )
    audio_in_filter = build_audio_in_filter(config)
    input_processor = transport.input()
    _attach_audio_in_filter(transport, input_processor, audio_in_filter)
    needs_resolution = stt is None or tts is None or llm is None
    if needs_resolution:
        resolve_key = _config_resolver("resolve_api_key")
        resolve_url = _config_resolver("resolve_base_url")
    else:
        resolve_key = resolve_url = None

    if stt is None:
        stt = build_stt(
            config.stt,
            api_key=resolve_key(config.stt.api_key_env, env),
            base_url=resolve_url(config.stt.base_url, env),
        )
    if tts is None:
        tts = build_tts(
            config.tts,
            api_key=resolve_key(config.tts.api_key_env, env),
            base_url=resolve_url(config.tts.base_url, env),
        )
    tools_cfg = getattr(config, "tools", None)
    tools_enabled = bool(getattr(tools_cfg, "enabled", False))
    async_tools_requested = (
        config.llm.provider == "openai"
        and (enable_async_tools or job_manager is not None or tools_enabled)
    )
    motion_tools_enabled = (
        getattr(config, "transport", "webrtc") == "reachy_local"
        or getattr(getattr(config, "robot", None), "mode", "mock")
        in {"robot", "sim"}
    )
    attention_mode = getattr(
        getattr(config, "attention", None), "mode", "open"
    ) or "open"
    llm_config = config.llm
    if llm is None:
        instructions: list[str] = []
        if async_tools_requested and (
            bool(getattr(tools_cfg, "enable_web_search", True))
            or enable_async_tools
            or job_manager is not None
        ):
            instructions.append(
                _load(
                    "ASYNC_WEB_TOOLS_INSTRUCTION",
                    "tools.async_tools",
                    "bot.tools.async_tools",
                )
            )
        if async_tools_requested and motion_tools_enabled:
            instructions.append(
                _load(
                    "ROBOT_MOTION_TOOLS_INSTRUCTION",
                    "tools.async_tools",
                    "bot.tools.async_tools",
                )
            )
        if attention_mode == "natural":
            instructions.append(
                _load(
                    "SEMANTIC_IGNORE_INSTRUCTION",
                    "attention.semantic_ignore",
                    "bot.attention.semantic_ignore",
                )
            )
        if expressive_tts_active:
            instructions.append(
                _load(
                    "EXPRESSIVE_TTS_INSTRUCTION",
                    *_project_modules("tts_expression"),
                )
            )
        if instructions:
            system_prompt = getattr(config.llm, "system_prompt", "") or ""
            prompt = system_prompt
            for instruction in instructions:
                if instruction not in prompt:
                    prompt = (
                        f"{prompt}\n\n{instruction}"
                        if prompt
                        else instruction
                    )
            llm_config = _shallow_copy_config(
                config.llm, system_prompt=prompt
            )
        llm = build_llm(
            llm_config,
            api_key=resolve_key(config.llm.api_key_env, env),
            base_url=resolve_url(config.llm.base_url, env),
        )
    if attention_mode != "open" or bool(
        getattr(getattr(config, "robot", None), "enable_gaze_tracking", False)
    ):
        gaze_provider, doa_provider = _make_room_providers(
            config, gaze_provider=gaze_provider, doa_provider=doa_provider
        )
    if reachy_service is None:
        reachy_service = _make_reachy_service(
            config, gaze_provider=gaze_provider, doa_provider=doa_provider
        )

    turn_result = build_turn_components(config.turn, return_bundle=True)
    if hasattr(turn_result, "vad_analyzer"):
        vad = turn_result.vad_analyzer
        turn_strategies = turn_result.user_turn_strategies
        euphon = turn_result.euphon
        post_output_processors = list(
            getattr(turn_result, "post_output_processors", []) or []
        )
    else:
        # Compatibility with callers/tests that inject the legacy 3-tuple.
        vad, turn_strategies, euphon = turn_result
        post_output_processors = (
            [euphon.agent_audio()]
            if euphon is not None and hasattr(euphon, "agent_audio")
            else []
        )

    supports_register = callable(getattr(llm, "register_function", None))
    async_tools_active = async_tools_requested and supports_register
    tools_schema = None
    volume_ctrl = None
    sleep_gate = None
    if async_tools_active:
        include_vision = bool(
            getattr(getattr(config, "robot", None), "camera_enabled", False)
        )
        volume_enabled = (
            getattr(config, "transport", "webrtc") == "reachy_local"
            or getattr(getattr(config, "robot", None), "mode", "mock") == "robot"
        )
        schema_kwargs: dict[str, Any] = {"include_vision": include_vision}
        if motion_tools_enabled:
            schema_kwargs["include_motion"] = True
        if volume_enabled:
            schema_kwargs["include_volume"] = True
            volume_ctrl = _load(
                "SpeakerVolumeController", "tools.volume_tool", "bot.tools.volume_tool"
            )()

        def on_sleep() -> None:
            """Tuck Reachy's head down; ignore services without sleep support."""
            set_sleeping = getattr(reachy_service, "set_sleeping", None)
            if callable(set_sleeping):
                set_sleeping(True)

        def on_wake() -> None:
            """Restore Reachy's awake pose when the wake phrase is heard."""
            set_sleeping = getattr(reachy_service, "set_sleeping", None)
            if callable(set_sleeping):
                set_sleeping(False)

        sleep_cls = _load(
            "SleepGateProcessor",
            "attention.sleep_gate",
            "bot.attention.sleep_gate",
        )
        sleep_gate = sleep_cls(
            **_supported_kwargs(
                sleep_cls, {"on_sleep": on_sleep, "on_wake": on_wake}
            )
        )
        schema_kwargs["include_sleep"] = True
        schema_builder = _load(
            "build_async_tools_schema", "tools.async_tools", "bot.tools.async_tools"
        )
        tools_schema = schema_builder(
            **_supported_kwargs(schema_builder, schema_kwargs)
        )
    if config.llm.provider == "openai":
        context_kwargs: dict[str, Any] = {"messages": []}
        if tools_schema is not None:
            context_kwargs["tools"] = tools_schema
        context = LLMContext(**context_kwargs)
    else:
        # The deterministic mock consumes the initial system message directly.
        context = LLMContext(
            [{
                "role": "system",
                "content": getattr(
                    llm_config, "system_prompt", config.llm.system_prompt
                ),
            }]
        )
    attention_gate = None
    room_cue_annotator = None
    semantic_ignore = None
    if attention_mode == "natural":
        room_cue_cls = _load(
            "RoomCueAnnotatorProcessor",
            "attention.natural_gate",
            "bot.attention.natural_gate",
        )
        room_cue_annotator = room_cue_cls(
            gaze_provider=gaze_provider, doa_provider=doa_provider
        )
        prune = _load(
            "prune_ignored_turn_from_context",
            "attention.natural_gate",
            "bot.attention.natural_gate",
        )
        semantic_cls = _load(
            "SemanticIgnoreProcessor",
            "attention.semantic_ignore",
            "bot.attention.semantic_ignore",
        )
        semantic_ignore = semantic_cls(
            on_turn_ignored=lambda: prune(context)
        )
    elif attention_mode != "open":
        attention_gate = _make_attention_gate(
            config, gaze_provider=gaze_provider, doa_provider=doa_provider
        )
    # Pipecat's default EmptyUserTurnConfig re-prompts the LLM whenever a
    # stray VAD blip yields an empty user turn, which loops forever on
    # residual TTS/echo tails.  Disable that recovery entirely.
    user_params_kwargs: dict[str, Any] = {
        "vad_analyzer": vad,
        "user_turn_strategies": turn_strategies,
        "empty_user_turn": None,
    }
    if bool(getattr(config.turn, "mute_while_speaking", False)):
        strategy_cls = _load("AlwaysUserMuteStrategy", "pipecat.turns.user_mute")
        user_params_kwargs["user_mute_strategies"] = [strategy_cls()]
    user_params = LLMUserAggregatorParams(**user_params_kwargs)
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=user_params,
        assistant_params=LLMAssistantAggregatorParams(),
    )

    telemetry_cls = _load(
        "TurnTelemetryProcessor",
        "telemetry.turn_metrics",
        "bot.telemetry.turn_metrics",
    )
    telemetry = telemetry_cls()
    collector = getattr(telemetry, "collector", None)
    if collector is not None:
        collector.profile = getattr(config.turn, "detector", "default")

    if async_tools_active and job_manager is None:
        backend_provider = getattr(tools_cfg, "backend_provider", "openai")
        if backend_provider == "mock":
            backend_runner = _load(
                "make_mock_slow_runner", "tools.job_manager", "bot.tools.job_manager"
            )()
        else:
            if resolve_key is None or resolve_url is None:
                resolve_key = _config_resolver("resolve_api_key")
                resolve_url = _config_resolver("resolve_base_url")
            backend_url = resolve_url(
                getattr(tools_cfg, "backend_base_url", None)
                or getattr(config.llm, "base_url", None),
                env,
            )
            backend_key = resolve_key(
                getattr(tools_cfg, "backend_api_key_env", "OPENAI_API_KEY"), env
            )
            runner_factory = _load(
                "make_openai_backend_runner",
                "tools.job_manager",
                "bot.tools.job_manager",
            )
            runner_kwargs = {
                "base_url": backend_url,
                "api_key": backend_key,
                "model": getattr(tools_cfg, "backend_model", config.llm.model),
                "reasoning_effort": getattr(
                    tools_cfg, "backend_reasoning_effort", "medium"
                ),
                "enable_web_search": getattr(tools_cfg, "enable_web_search", True),
                "timeout_s": getattr(tools_cfg, "timeout_s", 45.0),
            }
            # Wave 4's runner gained web-search options after the first tools
            # implementation; retain compatibility with either signature.
            backend_runner = runner_factory(
                **_supported_kwargs(runner_factory, runner_kwargs)
            )
        job_manager = _load(
            "BackgroundJobManager", "tools.job_manager", "bot.tools.job_manager"
        )(runner=backend_runner)

    result_injector = None
    if async_tools_active:
        register_tools = _load(
            "register_async_tools", "tools.async_tools", "bot.tools.async_tools"
        )
        register_kwargs: dict[str, Any] = {}
        if motion_tools_enabled and reachy_service is not None:
            dance_handler = getattr(reachy_service, "play_dance", None)
            emotion_handler = getattr(reachy_service, "play_emotion", None)
            if callable(dance_handler):
                register_kwargs["dance_handler"] = dance_handler
            if callable(emotion_handler):
                register_kwargs["emotion_handler"] = emotion_handler

            async def _speak_peekaboo(
                phrase: str, emotion: str, level: int
            ) -> None:
                async def push(frame: Any) -> None:
                    push_frame = getattr(llm, "push_frame", None)
                    if callable(push_frame):
                        result = push_frame(frame)
                        if inspect.isawaitable(result):
                            await result
                        return
                    queue_frame = getattr(tts, "queue_frame", None)
                    if callable(queue_frame):
                        result = queue_frame(frame)
                        if inspect.isawaitable(result):
                            await result

                try:
                    expression_cls = _load(
                        "TTSExpressionFrame",
                        *_project_modules("tts_expression"),
                    )
                except ImportError:
                    expression_cls = None
                if expression_cls is not None:
                    await push(expression_cls(emotion=emotion, level=level))
                await push(
                    TTSSpeakFrame(text=phrase, append_to_context=False)
                )

            peekaboo_game = _load(
                "PeekabooGame", "tools.peekaboo_tool", "bot.tools.peekaboo_tool"
            )(reachy_service=reachy_service, speak=_speak_peekaboo)
            peekaboo_handler = getattr(peekaboo_game, "play", None)
            if callable(peekaboo_handler):
                register_kwargs["peekaboo_handler"] = peekaboo_handler

        if volume_ctrl is not None:
            register_kwargs["volume_handler"] = volume_ctrl.adjust
        if sleep_gate is not None:
            register_kwargs["sleep_handler"] = sleep_gate.enter_sleep
        register_tools(
            llm,
            job_manager,
            **_supported_kwargs(register_tools, register_kwargs),
        )
        result_injector = _load(
            "NaturalPauseResultInjector",
            "tools.async_tools",
            "bot.tools.async_tools",
        )(job_manager, context=context)

    rtvi = RTVIProcessor() if _rtvi_enabled(config, transport) else None
    processors: list[Any] = [input_processor]
    if rtvi is not None:
        processors.append(rtvi)
    processors.append(telemetry)
    processors.append(stt)
    if sleep_gate is not None:
        # Sleep gating must sit directly after STT so background TV/YouTube
        # transcripts are dropped before any attention or aggregator logic.
        processors.append(sleep_gate)
    if room_cue_annotator is not None:
        processors.append(room_cue_annotator)
    if attention_gate is not None:
        processors.append(attention_gate)
    processors.extend([context_aggregator.user(), llm])
    if semantic_ignore is not None:
        processors.append(semantic_ignore)
    if config.llm.provider != "mock":
        sanitizer_cls = _load(
            "SpokenTextSanitizerProcessor", *_project_modules("chat_llm")
        )
        processors.append(sanitizer_cls())
    tts_expression = None
    if expressive_tts_active:
        tts_expression = _load(
            "TTSExpressionProcessor", *_project_modules("tts_expression")
        )()
        processors.append(tts_expression)
    processors.append(tts)
    spoken_backchannel = _make_spoken_backchannel(config)
    if spoken_backchannel is not None:
        processors.append(spoken_backchannel)
    processors.append(transport.output())
    processors.extend(post_output_processors)

    backchannel = None
    if euphon is not None and reachy_service is not None:
        backchannel_cls = _load(
            "BackchannelReactionProcessor",
            "turn.backchannel",
            "bot.turn.backchannel",
        )
        backchannel = backchannel_cls(
            on_nod=getattr(reachy_service, "trigger_backchannel_nod", None),
            reaction_rate=getattr(config.turn, "euphon_reaction_rate", "low"),
        )
        processors.append(backchannel)

    wobbler = _make_wobbler(reachy_service)
    processors.append(wobbler)
    if result_injector is not None:
        processors.append(result_injector)
    processors.append(context_aggregator.assistant())

    pipeline = Pipeline(processors)
    observers = [TranscriptionLogObserver()]
    if rtvi is not None:
        observers.insert(0, RTVIObserver(rtvi))
    worker_kwargs: dict[str, Any] = {
        "params": PipelineParams(
            audio_in_sample_rate=config.stt.sample_rate,
            audio_out_sample_rate=config.tts.sample_rate,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        "observers": observers,
        "idle_timeout_secs": idle_timeout_secs,
    }
    try:
        supports_rtvi_toggle = "enable_rtvi" in inspect.signature(
            PipelineWorker
        ).parameters
    except (TypeError, ValueError):
        supports_rtvi_toggle = False
    if supports_rtvi_toggle:
        worker_kwargs["enable_rtvi"] = rtvi is not None
    worker = PipelineWorker(pipeline, **worker_kwargs)

    whisker_server = None
    if config.debug.enable_whisker:
        server_cls = _load("WhiskerServer", "pipecat_whisker")
        whisker_server = server_cls(
            host=config.debug.whisker_host, port=config.debug.whisker_port
        )
        worker.add_observer(whisker_server.create_observer(worker))

    runner = _create_runner(handle_sigint)
    built = BuiltPipeline(
        pipeline=pipeline,
        worker=worker,
        runner=runner,
        context=context,
        rtvi=rtvi,
        whisker_server=whisker_server,
        reachy_service=reachy_service,
        euphon=euphon,
        config=config,
        telemetry=telemetry,
        backchannel=backchannel,
        job_manager=job_manager if async_tools_active else None,
        attention_gate=attention_gate,
        audio_in_filter=audio_in_filter,
        spoken_backchannel=spoken_backchannel,
        room_cue_annotator=room_cue_annotator,
        semantic_ignore=semantic_ignore,
        gaze_provider=gaze_provider,
        doa_provider=doa_provider,
        sleep_gate=sleep_gate,
        tts_expression=tts_expression,
    )
    # Keep convenient handles for entrypoints without expanding the public
    # dataclass contract.
    built.context_aggregator = context_aggregator
    built.transport = transport
    built.wobbler = wobbler
    built.telemetry_collector = collector
    built.result_injector = result_injector
    built._environ = env
    return built


def _export_telemetry(built: BuiltPipeline) -> None:
    """Export sanitized turn metrics when a debug directory is configured."""
    telemetry = getattr(built, "telemetry", None)
    collector = getattr(telemetry, "collector", telemetry)
    if not hasattr(collector, "export_json"):
        return
    debug = getattr(getattr(built, "config", None), "debug", None)
    directory = getattr(debug, "telemetry_dir", None)
    if not directory or collector is None:
        return
    path = Path(directory) / "turn_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    collector.export_json(path)


async def run_built_pipeline(built: BuiltPipeline) -> None:
    """Register all workers, run them, and flush optional telemetry."""
    workers = [built.worker]
    whisker_server = getattr(built, "whisker_server", None)
    if whisker_server is not None:
        workers.append(whisker_server)
    gaze_provider = getattr(built, "gaze_provider", None)
    start = getattr(gaze_provider, "start", None)
    if callable(start):
        try:
            result = start()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            logger.warning(
                f"Gaze provider startup unavailable ({type(exc).__name__}); "
                "continuing without gaze input"
            )
    try:
        await _warm_spoken_backchannel(built)
        await built.runner.add_workers(*workers)
        await built.runner.run()
    finally:
        try:
            job_manager = getattr(built, "job_manager", None)
            if job_manager is not None:
                cancel_all = getattr(job_manager, "cancel_all", None)
                if cancel_all is not None:
                    result = cancel_all()
                    if inspect.isawaitable(result):
                        await result
        finally:
            try:
                _export_telemetry(built)
            finally:
                close = getattr(gaze_provider, "close", None)
                if callable(close):
                    try:
                        result = close()
                        if inspect.isawaitable(result):
                            await result
                    except Exception as exc:
                        logger.warning(
                            "Gaze provider cleanup failed "
                            f"({type(exc).__name__})"
                        )
