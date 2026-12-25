"""Pipecat 1.19 pipeline construction for the local-first assistant.

The factory deliberately keeps optional integrations lazy.  Importing this
module (or asking the CLI for help) does not require credentials, model files,
or a Reachy daemon.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import os
from dataclasses import dataclass
from typing import Any, Mapping

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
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
from pipecat.turns.user_turn_strategies import (
    TurnAnalyzerUserTurnStopStrategy,
    UserTurnStrategies,
)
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
ReachyService = None
ReachyWobblerProcessor = None
ReachyLocalTransport = None
EuphonVADR = None
DuplexTurnNanoTurnAnalyzer = None
WhiskerServer = None
resolve_api_key = None
resolve_base_url = None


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


def _vad_params(config: Any) -> VADParams:
    return VADParams(
        confidence=getattr(config, "vad_confidence", 0.7),
        start_secs=getattr(config, "vad_start_secs", 0.2),
        stop_secs=getattr(config, "vad_stop_secs", 0.2),
        min_volume=getattr(config, "vad_min_volume", 0.6),
    )


def _settings(cls: Any, **values: Any) -> Any:
    settings_type = getattr(cls, "Settings", None)
    return settings_type(**values) if settings_type is not None else values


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
            base_url=base_url,
            api_key=api_key,
            model=config.model,
            voice=config.voice,
            sample_rate=config.sample_rate,
            speed=config.speed,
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


def _turn_stop_strategy(analyzer: Any) -> UserTurnStrategies:
    return UserTurnStrategies(
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)]
    )


def _build_euphon(config: Any) -> Any:
    cls = _load("EuphonVADR", "pipecat_euphon_vad_r")
    options: dict[str, Any] = {}
    for config_name, option_name in (
        ("euphon_eot_min_silence_ms", "eot_min_silence_ms"),
        ("euphon_eot_threshold", "eot_threshold"),
        ("euphon_reaction_rate", "reaction_rate"),
    ):
        value = getattr(config, config_name, None)
        if value is not None:
            options[option_name] = value
    # Backchannel reactions are optional; reaction_rate itself is a listener
    # option and does not require the optional reaction model.
    return cls(variant=config.euphon_variant, options=options, reactions=False)


def build_turn_components(turn_config: Any) -> tuple[Any, Any, Any | None]:
    """Return VAD, user-turn strategies, and the optional Euphon engine."""
    detector = turn_config.detector
    if detector == "euphon":
        euphon = _build_euphon(turn_config)
        return euphon.vad_analyzer(), euphon.user_turn_strategies(), euphon

    vad = SileroVADAnalyzer(params=_vad_params(turn_config))
    if detector == "silero":
        return vad, None, None
    if detector == "smart_turn":
        analyzer = LocalSmartTurnAnalyzerV3()
        return vad, _turn_stop_strategy(analyzer), None
    if detector == "duplexturn_nano":
        cls = _load(
            "DuplexTurnNanoTurnAnalyzer", "duplexturn.plugins.pipecat_nano"
        )
        analyzer = cls(
            model_path=(
                turn_config.duplexturn_model_path
                or "weights/duplexturn-nano/onnx"
            ),
            threshold=turn_config.duplexturn_threshold,
        )
        return vad, _turn_stop_strategy(analyzer), None
    raise ValueError(f"Unsupported turn detector: {detector}")


def _config_resolver(name: str) -> Any:
    return _load(name, "config", "bot.config")


def _make_reachy_service(config: Any) -> Any:
    cls = _load("ReachyService", *_project_modules("reachy_service"))
    robot = config.robot
    return cls(
        mode=robot.mode,
        host=robot.host,
        port=robot.port,
        media_backend=robot.media_backend,
    )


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
) -> BuiltPipeline:
    """Construct a Pipecat 1.19 worker pipeline from a bot configuration."""
    env = os.environ if environ is None else environ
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
    if llm is None:
        llm = build_llm(
            config.llm,
            api_key=resolve_key(config.llm.api_key_env, env),
            base_url=resolve_url(config.llm.base_url, env),
        )
    if reachy_service is None:
        reachy_service = _make_reachy_service(config)

    vad, turn_strategies, euphon = build_turn_components(config.turn)
    context = LLMContext(
        [{"role": "system", "content": config.llm.system_prompt}]
    )
    user_params = LLMUserAggregatorParams(
        vad_analyzer=vad, user_turn_strategies=turn_strategies
    )
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=user_params,
        assistant_params=LLMAssistantAggregatorParams(),
    )

    rtvi = RTVIProcessor() if _rtvi_enabled(config, transport) else None
    processors: list[Any] = [transport.input()]
    if rtvi is not None:
        processors.append(rtvi)
    processors.extend([stt, context_aggregator.user(), llm])
    if config.llm.provider != "mock":
        sanitizer_cls = _load(
            "SpokenTextSanitizerProcessor", *_project_modules("chat_llm")
        )
        processors.append(sanitizer_cls())
    processors.extend([tts, transport.output()])
    if euphon is not None:
        processors.append(euphon.agent_audio())
    wobbler = _make_wobbler(reachy_service)
    processors.extend([wobbler, context_aggregator.assistant()])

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
    )
    # Keep convenient handles for entrypoints without expanding the public
    # dataclass contract.
    built.context_aggregator = context_aggregator
    built.transport = transport
    built.wobbler = wobbler
    return built


async def run_built_pipeline(built: BuiltPipeline) -> None:
    """Run a built pipeline, including the optional Whisker worker."""
    if built.whisker_server is not None:
        await built.runner.add_workers(built.whisker_server)
    await built.runner.run(built.worker)
