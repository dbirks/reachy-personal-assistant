"""Construct the supported Pipecat turn-taking profiles.

Optional model integrations are imported only when their profile is selected.
The factory never connects to a robot or starts a pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.turns.user_start import (
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

# Tests and applications may inject the optional DuplexTurn frame processor.
DuplexTurnPipecatProcessor = None


@dataclass
class TurnBundle:
    """Objects needed by a pipeline for one turn-detection profile."""

    detector: str
    vad_analyzer: Any
    user_turn_strategies: Any | None = None
    euphon: Any | None = None
    post_output_processors: list[FrameProcessor] = field(default_factory=list)
    interruption_authority: str = "aggregator"


def _cfg(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _vad_params(config: Any) -> VADParams:
    return VADParams(
        confidence=_cfg(config, "vad_confidence", 0.7),
        start_secs=_cfg(config, "vad_start_secs", 0.2),
        stop_secs=_cfg(config, "vad_stop_secs", 0.2),
        min_volume=_cfg(config, "vad_min_volume", 0.6),
    )


def _resolve(injected: Any, name: str, module: str) -> Any:
    if injected is not None:
        return injected
    try:
        imported = __import__(module, fromlist=[name])
        return getattr(imported, name)
    except (ImportError, AttributeError) as exc:
        raise ImportError(f"Turn profile requires {name} from {module}") from exc


def _silero(config: Any, cls: Any) -> Any:
    return cls(params=_vad_params(config))


def _analyzer_strategies(analyzer: Any, *, interruptions: bool) -> UserTurnStrategies:
    """Keep EOT detection while optionally leaving interruptions to another owner."""
    return UserTurnStrategies(
        start=[
            VADUserTurnStartStrategy(enable_interruptions=interruptions),
            TranscriptionUserTurnStartStrategy(enable_interruptions=interruptions),
        ],
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)],
    )


def _duplex_processor_class() -> Any:
    if DuplexTurnPipecatProcessor is not None:
        return DuplexTurnPipecatProcessor
    return _resolve(None, "DuplexTurnPipecatProcessor", "duplexturn.plugins.pipecat_plugin")


def _duplex_analyzer(cls: Any, config: Any) -> tuple[Any, str]:
    model_path = _cfg(config, "duplexturn_model_path", None) or "weights/duplexturn-nano/onnx"
    kwargs: dict[str, Any] = {
        "model_path": model_path,
        "threshold": _cfg(config, "duplexturn_threshold", 0.35),
    }
    cpu_count = _cfg(config, "duplexturn_cpu_count", None)
    if cpu_count is not None:
        kwargs["cpu_count"] = cpu_count
    return cls(**kwargs), model_path


def _duplex_processor(analyzer: Any, model_path: str, config: Any) -> FrameProcessor:
    """Share the analyzer's loaded ONNX model with the two-channel processor."""
    cls = _duplex_processor_class()
    model = getattr(analyzer, "nano", None)
    kwargs: dict[str, Any] = {"nano": True, "device": "cpu"}
    if model is not None:
        kwargs["model"] = model
    else:
        kwargs["model_path"] = model_path
    revision = _cfg(config, "duplexturn_revision", None)
    if revision is not None:
        kwargs["revision"] = revision
    interrupt_thr = _cfg(config, "duplexturn_interrupt_threshold", None)
    if interrupt_thr is not None:
        kwargs["interrupt_thr"] = interrupt_thr
    return cls(**kwargs)


def _check_authority(config: Any, expected: str) -> None:
    requested = _cfg(config, "interruption_authority", None)
    if requested is not None and requested != expected:
        raise ValueError(
            f"Conflicting interruption authority: requested {requested!r}, "
            f"but this profile uses {expected!r}"
        )
    if expected == "duplexturn" and _cfg(config, "aggregator_interruptions", False):
        raise ValueError("DuplexTurn and aggregator cannot both own interruptions")


def _euphon_bundle(config: Any, cls: Any) -> TurnBundle:
    rate = str(_cfg(config, "euphon_reaction_rate", "low") or "low").lower()
    if rate not in {"off", "low", "medium", "high"}:
        raise ValueError(f"Unknown Euphon reaction rate: {rate!r}")
    options: dict[str, Any] = {"reaction_rate": rate}
    for config_name, option_name in (
        ("euphon_eot_min_silence_ms", "eot_min_silence_ms"),
        ("euphon_eot_threshold", "eot_threshold"),
    ):
        value = _cfg(config, config_name, None)
        if value is not None:
            options[option_name] = value
    # VAD-R's reaction rate is a listener option.  ``reactions`` separately
    # enables the optional Backchannel-R text model; never download that
    # model implicitly just because VAD-R reactions are enabled.
    reactions = rate != "off" and bool(_cfg(config, "euphon_reactions", False))
    kwargs: dict[str, Any] = {
        "variant": _cfg(config, "euphon_variant", "int8") or "int8",
        "options": options,
        "reactions": reactions,
    }
    model_path = _cfg(config, "euphon_model_path", None)
    if model_path is not None:
        kwargs["model_path"] = model_path
    engine = cls(**kwargs)
    # Calibrated VAD params (noise tolerance: confidence floor + minimum
    # volume) keep distant background chatter from triggering speech starts.
    vad_params = _vad_params(config)
    try:
        vad_analyzer = engine.vad_analyzer(params=vad_params)
    except TypeError:
        # Fakes/older engines may not accept ``params``; fall back gracefully.
        vad_analyzer = engine.vad_analyzer()
    return TurnBundle(
        detector="euphon",
        vad_analyzer=vad_analyzer,
        user_turn_strategies=engine.user_turn_strategies(),
        euphon=engine,
        post_output_processors=[engine.agent_audio()],
    )


def build_turn_bundle(
    turn_config: Any,
    *,
    euphon_cls=None,
    smart_turn_cls=None,
    duplex_nano_cls=None,
    silero_cls=None,
) -> TurnBundle:
    """Build a turn bundle without opening network connections or hardware."""
    detector = str(_cfg(turn_config, "detector", "silero"))
    known = {"silero", "smart_turn", "euphon", "duplexturn_nano", "duplexturn_full"}
    if detector not in known:
        raise ValueError(f"Unknown turn detector: {detector!r}")
    authority = "duplexturn" if detector == "duplexturn_full" else "aggregator"
    _check_authority(turn_config, authority)

    if detector == "euphon":
        cls = _resolve(euphon_cls, "EuphonVADR", "pipecat_euphon_vad_r")
        return _euphon_bundle(turn_config, cls)

    silero_type = _resolve(silero_cls, "SileroVADAnalyzer", "pipecat.audio.vad.silero")
    vad = _silero(turn_config, silero_type)
    if detector == "silero":
        return TurnBundle(detector=detector, vad_analyzer=vad)

    if detector == "smart_turn":
        cls = _resolve(
            smart_turn_cls,
            "LocalSmartTurnAnalyzerV3",
            "pipecat.audio.turn.smart_turn.local_smart_turn_v3",
        )
        analyzer = cls()
        return TurnBundle(
            detector=detector,
            vad_analyzer=vad,
            user_turn_strategies=_analyzer_strategies(analyzer, interruptions=True),
        )

    cls = _resolve(
        duplex_nano_cls,
        "DuplexTurnNanoTurnAnalyzer",
        "duplexturn.plugins.pipecat_nano",
    )
    analyzer, model_path = _duplex_analyzer(cls, turn_config)
    if detector == "duplexturn_nano":
        return TurnBundle(
            detector=detector,
            vad_analyzer=vad,
            user_turn_strategies=_analyzer_strategies(analyzer, interruptions=True),
        )
    return TurnBundle(
        detector=detector,
        vad_analyzer=vad,
        user_turn_strategies=_analyzer_strategies(analyzer, interruptions=False),
        post_output_processors=[_duplex_processor(analyzer, model_path, turn_config)],
        interruption_authority=authority,
    )
