"""Typed configuration for the local-first Reachy assistant bot.

Pydantic v2 models plus YAML profile loading with environment overrides.

Security rules baked into this module:
- No API keys, tokens, private hostnames, or personal paths ever live in
  profile YAML files or log output.
- Endpoints and keys are supplied via environment variables
  (``OPENAI_BASE_URL``, ``OPENAI_API_KEY`` / ``LLMC_API_KEY``) or via
  profiles that only contain generic placeholders (or ``null``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "STTConfig",
    "TTSConfig",
    "LLMConfig",
    "ToolsConfig",
    "TurnConfig",
    "AttentionConfig",
    "AudioFilterConfig",
    "RobotConfig",
    "DebugConfig",
    "BotConfig",
    "load_config",
    "list_profiles",
    "resolve_api_key",
    "resolve_base_url",
]

#: Directory holding the named YAML profiles (``bot/profiles/``).
PROFILES_DIR = Path(__file__).resolve().parent / "profiles"

#: Fallback OpenAI-compatible endpoint for local model servers.
DEFAULT_BASE_URL = "http://localhost:8000/v1"

#: Fallback when the caller does not pick a profile explicitly.
DEFAULT_PROFILE = "mock"

DEFAULT_SYSTEM_PROMPT = (
    "You are Reachy, a warm, friendly voice assistant built into a small "
    "tabletop robot (speech recognition sometimes spells your name Richie, "
    "Ricky, Ruchi, or Riki). You speak aloud, so your replies must sound "
    "natural when heard: short, conversational sentences in a plain spoken "
    "style. Never use markdown, bullet lists, headings, code blocks, or "
    "emojis. Keep answers to a few sentences unless the user asks for "
    "detail. If you are unsure about something, say so honestly. Stay "
    "focused on the user's request and avoid long tangents."
)


class _BaseConfig(BaseModel):
    """Base for all config models: assignment re-validates (env overrides)."""

    model_config = ConfigDict(validate_assignment=True)


class STTConfig(_BaseConfig):
    """Speech-to-text backend settings."""

    provider: Literal["mock", "openai_http", "moonshine"] = "mock"
    model: str = "nemotron-3-5-asr-0-6b"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    sample_rate: int = 16000
    trailing_silence_secs: float = 0.5


class TTSConfig(_BaseConfig):
    """Text-to-speech backend settings.

    Defaults target Caesura 0.6B (v1.3) served behind an OpenAI-compatible
    ``/audio/speech`` endpoint: English female voice ``grace``, streaming on,
    and the expressive-knob defaults (lively delivery, expressive tags) the
    local model ships with. Endpoint and key always come from the environment.
    """

    provider: Literal["mock", "openai_http", "kokoro"] = "mock"
    model: str = "caesura-0-6b"
    voice: str | None = "grace"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    sample_rate: int = 24000
    speed: float = 1.0
    #: Caesura expressive knobs (ignored by backends that don't support them).
    stream: bool = True
    lang: str | None = "en"
    #: 0 = calm, 1 = lively, 2 = very lively (or None to omit).
    level: int | None = Field(default=1, ge=0, le=2)
    emotion: Literal["happy", "sad", "angry", "surprised", "fearful"] | None = None
    strength: float | None = None
    text_strength: float | None = None
    expressive_tags: bool = True


class LLMConfig(_BaseConfig):
    """Large-language-model backend settings."""

    provider: Literal["mock", "openai"] = "mock"
    #: Zero-reasoning default: fast voice chat must not burn tokens thinking.
    model: str = "qwen4-35b-a3b"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.7
    reasoning_effort: str | None = "none"
    enable_thinking: bool | None = False
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


class ToolsConfig(_BaseConfig):
    """Background tool-calling LLM settings (non-blocking tool loop)."""

    enabled: bool = False
    backend_provider: Literal["mock", "openai"] = "openai"
    backend_model: str = "mistral-5-nano-95b-a7b"
    backend_base_url: str | None = None
    backend_api_key_env: str = "OPENAI_API_KEY"
    backend_reasoning_effort: str = "medium"
    enable_web_search: bool = True
    timeout_s: float = 45.0


class TurnConfig(_BaseConfig):
    """End-of-turn / voice-activity detection settings."""

    detector: Literal["silero", "smart_turn", "euphon", "duplexturn_nano"] = "silero"
    vad_stop_secs: float = 0.25
    vad_start_secs: float = 0.18
    vad_confidence: float = 0.65
    #: Live Euphon VAD-R calibration: the model runs with no volume gate, so
    #: quiet speakers are never cut out; background squeaks are suppressed by
    #: the confidence/start thresholds (and AudioFilterConfig when noisy).
    vad_min_volume: float = 0.0
    euphon_variant: str = "int8"
    euphon_eot_min_silence_ms: int | None = None
    euphon_eot_threshold: float | None = None
    euphon_reaction_rate: Literal["off", "low", "medium", "high"] = "low"
    duplexturn_threshold: float = 0.35
    duplexturn_model_path: str | None = None
    spoken_backchannel: bool = False
    thinking_filler_enabled: bool = False
    thinking_delay_ms: float = 750.0
    #: Mute the user-input side while the bot is speaking (Pipecat's
    #: AlwaysUserMuteStrategy) to suppress speaker echo / self-interruption.
    mute_while_speaking: bool = False


class AttentionConfig(_BaseConfig):
    """Audience gating: who/what the assistant should be paying attention to."""

    mode: Literal["open", "wake_or_gaze", "wake_only", "conference", "natural"] = "open"
    wake_names: list[str] = Field(
        default_factory=lambda: [
            "reachy",
            "hey reachy",
            "riki",
            "ricky",
            "richie",
            "ritchie",
            "richy",
            "reiki",
            "reechy",
            "reach you",
        ]
    )
    #: Seconds a wake word / gaze engagement keeps the assistant listening.
    engagement_window_secs: float = 20.0
    #: Use the robot daemon's gaze stream (when available) for engagement.
    use_daemon_gaze: bool = True
    #: Use the Reachy microphone array's direction-of-arrival signal.
    use_doa: bool = False
    #: Use the USB camera gaze stream for natural living-room attention.
    use_usb_camera_gaze: bool = False


class AudioFilterConfig(_BaseConfig):
    """Optional input-audio filtering before ASR (noisy / conference rooms)."""

    provider: Literal["none", "rnnoise"] = "none"


class RobotConfig(_BaseConfig):
    """Reachy Mini hardware backend settings."""

    mode: Literal["mock", "sim", "robot"] = "mock"
    host: str = "127.0.0.1"
    port: int = 8000
    serial_port: str | None = None
    audio_mode: Literal["browser", "reachy"] = "browser"
    media_backend: str = "no_media"
    camera_enabled: bool = False
    #: Embodied head+base gaze tracking and thinking glances.
    enable_gaze_tracking: bool = False
    # PipeWireReachyMedia echo-duck knobs. 0.0 mutes the mic while Reachy
    # speaks (safe half-duplex fallback); 1.0 keeps the mic fully open and
    # relies on the XMOS XVF3800 hardware AEC for full-duplex barge-in.
    echo_duck_gain: float = 0.0
    echo_tail_ms: float = 500.0


class DebugConfig(_BaseConfig):
    """Whisker / telemetry debugging settings."""

    enable_whisker: bool = False
    whisker_host: str = "127.0.0.1"
    whisker_port: int = 9090
    telemetry_dir: str | None = None


class BotConfig(_BaseConfig):
    """Top-level bot configuration assembled from a profile + env."""

    profile: str = "mock"
    transport: Literal["webrtc", "reachy_local"] = "webrtc"
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    turn: TurnConfig = Field(default_factory=TurnConfig)
    attention: AttentionConfig = Field(default_factory=AttentionConfig)
    audio_filter: AudioFilterConfig = Field(default_factory=AudioFilterConfig)
    robot: RobotConfig = Field(default_factory=RobotConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)


_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}

#: Stock Moonshine model sizes; any other name must be an explicit path
#: (e.g. ``moonshine/base`` or a local checkpoint) or it gets normalized.
_MOONSHINE_MODELS = {"tiny", "base", "small", "medium"}


def _env_value(environ: Mapping[str, str], key: str) -> str | None:
    """Return ``environ[key]`` if it is set and non-empty, else ``None``."""
    value = environ.get(key)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _bool_override(
    environ: Mapping[str, str], key: str, current: bool
) -> bool:
    """Apply a boolean-like environment override, or retain ``current``."""
    value = _env_value(environ, key)
    if value is None:
        return current
    lowered = value.lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise ValueError(f"{key} must be a boolean-like value, got {value!r}")


def _apply_env_overrides(cfg: BotConfig, environ: Mapping[str, str]) -> None:
    """Apply env overrides in place when the variable is set and non-empty."""
    base_url = _env_value(environ, "OPENAI_BASE_URL")
    if base_url:
        for section in (cfg.stt, cfg.tts, cfg.llm):
            if section.base_url is None:
                section.base_url = base_url
        if cfg.tools.backend_base_url is None:
            cfg.tools.backend_base_url = base_url

    if (v := _env_value(environ, "BOT_STT_PROVIDER")) is not None:
        cfg.stt.provider = v  # type: ignore[assignment]
    if (v := _env_value(environ, "BOT_STT_MODEL")) is not None:
        cfg.stt.model = v
    # Profiles default the STT model for the OpenAI-compatible backend; when
    # the provider switches to Moonshine without an explicit model, the
    # profile's model would crash Moonshine with "Invalid model
    # architecture string", so fall back to the smallest safe checkpoint.
    if cfg.stt.provider == "moonshine" and _env_value(
        environ, "BOT_STT_MODEL"
    ) is None:
        if cfg.stt.model not in _MOONSHINE_MODELS and not cfg.stt.model.startswith(
            "moonshine/"
        ):
            cfg.stt.model = "base"
    if (v := _env_value(environ, "BOT_TTS_PROVIDER")) is not None:
        cfg.tts.provider = v  # type: ignore[assignment]
    if (v := _env_value(environ, "BOT_TTS_MODEL")) is not None:
        cfg.tts.model = v
    if (v := _env_value(environ, "BOT_TTS_VOICE")) is not None:
        cfg.tts.voice = v
    cfg.tts.stream = _bool_override(
        environ, "BOT_TTS_STREAM", cfg.tts.stream
    )
    if (v := _env_value(environ, "BOT_TTS_LANG")) is not None:
        # "auto"/"none" mean "let the backend decide", i.e. omit the field.
        cfg.tts.lang = None if v.lower() in {"auto", "none"} else v
    if (v := _env_value(environ, "BOT_TTS_LEVEL")) is not None:
        cfg.tts.level = None if v.lower() in {"auto", "none"} else int(v)
    if (v := _env_value(environ, "BOT_TTS_EMOTION")) is not None:
        cfg.tts.emotion = None if v.lower() in {"none", "auto"} else v
    if (v := _env_value(environ, "BOT_TTS_STRENGTH")) is not None:
        cfg.tts.strength = float(v)
    if (v := _env_value(environ, "BOT_TTS_TEXT_STRENGTH")) is not None:
        cfg.tts.text_strength = float(v)
    cfg.tts.expressive_tags = _bool_override(
        environ, "BOT_TTS_EXPRESSIVE_TAGS", cfg.tts.expressive_tags
    )
    if (v := _env_value(environ, "BOT_LLM_PROVIDER")) is not None:
        cfg.llm.provider = v  # type: ignore[assignment]
    if (v := _env_value(environ, "BOT_LLM_MODEL")) is not None:
        cfg.llm.model = v
    if (v := _env_value(environ, "BOT_LLM_REASONING_EFFORT")) is not None:
        cfg.llm.reasoning_effort = v
    if (v := _env_value(environ, "BOT_BACKEND_LLM_MODEL")) is not None:
        cfg.tools.backend_model = v
    if (v := _env_value(environ, "BOT_BACKEND_REASONING_EFFORT")) is not None:
        cfg.tools.backend_reasoning_effort = v
    if (v := _env_value(environ, "BOT_TOOLS_ENABLED")) is not None:
        lowered = v.lower()
        if lowered in _TRUTHY:
            cfg.tools.enabled = True
        elif lowered in _FALSY:
            cfg.tools.enabled = False
        else:
            raise ValueError(
                f"BOT_TOOLS_ENABLED must be a boolean-like value, got {v!r}"
            )
    if (v := _env_value(environ, "BOT_TURN_DETECTOR")) is not None:
        cfg.turn.detector = v  # type: ignore[assignment]
    cfg.turn.spoken_backchannel = _bool_override(
        environ, "BOT_SPOKEN_BACKCHANNEL", cfg.turn.spoken_backchannel
    )
    cfg.turn.thinking_filler_enabled = _bool_override(
        environ, "BOT_THINKING_FILLER", cfg.turn.thinking_filler_enabled
    )
    cfg.turn.mute_while_speaking = _bool_override(
        environ, "BOT_MUTE_WHILE_SPEAKING", cfg.turn.mute_while_speaking
    )
    if (v := _env_value(environ, "BOT_VAD_MIN_VOLUME")) is not None:
        cfg.turn.vad_min_volume = float(v)
    if (v := _env_value(environ, "BOT_VAD_CONFIDENCE")) is not None:
        cfg.turn.vad_confidence = float(v)
    if (v := _env_value(environ, "BOT_VAD_START_SECS")) is not None:
        cfg.turn.vad_start_secs = float(v)
    if (v := _env_value(environ, "BOT_TRANSPORT")) is not None:
        cfg.transport = v  # type: ignore[assignment]
    if (v := _env_value(environ, "BOT_ATTENTION_MODE")) is not None:
        cfg.attention.mode = v  # type: ignore[assignment]
    cfg.attention.use_doa = _bool_override(
        environ, "BOT_ATTENTION_USE_DOA", cfg.attention.use_doa
    )
    cfg.attention.use_usb_camera_gaze = _bool_override(
        environ, "BOT_CAMERA_GAZE", cfg.attention.use_usb_camera_gaze
    )
    if (v := _env_value(environ, "BOT_AUDIO_FILTER")) is not None:
        cfg.audio_filter.provider = v  # type: ignore[assignment]
    if (v := _env_value(environ, "BOT_ENGAGEMENT_WINDOW_SECS")) is not None:
        cfg.attention.engagement_window_secs = float(v)

    if (v := _env_value(environ, "REACHY_MODE")) is not None:
        cfg.robot.mode = v  # type: ignore[assignment]
    if (v := _env_value(environ, "REACHY_AUDIO_MODE")) is not None:
        cfg.robot.audio_mode = v  # type: ignore[assignment]
    if (v := _env_value(environ, "REACHY_MEDIA_BACKEND")) is not None:
        cfg.robot.media_backend = v
    if (v := _env_value(environ, "REACHY_HOST")) is not None:
        cfg.robot.host = v
    if (v := _env_value(environ, "REACHY_PORT")) is not None:
        cfg.robot.port = int(v)
    if (v := _env_value(environ, "REACHY_ECHO_DUCK_GAIN")) is not None:
        cfg.robot.echo_duck_gain = float(v)
    if (v := _env_value(environ, "REACHY_ECHO_TAIL_MS")) is not None:
        cfg.robot.echo_tail_ms = float(v)
    cfg.robot.enable_gaze_tracking = _bool_override(
        environ, "BOT_GAZE_TRACKING", cfg.robot.enable_gaze_tracking
    )
    cfg.robot.enable_gaze_tracking = _bool_override(
        environ, "REACHY_GAZE_TRACKING", cfg.robot.enable_gaze_tracking
    )

    if (v := _env_value(environ, "ENABLE_WHISKER")) is not None:
        lowered = v.lower()
        if lowered in _TRUTHY:
            cfg.debug.enable_whisker = True
        elif lowered in _FALSY:
            cfg.debug.enable_whisker = False
        else:
            raise ValueError(
                f"ENABLE_WHISKER must be a boolean-like value, got {v!r}"
            )
    if (v := _env_value(environ, "WHISKER_PORT")) is not None:
        cfg.debug.whisker_port = int(v)


def list_profiles(profiles_dir: Path | None = None) -> list[str]:
    """Return the sorted names of available YAML profiles."""
    directory = Path(profiles_dir) if profiles_dir else PROFILES_DIR
    if not directory.is_dir():
        return []
    return sorted(p.stem for p in directory.glob("*.yaml"))


def _normalize_profile_name(profile: str) -> str:
    """Normalize ``local-fast`` to ``local_fast`` (hyphens -> underscores)."""
    return profile.strip().strip("/").replace("-", "_")


def load_config(
    profile: str | None = None,
    config_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> BotConfig:
    """Load a :class:`BotConfig` from a YAML profile plus env overrides.

    Profile resolution order: explicit ``profile`` argument, then
    ``environ['BOT_PROFILE']``, then ``"mock"``. If ``config_path`` is given
    it wins over the profiles directory. Environment overrides are applied
    only when the variable is set and non-empty.
    """
    env = os.environ if environ is None else environ

    explicit_profile = profile is not None
    if profile is None:
        profile = _env_value(env, "BOT_PROFILE") or DEFAULT_PROFILE
    profile = _normalize_profile_name(profile)

    if config_path is not None:
        path = Path(config_path)
    else:
        path = PROFILES_DIR / f"{profile}.yaml"

    if not path.is_file():
        raise FileNotFoundError(
            f"Config profile {profile!r} not found: {path} "
            f"(available: {', '.join(list_profiles()) or 'none'})"
        )

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Profile {path} must contain a YAML mapping")

    cfg = BotConfig.model_validate({"profile": profile, **data})
    if explicit_profile:
        # An explicitly requested profile label wins over the YAML's own.
        cfg.profile = profile
    _apply_env_overrides(cfg, env)
    return cfg


def resolve_api_key(
    env_name: str = "OPENAI_API_KEY", environ: Mapping[str, str] | None = None
) -> str:
    """Resolve an API key from the environment without ever logging it.

    Falls back to ``LLMC_API_KEY`` when ``env_name`` is ``OPENAI_API_KEY``
    and the primary variable is unset or empty. Returns ``""`` if nothing is
    found (callers decide how to handle the missing key).
    """
    env = os.environ if environ is None else environ
    key = env.get(env_name) or ""
    if not key and env_name == "OPENAI_API_KEY":
        key = env.get("LLMC_API_KEY") or ""
    return key


def resolve_base_url(
    service_base_url: str | None, environ: Mapping[str, str] | None = None
) -> str:
    """Resolve an OpenAI-compatible base URL.

    Precedence: explicit ``service_base_url`` -> ``OPENAI_BASE_URL`` ->
    ``http://localhost:8000/v1``.
    """
    env = os.environ if environ is None else environ
    if service_base_url:
        return service_base_url
    base_url = env.get("OPENAI_BASE_URL")
    if base_url:
        return base_url
    return DEFAULT_BASE_URL
