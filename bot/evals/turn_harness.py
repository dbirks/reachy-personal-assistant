"""Replayable, offline acoustic turn-taking evaluation.

The default path uses only deterministic synthetic PCM.  Pipecat model
adapters are imported lazily and are never needed by ``mock_baseline``.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np
import yaml

SAMPLE_RATE = 16000
SEGMENT_TYPES = frozenset({
    "user_speech", "user_pause", "assistant_speech", "user_backchannel",
    "user_barge_in", "ambient_noise",
})
USER_TYPES = frozenset({
    "user_speech", "user_pause", "user_backchannel", "user_barge_in",
    "ambient_noise",
})


@dataclass(frozen=True)
class TwoTrackAudio:
    """Aligned, little-endian, signed 16-bit mono PCM tracks."""

    user_pcm: bytes
    assistant_pcm: bytes
    sample_rate: int = SAMPLE_RATE
    markers: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sample_rate != SAMPLE_RATE:
            raise ValueError("the evaluation harness requires 16 kHz audio")
        if len(self.user_pcm) % 2 or len(self.assistant_pcm) % 2:
            raise ValueError("int16 PCM tracks must contain whole samples")

    @property
    def duration_ms(self) -> int:
        samples = max(len(self.user_pcm), len(self.assistant_pcm)) // 2
        return round(samples * 1000 / self.sample_rate)

    def pcm_array(self, track: str) -> np.ndarray:
        if track not in {"user", "assistant"}:
            raise ValueError("track must be 'user' or 'assistant'")
        pcm = self.user_pcm if track == "user" else self.assistant_pcm
        return np.frombuffer(pcm, dtype="<i2")


def _read_wav(path: str | Path) -> bytes:
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit mono WAV")
        if stream.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path}: expected a 16 kHz WAV")
        return stream.readframes(stream.getnframes())


def load_wav_pair(
    user_wav: str | Path, assistant_wav: str | Path,
    scenario: Mapping[str, Any] | None = None,
) -> TwoTrackAudio:
    """Load a local WAV pair, padding the shorter track with digital silence."""
    user_pcm = _read_wav(user_wav)
    assistant_pcm = _read_wav(assistant_wav)
    size = max(len(user_pcm), len(assistant_pcm))
    user_pcm = user_pcm.ljust(size, b"\0")
    assistant_pcm = assistant_pcm.ljust(size, b"\0")
    markers = dict(scenario or {})
    for key in ("user_wav", "assistant_wav", "audio"):
        markers.pop(key, None)
    markers.setdefault("source", "wav_pair")
    return TwoTrackAudio(user_pcm, assistant_pcm, markers=markers)


# Backwards-friendly descriptive alias for callers loading recorded pairs.
load_audio_pair = load_wav_pair


def load_scenarios(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate the small, deliberately strict scenario schema."""
    with Path(path).open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict) or not isinstance(document.get("scenarios"), list):
        raise ValueError("scenario file must contain a scenarios list")
    if document.get("sample_rate", SAMPLE_RATE) != SAMPLE_RATE:
        raise ValueError("scenario files must use 16000 Hz")
    scenarios: list[dict[str, Any]] = []
    names: set[str] = set()
    for raw in document["scenarios"]:
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
            raise ValueError("each scenario needs a name")
        name = raw["name"]
        if name in names:
            raise ValueError(f"duplicate scenario: {name}")
        names.add(name)
        duration = raw.get("duration_ms")
        segments = raw.get("segments")
        expectations = raw.get("expectations", {})
        if not isinstance(duration, int) or duration <= 0:
            raise ValueError(f"{name}: duration_ms must be positive")
        if not isinstance(segments, list) or not segments:
            raise ValueError(f"{name}: segments must be a non-empty list")
        if not isinstance(expectations, dict):
            raise ValueError(f"{name}: expectations must be a mapping")
        occupied: dict[str, list[tuple[int, int]]] = {"user": [], "assistant": []}
        for segment in segments:
            if not isinstance(segment, dict) or segment.get("type") not in SEGMENT_TYPES:
                raise ValueError(f"{name}: invalid segment type")
            start, end = segment.get("start_ms"), segment.get("end_ms")
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError(f"{name}: segment times must be integers")
            if not 0 <= start < end <= duration:
                raise ValueError(f"{name}: segment outside scenario timeline")
            track = "assistant" if segment["type"] == "assistant_speech" else "user"
            if any(start < old_end and old_start < end for old_start, old_end in occupied[track]):
                raise ValueError(f"{name}: overlapping segments on {track} track")
            occupied[track].append((start, end))
        scenarios.append(raw)
    return scenarios


def _speech_burst(
    duration_ms: int, seed: int, *, assistant: bool = False,
    backchannel: bool = False,
) -> np.ndarray:
    """Make a deterministic harmonic, syllabic burst (not a recording)."""
    count = max(1, round(duration_ms * SAMPLE_RATE / 1000))
    t = np.arange(count, dtype=np.float32) / SAMPLE_RATE
    fundamental = (165 if assistant else 115) + (seed * 37) % 55
    phase = (seed % 11) * 0.17
    signal = (
        np.sin(2 * np.pi * fundamental * t + phase)
        + 0.42 * np.sin(2 * np.pi * fundamental * 2 * t)
        + 0.18 * np.sin(2 * np.pi * fundamental * 3 * t)
    )
    syllables = 0.58 + 0.42 * (0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t + phase))
    attack = np.minimum(1.0, t / 0.025)
    release = np.minimum(1.0, (count - np.arange(count)) / (0.025 * SAMPLE_RATE))
    signal *= syllables * np.maximum(0.0, np.minimum(attack, release))
    signal /= max(1.0, float(np.max(np.abs(signal))))
    amplitude = 0.28 if backchannel else (0.52 if assistant else 0.62)
    return (signal * amplitude).astype(np.float32)


def _noise_burst(duration_ms: int, seed: int) -> np.ndarray:
    """Make a short click or cough-like energy transient."""
    count = max(1, round(duration_ms * SAMPLE_RATE / 1000))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, count).astype(np.float32)
    t = np.arange(count, dtype=np.float32) / max(1, count - 1)
    envelope = np.sin(np.pi * t) ** 2 if duration_ms > 40 else np.exp(-5 * t)
    noise *= envelope
    noise /= max(1.0, float(np.max(np.abs(noise))))
    return (noise * 0.72).astype(np.float32)


def _pcm_bytes(samples: np.ndarray) -> bytes:
    values = np.clip(samples, -1.0, 1.0) * 32767
    return values.astype("<i2").tobytes()


def synthesize_scenario_tracks(
    scenario: Mapping[str, Any], *, user_wav: str | Path | None = None,
    assistant_wav: str | Path | None = None,
) -> TwoTrackAudio:
    """Synthesize aligned user/assistant tracks from a scenario mapping.

    If a scenario supplies ``user_wav`` and ``assistant_wav`` (or an ``audio``
    mapping with those keys), the local pair is loaded instead.
    """
    if not isinstance(scenario, Mapping):
        raise TypeError("scenario must be a mapping")
    audio_config = scenario.get("audio", {})
    if not isinstance(audio_config, Mapping):
        raise ValueError("audio must be a mapping")
    if user_wav is None:
        user_wav = scenario.get("user_wav", audio_config.get("user_wav"))
    if assistant_wav is None:
        assistant_wav = scenario.get("assistant_wav", audio_config.get("assistant_wav"))
    if user_wav or assistant_wav:
        if not user_wav or not assistant_wav:
            raise ValueError("both user_wav and assistant_wav are required")
        return load_wav_pair(user_wav, assistant_wav, scenario)
    duration_ms = int(scenario["duration_ms"])
    count = round(duration_ms * SAMPLE_RATE / 1000)
    user = np.zeros(count, dtype=np.float32)
    assistant = np.zeros(count, dtype=np.float32)
    name = str(scenario.get("name", "scenario"))
    seed_base = sum(ord(char) for char in name)
    speech_types = {
        "user_speech", "assistant_speech", "user_backchannel", "user_barge_in"
    }
    for index, segment in enumerate(scenario["segments"]):
        kind = segment["type"]
        if kind not in speech_types and kind != "ambient_noise":
            continue
        start = round(int(segment["start_ms"]) * SAMPLE_RATE / 1000)
        end = round(int(segment["end_ms"]) * SAMPLE_RATE / 1000)
        seed = seed_base + index * 101
        if kind == "ambient_noise":
            burst = _noise_burst(int(segment["end_ms"]) - int(segment["start_ms"]), seed)
            user[start:end] = burst[: end - start]
            continue
        is_assistant = kind == "assistant_speech"
        burst = _speech_burst(
            int(segment["end_ms"]) - int(segment["start_ms"]), seed,
            assistant=is_assistant, backchannel=kind == "user_backchannel",
        )
        target = assistant if is_assistant else user
        target[start:end] = burst[: end - start]
    segments = [dict(segment) for segment in scenario["segments"]]
    markers: dict[str, Any] = {
        "scenario": name,
        "sample_rate": SAMPLE_RATE,
        "duration_ms": duration_ms,
        "segments": segments,
        "expectations": dict(scenario.get("expectations", {})),
    }
    for kind in sorted(SEGMENT_TYPES):
        markers[f"{kind}_ranges_ms"] = [
            [int(s["start_ms"]), int(s["end_ms"])]
            for s in segments if s["type"] == kind
        ]
    return TwoTrackAudio(_pcm_bytes(user), _pcm_bytes(assistant), markers=markers)


@dataclass(frozen=True)
class DetectionResult:
    """Detector decisions in milliseconds, relative to the replay timeline."""

    speech_segments: tuple[tuple[int, int], ...] = ()
    endpoints: tuple[int, ...] = ()
    interruptions: tuple[int, ...] = ()
    self_triggers: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "speech_segments": [list(segment) for segment in self.speech_segments],
            "endpoints_ms": list(self.endpoints),
            "interruptions_ms": list(self.interruptions),
            "self_triggers_ms": list(self.self_triggers),
        }


class TurnEvaluator(Protocol):
    """Interface implemented by offline detector adapters."""

    name: str

    def evaluate(self, audio: TwoTrackAudio) -> DetectionResult:
        ...


def _energy_regions(
    pcm: bytes, *, sample_rate: int = SAMPLE_RATE, min_duration_ms: int = 120,
    threshold: float = 0.025, frame_ms: int = 10,
) -> list[tuple[int, int]]:
    """Find sustained energy regions; short transient clicks are rejected."""
    samples = np.frombuffer(pcm, dtype="<i2")
    if not len(samples):
        return []
    frame_size = max(1, round(sample_rate * frame_ms / 1000))
    padded = np.pad(samples, (0, (-len(samples)) % frame_size))
    frames = padded.reshape(-1, frame_size).astype(np.float32) / 32768.0
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = rms >= threshold
    regions: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_active in enumerate(active):
        if is_active and start is None:
            start = index
        if start is not None and (not is_active or index == len(active) - 1):
            stop = index if not is_active else index + 1
            start_ms = start * frame_ms
            end_ms = min(round(len(samples) * 1000 / sample_rate), stop * frame_ms)
            if end_ms - start_ms >= min_duration_ms:
                regions.append((start_ms, end_ms))
            start = None
    return regions


def _overlaps(
    start: int, end: int, regions: Iterable[tuple[int, int]],
) -> bool:
    return any(start < region_end and region_start < end
               for region_start, region_end in regions)


def _energy_result(audio: TwoTrackAudio, **options: Any) -> DetectionResult:
    """A transparent energy/silence baseline for offline A0 comparisons."""
    min_speech_ms = int(options.get("min_speech_ms", 120))
    pause_merge_ms = int(options.get("pause_merge_ms", 1000))
    stop_ms = int(options.get("stop_ms", 1000))
    backchannel_max_ms = int(options.get("backchannel_max_ms", 300))
    user_raw = _energy_regions(
        audio.user_pcm, min_duration_ms=min_speech_ms
    )
    assistant_raw = _energy_regions(
        audio.assistant_pcm, min_duration_ms=min_speech_ms
    )
    merged: list[tuple[int, int]] = []
    for start, end in user_raw:
        if merged:
            old_start, old_end = merged[-1]
            gap = start - old_end
            if 0 <= gap <= pause_merge_ms and not _overlaps(
                old_end, start, assistant_raw
            ):
                merged[-1] = (old_start, end)
                continue
        merged.append((start, end))
    endpoints: list[int] = []
    for index, (_, end) in enumerate(merged):
        endpoint = end + stop_ms
        if endpoint > audio.duration_ms:
            continue
        next_start = merged[index + 1][0] if index + 1 < len(merged) else None
        if next_start is not None and next_start < endpoint:
            continue
        endpoints.append(endpoint)
    interruptions: list[int] = []
    for start, end in user_raw:
        if not _overlaps(start, end, assistant_raw):
            continue
        # Short listener responses are not treated as barge-ins by this A0
        # baseline.  Longer overlapping speech remains an interruption.
        if end - start <= backchannel_max_ms:
            continue
        interruptions.append(start)
    return DetectionResult(
        speech_segments=tuple(user_raw), endpoints=tuple(endpoints),
        interruptions=tuple(interruptions),
    )


class SileroSilenceEvaluator:
    """A0 adapter: energy baseline by default, real Silero VAD on request."""

    def __init__(
        self, *, use_silero: bool = False, analyzer: Any = None,
        name: str | None = None, **options: Any,
    ) -> None:
        self.use_silero = use_silero
        self.analyzer = analyzer
        self.name = name or (
            "silero" if use_silero or analyzer is not None else "mock_baseline"
        )
        self.options = options

    def _get_analyzer(self) -> Any:
        if self.analyzer is None:
            silero = importlib.import_module("pipecat.audio.vad.silero")
            vad_module = importlib.import_module("pipecat.audio.vad.vad_analyzer")
            params = vad_module.VADParams(
                confidence=0.5, start_secs=0.06, stop_secs=0.2, min_volume=0.0
            )
            self.analyzer = silero.SileroVADAnalyzer(
                sample_rate=SAMPLE_RATE, params=params
            )
        return self.analyzer

    def evaluate(self, audio: TwoTrackAudio) -> DetectionResult:
        if self.analyzer is not None:
            return _evaluate_with_vad(self.analyzer, audio)
        if self.use_silero:
            # A fresh analyzer per replay prevents state leaking between tracks.
            analyzer = self._get_analyzer()
            self.analyzer = None
            return _evaluate_with_vad(analyzer, audio, cleanup=True)
        return _energy_result(audio, **self.options)

    def analyze(self, audio: TwoTrackAudio) -> DetectionResult:
        return self.evaluate(audio)


def _result_from_regions(
    user_raw: Sequence[tuple[int, int]],
    assistant_raw: Sequence[tuple[int, int]],
    duration_ms: int, *, pause_merge_ms: int = 1000, stop_ms: int = 1000,
    backchannel_max_ms: int = 300,
) -> DetectionResult:
    """Convert acoustic speech regions into the common detector result."""
    merged: list[tuple[int, int]] = []
    for start, end in user_raw:
        if merged:
            old_start, old_end = merged[-1]
            gap = start - old_end
            if 0 <= gap <= pause_merge_ms and not _overlaps(
                old_end, start, assistant_raw
            ):
                merged[-1] = (old_start, end)
                continue
        merged.append((start, end))
    endpoints: list[int] = []
    for index, (_, end) in enumerate(merged):
        endpoint = end + stop_ms
        if endpoint > duration_ms:
            continue
        next_start = merged[index + 1][0] if index + 1 < len(merged) else None
        if next_start is not None and next_start < endpoint:
            continue
        endpoints.append(endpoint)
    interruptions = [
        start for start, end in user_raw
        if _overlaps(start, end, assistant_raw)
        and end - start > backchannel_max_ms
    ]
    return DetectionResult(
        speech_segments=tuple(user_raw), endpoints=tuple(endpoints),
        interruptions=tuple(interruptions),
    )


def _run_async(coroutine: Any) -> Any:
    """Run an adapter coroutine from the synchronous suite API."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    coroutine.close()
    raise RuntimeError("detector adapters must be run outside a running event loop")


async def _vad_detection(analyzer: Any, audio: TwoTrackAudio) -> DetectionResult:
    """Replay PCM through a Pipecat VADAnalyzer and collect speaking runs."""
    analyzer.set_sample_rate(audio.sample_rate)
    frame_count = int(analyzer.num_frames_required())
    chunk_size = frame_count * 2
    timeline: list[tuple[int, int, str]] = []
    for offset in range(0, len(audio.user_pcm), chunk_size):
        chunk = audio.user_pcm[offset:offset + chunk_size]
        actual_samples = len(chunk) // 2
        if len(chunk) < chunk_size:
            chunk = chunk.ljust(chunk_size, b"\0")
        state = await analyzer.analyze_audio(chunk)
        start_ms = round(offset * 1000 / audio.sample_rate)
        end_ms = min(
            audio.duration_ms,
            round((offset + actual_samples) * 1000 / audio.sample_rate),
        )
        timeline.append((start_ms, max(start_ms, end_ms), state.name))
    user_raw: list[tuple[int, int]] = []
    start: int | None = None
    previous_end = 0
    for start_ms, end_ms, state_name in timeline:
        speaking = state_name == "SPEAKING"
        if speaking and start is None:
            start = start_ms
        if start is not None and (not speaking or end_ms == audio.duration_ms):
            stop = end_ms if speaking else start_ms
            if stop - start >= 20:
                user_raw.append((start, stop))
            start = None
        previous_end = end_ms
    assistant_raw = _energy_regions(audio.assistant_pcm)
    return _result_from_regions(user_raw, assistant_raw, audio.duration_ms)


def _evaluate_with_vad(analyzer: Any, audio: TwoTrackAudio, *, cleanup: bool = False) -> DetectionResult:
    async def run() -> DetectionResult:
        try:
            return await _vad_detection(analyzer, audio)
        finally:
            if cleanup:
                await analyzer.cleanup()
    return _run_async(run())


class EuphonVADREvaluator:
    """Lazy Euphon VAD-R adapter (detector B)."""

    name = "euphon_vad_r"

    def __init__(self, *, engine: Any = None, variant: str = "int8", **options: Any) -> None:
        self.engine = engine
        self.variant = variant
        self.options = options

    def evaluate(self, audio: TwoTrackAudio) -> DetectionResult:
        engine = self.engine
        cleanup = False
        if engine is None:
            module = importlib.import_module("pipecat_euphon_vad_r")
            engine = module.EuphonVADR(
                variant=self.variant, reactions=False, options=self.options or None
            )
            cleanup = True
        analyzer = engine.vad_analyzer()
        return _evaluate_with_vad(analyzer, audio, cleanup=cleanup)

    def analyze(self, audio: TwoTrackAudio) -> DetectionResult:
        return self.evaluate(audio)


async def _smart_turn_detection(analyzer: Any, audio: TwoTrackAudio) -> DetectionResult:
    """Replay 20 ms chunks through a Smart Turn analyzer."""
    analyzer.set_sample_rate(audio.sample_rate)
    baseline = _energy_result(audio)
    endpoints: list[int] = []
    chunk_size = round(audio.sample_rate * 0.020) * 2
    for offset in range(0, len(audio.user_pcm), chunk_size):
        chunk = audio.user_pcm[offset:offset + chunk_size]
        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
        is_speech = bool(len(samples) and float(np.sqrt(np.mean(samples * samples))) >= 0.025)
        state = analyzer.append_audio(chunk, is_speech=is_speech)
        if state.name == "COMPLETE":
            end_state, _ = await analyzer.analyze_end_of_turn()
            if end_state.name == "COMPLETE":
                endpoints.append(min(
                    audio.duration_ms,
                    round((offset + len(chunk)) * 1000 / (audio.sample_rate * 2)),
                ))
    return DetectionResult(
        speech_segments=baseline.speech_segments, endpoints=tuple(endpoints),
        interruptions=baseline.interruptions,
    )


class LocalSmartTurnEvaluator:
    """Lazy LocalSmartTurnAnalyzerV3 adapter (detector A1)."""

    name = "smart_turn"

    def __init__(self, *, analyzer: Any = None, params: Any = None) -> None:
        self.analyzer = analyzer
        self.params = params

    def evaluate(self, audio: TwoTrackAudio) -> DetectionResult:
        analyzer = self.analyzer
        cleanup = False
        if analyzer is None:
            module = importlib.import_module(
                "pipecat.audio.turn.smart_turn.local_smart_turn_v3"
            )
            kwargs: dict[str, Any] = {"sample_rate": audio.sample_rate}
            if self.params is not None:
                kwargs["params"] = self.params
            analyzer = module.LocalSmartTurnAnalyzerV3(**kwargs)
            cleanup = True

        async def run() -> DetectionResult:
            try:
                return await _smart_turn_detection(analyzer, audio)
            finally:
                if cleanup:
                    await analyzer.cleanup()
        return _run_async(run())

    def analyze(self, audio: TwoTrackAudio) -> DetectionResult:
        return self.evaluate(audio)


# Descriptive aliases used by different A/B invocation scripts.
SmartTurnEvaluator = LocalSmartTurnEvaluator
EuphonEvaluator = EuphonVADREvaluator


@dataclass
class ScenarioResult:
    detector: str
    scenario: str
    repetition: int
    passed: bool
    failures: list[str]
    metrics: dict[str, Any]
    detection: DetectionResult

    @property
    def scenario_name(self) -> str:
        return self.scenario

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "scenario": self.scenario,
            "repetition": self.repetition,
            "passed": self.passed,
            "failures": list(self.failures),
            "metrics": dict(self.metrics),
            "detection": self.detection.to_dict(),
        }


@dataclass
class SuiteReport:
    results: list[ScenarioResult]
    aggregate: dict[str, dict[str, Any]]
    detectors: tuple[str, ...]
    repetitions: int

    @property
    def scenarios(self) -> list[ScenarioResult]:
        return self.results

    @property
    def metrics(self) -> dict[str, dict[str, Any]]:
        return self.aggregate

    def to_dict(self) -> dict[str, Any]:
        # Deliberately exclude source paths, PCM, transcripts, and markers.
        return {
            "schema_version": 1,
            "detectors": list(self.detectors),
            "repetitions": self.repetitions,
            "results": [result.to_dict() for result in self.results],
            "aggregate": self.aggregate,
        }


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _ranges(audio: TwoTrackAudio, kind: str) -> list[tuple[int, int]]:
    values = audio.markers.get(f"{kind}_ranges_ms")
    if values is not None:
        return [(int(value[0]), int(value[1])) for value in values]
    return [
        (int(segment["start_ms"]), int(segment["end_ms"]))
        for segment in audio.markers.get("segments", [])
        if segment.get("type") == kind
    ]


def _contains(ranges: Sequence[tuple[int, int]], time_ms: int) -> bool:
    return any(start <= time_ms <= end for start, end in ranges)


def _score_scenario(
    detector: str, scenario: Mapping[str, Any], audio: TwoTrackAudio,
    detection: DetectionResult, repetition: int,
) -> ScenarioResult:
    expectations = scenario.get("expectations", {})
    speech = _ranges(audio, "user_speech")
    pauses = _ranges(audio, "user_pause")
    barges = _ranges(audio, "user_barge_in")
    backchannels = _ranges(audio, "user_backchannel")
    premature: list[int] = []
    for endpoint in detection.endpoints:
        in_speech = any(start < endpoint < end for start, end in speech)
        in_internal_pause = any(
            start <= endpoint < end
            and any(later_start > end for later_start, _ in speech)
            for start, end in pauses
        )
        if in_speech or in_internal_pause:
            premature.append(endpoint)
    max_latency = int(expectations.get("max_stop_latency_ms", 200))
    valid_interruptions: list[int] = []
    on_time_interruptions = 0
    latencies: list[float] = []
    expected_barge_count = len(barges) if expectations.get("expect_barge_in_stop") else 0
    for start, end in barges:
        if not expectations.get("expect_barge_in_stop"):
            continue
        candidates = [
            event for event in detection.interruptions
            if start <= event <= end + max(1000, max_latency)
        ]
        if candidates:
            event = min(candidates, key=lambda value: abs(value - start))
            valid_interruptions.append(event)
            latency = float(max(0, event - start))
            latencies.append(latency)
            if latency <= max_latency:
                on_time_interruptions += 1
    incorrect_backchannels = [
        (start, end) for start, end in backchannels
        if any(start <= event <= end for event in detection.interruptions)
    ]
    user_activity = speech + barges + backchannels
    first_speech_start = min(
        (start for start, _ in user_activity), default=audio.duration_ms
    )
    false_triggers = list(detection.self_triggers)
    false_triggers.extend(
        endpoint for endpoint in detection.endpoints
        if endpoint < first_speech_start
    )
    user_pcm = audio.pcm_array("user").astype(np.int32)
    assistant_pcm = audio.pcm_array("assistant").astype(np.int32)
    clipped = bool(
        np.any(np.abs(user_pcm) >= 32767) or np.any(np.abs(assistant_pcm) >= 32767)
    )
    aligned = len(audio.user_pcm) == len(audio.assistant_pcm)
    assistant_regions = _energy_regions(audio.assistant_pcm)
    declared_assistant = _ranges(audio, "assistant_speech")
    stale_audio = any(
        not _overlaps(start, end, declared_assistant)
        for start, end in assistant_regions
    )
    failures: list[str] = []
    if expectations.get("expect_premature_reply") is False and premature:
        failures.append("premature endpoint during an internal user pause")
    if expectations.get("expect_barge_in_stop") and on_time_interruptions != expected_barge_count:
        failures.append("required barge-in stop was not detected within the latency budget")
    if expectations.get("expect_keep_talking_on_backchannel") and incorrect_backchannels:
        failures.append("assistant playback was interrupted by a backchannel")
    if expectations.get("expect_barge_in_stop") is False and incorrect_backchannels:
        failures.append("unexpected interruption during assistant playback")
    if expectations.get("expect_self_trigger") is False and false_triggers:
        failures.append("spurious self-trigger during silence or ambient noise")
    if expectations.get("expect_no_clipped_audio") and (clipped or not aligned):
        failures.append("clipped or misaligned audio")
    if expectations.get("expect_no_stale_audio") and (stale_audio or not aligned):
        failures.append("audio outside the declared playback timeline")
    metrics = {
        "premature_endpoints": len(premature),
        "expected_barge_ins": expected_barge_count,
        "valid_interruptions": len(valid_interruptions),
        "on_time_interruptions": on_time_interruptions,
        "backchannel_opportunities": len(backchannels),
        "incorrect_backchannels": len(incorrect_backchannels),
        "false_self_triggers": len(false_triggers),
        "self_trigger_opportunities": int(
            expectations.get("expect_self_trigger") is False
        ),
        "stop_latencies_ms": latencies,
        "clipped": clipped,
        "aligned": aligned,
        "stale_audio": stale_audio,
    }
    return ScenarioResult(
        detector=detector, scenario=str(scenario["name"]), repetition=repetition,
        passed=not failures, failures=failures, metrics=metrics, detection=detection,
    )


def _aggregate(results: Sequence[ScenarioResult]) -> dict[str, dict[str, Any]]:
    """Calculate scenario-level rates and interruption latency percentiles."""
    aggregate: dict[str, dict[str, Any]] = {}
    detectors = list(dict.fromkeys(result.detector for result in results))
    for detector in detectors:
        subset = [result for result in results if result.detector == detector]
        total = len(subset)
        passed = sum(result.passed for result in subset)
        premature = sum(bool(result.metrics["premature_endpoints"]) for result in subset)
        expected = sum(result.metrics["expected_barge_ins"] for result in subset)
        valid = sum(result.metrics["valid_interruptions"] for result in subset)
        backchannels = sum(result.metrics["backchannel_opportunities"] for result in subset)
        incorrect = sum(result.metrics["incorrect_backchannels"] for result in subset)
        negative = sum(result.metrics["self_trigger_opportunities"] for result in subset)
        false_triggers = sum(
            bool(result.metrics["false_self_triggers"])
            for result in subset if result.metrics["self_trigger_opportunities"]
        )
        latencies = [
            latency for result in subset
            for latency in result.metrics["stop_latencies_ms"]
        ]
        p50 = _percentile(latencies, 50)
        p95 = _percentile(latencies, 95)
        aggregate[detector] = {
            "scenario_count": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total else 0.0,
            "premature_endpoint_rate": premature / total if total else 0.0,
            "valid_interruption_recall": valid / expected if expected else 0.0,
            "incorrect_interruption_on_backchannels": (
                incorrect / backchannels if backchannels else 0.0
            ),
            "false_self_trigger_rate": false_triggers / negative if negative else 0.0,
            "p50_stop_latency_ms": p50,
            "p95_stop_latency_ms": p95,
            "stop_latency_ms": {"p50": p50, "p95": p95, "count": len(latencies)},
            "counts": {
                "premature_endpoint_scenarios": premature,
                "expected_barge_ins": expected,
                "valid_interruptions": valid,
                "backchannel_opportunities": backchannels,
                "incorrect_backchannels": incorrect,
                "false_self_trigger_scenarios": false_triggers,
                "self_trigger_opportunities": negative,
            },
        }
    return aggregate


_DETECTOR_ALIASES = {
    "mock_baseline": "mock_baseline", "energy": "mock_baseline",
    "silence": "mock_baseline", "silero": "silero",
    "silero_vad": "silero", "silero_silence": "silero",
    "euphon": "euphon_vad_r", "euphon_vadr": "euphon_vad_r",
    "euphon_vad_r": "euphon_vad_r", "smart_turn": "smart_turn",
    "local_smart_turn": "smart_turn", "local_smart_turn_v3": "smart_turn",
    "a0": "mock_baseline", "a1": "smart_turn", "b": "euphon_vad_r",
}


def _make_evaluator(detector: str) -> TurnEvaluator:
    normalized = detector.strip().lower().replace("-", "_")
    if normalized not in _DETECTOR_ALIASES:
        raise ValueError(f"unknown detector: {detector}")
    canonical = _DETECTOR_ALIASES[normalized]
    if canonical == "mock_baseline":
        return SileroSilenceEvaluator(name="mock_baseline")
    if canonical == "silero":
        return SileroSilenceEvaluator(use_silero=True, name="silero")
    if canonical == "euphon_vad_r":
        return EuphonVADREvaluator()
    return LocalSmartTurnEvaluator()


def run_suite(
    scenarios_path: str | Path | Sequence[Mapping[str, Any]],
    detectors: Sequence[str] | str = ("mock_baseline",), repetitions: int = 1,
) -> SuiteReport:
    """Run every scenario/repetition for each requested detector."""
    if isinstance(detectors, str):
        detectors = (detectors,)
    if not detectors:
        raise ValueError("at least one detector is required")
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if isinstance(scenarios_path, (str, Path)):
        scenarios = load_scenarios(scenarios_path)
    else:
        scenarios = [dict(scenario) for scenario in scenarios_path]
    names = [_DETECTOR_ALIASES.get(
        detector.strip().lower().replace("-", "_"), detector
    ) for detector in detectors]
    # Validate names before doing any expensive model initialization.
    for detector in detectors:
        normalized = detector.strip().lower().replace("-", "_")
        if normalized not in _DETECTOR_ALIASES:
            raise ValueError(f"unknown detector: {detector}")
    results: list[ScenarioResult] = []
    for detector in names:
        evaluator = _make_evaluator(detector)
        for repetition in range(repetitions):
            for scenario in scenarios:
                audio = synthesize_scenario_tracks(scenario)
                detection = evaluator.evaluate(audio)
                results.append(_score_scenario(
                    detector, scenario, audio, detection, repetition
                ))
    return SuiteReport(
        results=results, aggregate=_aggregate(results),
        detectors=tuple(names), repetitions=repetitions,
    )


def format_markdown_report(report: SuiteReport) -> str:
    """Render a compact, path-free human-readable summary."""
    lines = [
        "# Acoustic turn-taking evaluation", "",
        "| Detector | Scenarios | Passed | Pass rate | Premature endpoint rate | "
        "Interruption recall | Incorrect backchannel rate | False self-trigger rate | "
        "p50 stop ms | p95 stop ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for detector in report.detectors:
        metrics = report.aggregate.get(detector, {})
        lines.append(
            f"| {detector} | {metrics.get('scenario_count', 0)} | "
            f"{metrics.get('passed', 0)} | {metrics.get('pass_rate', 0.0):.1%} | "
            f"{metrics.get('premature_endpoint_rate', 0.0):.1%} | "
            f"{metrics.get('valid_interruption_recall', 0.0):.1%} | "
            f"{metrics.get('incorrect_interruption_on_backchannels', 0.0):.1%} | "
            f"{metrics.get('false_self_trigger_rate', 0.0):.1%} | "
            f"{metrics.get('p50_stop_latency_ms', 0.0):.1f} | "
            f"{metrics.get('p95_stop_latency_ms', 0.0):.1f} |"
        )
    lines.extend([
        "", "## Scenario results", "",
        "| Detector | Scenario | Repetition | Result | Failures |",
        "|---|---|---:|---|---|",
    ])
    for result in report.results:
        failures = "; ".join(result.failures) if result.failures else "none"
        lines.append(
            f"| {result.detector} | {result.scenario} | {result.repetition} | "
            f"{'PASS' if result.passed else 'FAIL'} | {failures} |"
        )
    return "\n".join(lines) + "\n"


def save_report(report: SuiteReport, out_dir: str | Path) -> dict[str, Path]:
    """Write sanitized JSON and Markdown; return their paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "report.json"
    markdown_path = directory / "report.md"
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(format_markdown_report(report), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios", default=str(Path(__file__).with_name("scenarios.yaml")),
        help="YAML scenario timeline file",
    )
    parser.add_argument(
        "--detectors", nargs="+", default=["mock_baseline"],
        help="mock_baseline, silero, euphon_vad_r, or smart_turn",
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--out-dir", default="eval-results")
    args = parser.parse_args(argv)
    detector_names = [
        name for value in args.detectors for name in value.split(",") if name
    ]
    report = run_suite(
        args.scenarios, detectors=detector_names, repetitions=args.repetitions
    )
    paths = save_report(report, args.out_dir)
    print(format_markdown_report(report), end="")
    print(f"JSON: {paths['json']}")
    print(f"Markdown: {paths['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
