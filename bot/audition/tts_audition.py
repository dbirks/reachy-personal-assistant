"""Deterministic, blinded TTS audition with local WAV artifacts."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import random
import re
import struct
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx


AUDITION_PHRASES: list[dict] = [
    {"id": "greeting", "text": "Hey there! Good to see you — what are we getting into today?"},
    {"id": "casual_answer", "text": "Yeah, honestly I'd keep it simple first and see how it feels before overthinking the setup."},
    {"id": "empathetic", "text": "Oof, that sounds exhausting. Take a breather for a minute if you need to."},
    {"id": "question", "text": "Wait, did you want me to look that up in the background while we keep talking?"},
    {"id": "proper_names", "text": "I checked with Reachy Mini on Pipecat using Euphon and Nemotron in Indianapolis."},
    {"id": "humorous", "text": "My antennas are perked up, which is basically my version of leaning in with coffee."},
    {"id": "backchannel_mmhm", "text": "Mm-hm."},
    {"id": "backchannel_yeah", "text": "Yeah."},
]


@dataclass(frozen=True)
class CandidateSpec:
    id: str
    provider: Literal["openai_http", "kokoro_local", "mock"]
    model: str
    voice: str | None = None
    speed: float = 1.0
    label: str = ""


class AuditionManifest(dict):
    """JSON-compatible manifest that also permits attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


def _wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return output.getvalue()


def _read_wav(data: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(data), "rb") as wav:
        return wav.readframes(wav.getnframes()), wav.getframerate()


def _filename(blind_id: str, phrase_id: str) -> str:
    voice = re.sub(r"[^A-Za-z0-9_-]+", "_", blind_id).strip("_")
    phrase = re.sub(r"[^A-Za-z0-9_-]+", "_", phrase_id).strip("_")
    return f"{voice}_{phrase}.wav"


def _mock_pcm(candidate: CandidateSpec, text: str, sample_rate: int = 24000) -> bytes:
    """Make a short, deterministic tone without using a speech model."""
    seed = hashlib.sha256(f"{candidate.id}:{candidate.model}:{text}".encode()).digest()
    frequency = 220.0 + int.from_bytes(seed[:2], "big") % 500
    duration = min(1.5, max(0.25, len(text) * 0.025))
    count = int(sample_rate * duration)
    samples = bytearray()
    for index in range(count):
        envelope = min(1.0, index / 240.0, (count - index) / 240.0)
        value = int(9000 * envelope * math.sin(2 * math.pi * frequency * index / sample_rate))
        samples.extend(struct.pack("<h", value))
    return bytes(samples)


async def _mock_stream(candidate: CandidateSpec, text: str):
    pcm = _mock_pcm(candidate, text)
    chunk_size = 24000 // 50 * 2
    for offset in range(0, len(pcm), chunk_size):
        await asyncio.sleep(0)
        yield pcm[offset : offset + chunk_size], 24000


async def _http_stream(
    candidate: CandidateSpec,
    text: str,
    client: Any,
    base_url: str,
    api_key: str,
):
    payload: dict[str, Any] = {
        "model": candidate.model,
        "input": text,
        "response_format": "pcm",
    }
    if candidate.speed != 1.0:
        payload["speed"] = candidate.speed
    if candidate.voice:
        payload["voice"] = candidate.voice
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = f"{base_url.rstrip('/')}/audio/speech"
    if isinstance(client, httpx.Client):
        # A synchronous client is useful for offline callers.  Async clients
        # use the true streaming path below so cancellation can close early.
        response = await asyncio.to_thread(
            client.post, url, json=payload, headers=headers, timeout=60.0
        )
        try:
            if not 200 <= response.status_code < 300:
                raise RuntimeError(f"TTS request failed with HTTP {response.status_code}")
            data = response.content
            for offset in range(0, len(data), 4096):
                yield data[offset : offset + 4096], 24000
        finally:
            response.close()
        return
    async with client.stream(
        "POST", url, json=payload, headers=headers, timeout=60.0
    ) as response:
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"TTS request failed with HTTP {response.status_code}")
        async for chunk in response.aiter_bytes():
            if chunk:
                yield chunk, 24000


def _make_kokoro_service(candidate: CandidateSpec) -> Any:
    # Import lazily so mock and HTTP auditions do not load a speech model.
    from pipecat.services.kokoro.tts import KokoroTTSService, KokoroTTSSettings

    settings = KokoroTTSSettings(voice=candidate.voice, speed=candidate.speed)
    return KokoroTTSService(settings=settings)


async def _kokoro_stream(
    candidate: CandidateSpec, text: str, service: Any = None
):
    from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame

    owns_service = service is None
    service = service or _make_kokoro_service(candidate)
    try:
        async for frame in service.run_tts(text, "audition"):
            if isinstance(frame, ErrorFrame):
                raise RuntimeError("Local Kokoro TTS failed")
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                yield frame.audio, int(frame.sample_rate)
    finally:
        if owns_service:
            await service.cleanup()


async def _candidate_stream(
    candidate: CandidateSpec,
    text: str,
    client: Any,
    base_url: str,
    api_key: str,
    kokoro_service: Any = None,
):
    if candidate.provider == "mock":
        async for item in _mock_stream(candidate, text):
            yield item
    elif candidate.provider == "openai_http":
        async for item in _http_stream(candidate, text, client, base_url, api_key):
            yield item
    elif candidate.provider == "kokoro_local":
        async for item in _kokoro_stream(candidate, text, kokoro_service):
            yield item
    else:
        raise ValueError(f"Unsupported TTS provider: {candidate.provider}")


async def _consume_stream(stream: Any, *, cancel_after_first: bool) -> dict[str, Any]:
    """Consume a stream, optionally closing it immediately after chunk one."""
    started = time.perf_counter()
    chunks: list[bytes] = []
    sample_rate = 24000
    first_at: float | None = None
    iterator = stream.__aiter__()
    try:
        async for chunk, rate in iterator:
            now = time.perf_counter()
            if first_at is None:
                first_at = now
            sample_rate = int(rate)
            chunks.append(chunk)
            if cancel_after_first:
                break
    finally:
        await iterator.aclose()
        stopped = time.perf_counter()
    first_chunk_ms = (first_at - started) * 1000.0 if first_at is not None else 0.0
    return {
        "chunks": chunks,
        "sample_rate": sample_rate,
        "first_chunk_ms": first_chunk_ms,
        "total_ms": (stopped - started) * 1000.0,
        "cancel_stop_latency_ms": (
            (stopped - first_at) * 1000.0
            if cancel_after_first and first_at is not None
            else 0.0
        ),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _redact(value: Any, secret: str) -> Any:
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {key: _redact(item, secret) for key, item in value.items()}
    return value


def _sample_record(
    candidate: CandidateSpec,
    blind_id: str,
    phrase: dict,
    filename: str,
    cold: dict[str, Any],
    warm: dict[str, Any],
) -> tuple[dict[str, Any], bytes, int]:
    pcm = b"".join(warm["chunks"])
    sample_rate = int(warm["sample_rate"])
    if pcm.startswith(b"RIFF"):
        pcm, sample_rate = _read_wav(pcm)
    pcm = pcm[: len(pcm) - (len(pcm) % 2)]
    duration = len(pcm) / 2 / sample_rate if sample_rate else 0.0
    total_seconds = warm["total_ms"] / 1000.0
    record = {
        "phrase_id": phrase["id"],
        "text": phrase["text"],
        "candidate_id": candidate.id,
        "blind_id": blind_id,
        "blind_label": blind_id,
        "filename": filename,
        "url": f"/samples/{filename}",
        "ttfb_ms": warm["first_chunk_ms"],
        "warm_ttfb_ms": warm["first_chunk_ms"],
        "cold_ttfb_ms": cold["first_chunk_ms"],
        "ttfb_warm_ms": warm["first_chunk_ms"],
        "ttfb_cold_ms": cold["first_chunk_ms"],
        "first_chunk_ms": warm["first_chunk_ms"],
        "total_ms": warm["total_ms"],
        "audio_duration_s": duration,
        "duration_s": duration,
        "rtf": total_seconds / duration if duration else 0.0,
        "real_time_factor": total_seconds / duration if duration else 0.0,
        "sample_rate": sample_rate,
        "cancel_stop_latency_ms": cold["cancel_stop_latency_ms"],
        "cancellation_stop_latency_ms": cold["cancel_stop_latency_ms"],
        "cancel_latency_ms": cold["cancel_stop_latency_ms"],
        "stop_latency_ms": cold["cancel_stop_latency_ms"],
    }
    return record, _wav_bytes(pcm, sample_rate), sample_rate


async def _run_tts_audition(
    candidates: list[CandidateSpec],
    out_dir: Path,
    *,
    base_url: str | None,
    api_key: str,
    phrases: list[dict],
    blind_seed: int,
    http_client: Any,
) -> AuditionManifest:
    if not candidates:
        raise ValueError("At least one TTS candidate is required")
    if len({candidate.id for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate ids must be unique")
    blinded = list(candidates)
    random.Random(blind_seed).shuffle(blinded)
    blind_ids = {
        index: f"Voice {chr(ord('A') + index)}" if index < 26 else f"Voice {index + 1}"
        for index in range(len(blinded))
    }
    destination = out_dir / "samples"
    destination.mkdir(parents=True, exist_ok=True)
    endpoint = base_url or "http://localhost:8000/v1"
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=60.0)
    manifest_candidates: list[dict[str, Any]] = []
    flat_samples: list[dict[str, Any]] = []
    active_kokoro_service: Any = None
    try:
        for index, candidate in enumerate(blinded):
            active_kokoro_service = (
                _make_kokoro_service(candidate)
                if candidate.provider == "kokoro_local"
                else None
            )
            blind_id = blind_ids[index]
            candidate_samples: list[dict[str, Any]] = []
            for phrase in phrases:
                # The cold pass is deliberately cancelled after its first
                # chunk; the warm pass produces the artifact for listening.
                cold = await _consume_stream(
                    _candidate_stream(
                        candidate, phrase["text"], client, endpoint, api_key,
                        active_kokoro_service,
                    ),
                    cancel_after_first=True,
                )
                warm = await _consume_stream(
                    _candidate_stream(
                        candidate, phrase["text"], client, endpoint, api_key,
                        active_kokoro_service,
                    ),
                    cancel_after_first=False,
                )
                filename = _filename(blind_id, phrase["id"])
                record, wav, _ = _sample_record(
                    candidate, blind_id, phrase, filename, cold, warm
                )
                (destination / filename).write_bytes(wav)
                candidate_samples.append(record)
                flat_samples.append(record)
            metrics = {
                key: _mean([sample[key] for sample in candidate_samples])
                for key in (
                    "warm_ttfb_ms",
                    "cold_ttfb_ms",
                    "first_chunk_ms",
                    "total_ms",
                    "audio_duration_s",
                    "rtf",
                    "cancel_stop_latency_ms",
                )
            }
            metrics.update(
                {
                    "ttfb_warm_ms": metrics["warm_ttfb_ms"],
                    "ttfb_cold_ms": metrics["cold_ttfb_ms"],
                    "duration_s": metrics["audio_duration_s"],
                    "cancel_latency_ms": metrics["cancel_stop_latency_ms"],
                    "stop_latency_ms": metrics["cancel_stop_latency_ms"],
                }
            )
            manifest_candidates.append(
                {
                    "id": candidate.id,
                    "provider": candidate.provider,
                    "model": candidate.model,
                    "voice": candidate.voice,
                    "speed": candidate.speed,
                    "label": candidate.label or candidate.id,
                    "blind_id": blind_id,
                    "blind_label": blind_id,
                    "samples": candidate_samples,
                    "metrics": metrics,
                    **metrics,
                }
            )
            if active_kokoro_service is not None:
                await active_kokoro_service.cleanup()
                active_kokoro_service = None
    finally:
        if active_kokoro_service is not None:
            await active_kokoro_service.cleanup()
        if owns_client:
            await client.aclose()
    manifest = AuditionManifest(
        {
            "version": 1,
            "blind_seed": blind_seed,
            "phrases": list(phrases),
            "candidates": manifest_candidates,
            "samples": flat_samples,
        }
    )
    manifest = AuditionManifest(_redact(manifest, api_key))
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def run_tts_audition(
    candidates: list[CandidateSpec],
    out_dir: str | Path,
    *,
    base_url: str | None = None,
    api_key: str = "",
    phrases: list[dict] = AUDITION_PHRASES,
    blind_seed: int = 42,
    http_client: Any = None,
) -> AuditionManifest:
    """Generate blinded WAVs; inside an event loop, return an awaitable run."""
    pending = _run_tts_audition(
        list(candidates),
        Path(out_dir),
        base_url=base_url,
        api_key=api_key,
        phrases=list(phrases),
        blind_seed=blind_seed,
        http_client=http_client,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(pending)
    return pending  # type: ignore[return-value]


async def run_tts_audition_async(
    candidates: list[CandidateSpec],
    out_dir: str | Path,
    *,
    base_url: str | None = None,
    api_key: str = "",
    phrases: list[dict] = AUDITION_PHRASES,
    blind_seed: int = 42,
    http_client: Any = None,
) -> AuditionManifest:
    """Async counterpart for an already-running application event loop."""
    return await _run_tts_audition(
        list(candidates),
        Path(out_dir),
        base_url=base_url,
        api_key=api_key,
        phrases=list(phrases),
        blind_seed=blind_seed,
        http_client=http_client,
    )
