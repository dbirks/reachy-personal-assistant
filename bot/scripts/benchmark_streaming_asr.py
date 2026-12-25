#!/usr/bin/env python3
"""Reproducible CPU Moonshine streaming and OpenAI-HTTP ASR benchmark.

The input WAVs and all mixed variants stay out of the result files.  Endpoints
and credentials are read only from the environment (or --base-url); neither is
written to the JSON/Markdown reports.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import sys
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BOT_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(BOT_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from audition.asr_bakeoff import wer  # noqa: E402
from evals.dataset_builder import (  # noqa: E402
    SAMPLE_RATE,
    generate_noise_bed,
    mix_at_snr,
)

CONDITIONS = (
    ("clean", None, "quiet"),
    ("kids_home", 10.0, "kids_home"),
    ("conference_babble", 5.0, "conference_babble"),
)
REMOTE_MODELS = ("nemotron-3-5-asr-0-6b", "qwen3-asr-1-7b", "kitten-asr-medium")


@dataclass
class Clip:
    clip_id: str
    reference: str
    source: str
    clean_pcm: bytes
    duration_s: float


@dataclass
class Variant:
    clip: Clip
    condition: str
    snr_db: float | None
    pcm: bytes


def pcm_to_wav(pcm: bytes) -> bytes:
    """Wrap signed 16-bit mono PCM in a small in-memory WAV container."""
    import io

    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(SAMPLE_RATE)
        stream.writeframes(pcm)
    return output.getvalue()


def write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm_to_wav(pcm))


def read_wav_pcm(path: Path) -> bytes | None:
    """Read PCM16, downmix, and resample to the benchmark's 16 kHz rate."""
    try:
        with wave.open(str(path), "rb") as stream:
            channels = stream.getnchannels()
            rate = stream.getframerate()
            width = stream.getsampwidth()
            if channels < 1 or rate < 1 or width != 2:
                return None
            raw = stream.readframes(stream.getnframes())
        if not raw:
            return None
        values = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        values = values.reshape(-1, channels).mean(axis=1)
        if rate != SAMPLE_RATE and len(values) > 1:
            target = max(1, round(len(values) * SAMPLE_RATE / rate))
            values = np.interp(
                np.linspace(0, len(values) - 1, target),
                np.arange(len(values)), values,
            )
        return np.clip(np.rint(values), -32768, 32767).astype("<i2").tobytes()
    except (OSError, wave.Error, ValueError):
        return None


def synthetic_pcm(reference: str, duration_s: float = 3.5) -> bytes:
    """Deterministic speech-like fallback; never represented as a recording."""
    del reference  # The fallback is deliberately independent of transcript text.
    count = round(duration_s * SAMPLE_RATE)
    t = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(1729)
    envelope = (0.55 + 0.45 * np.sin(2 * np.pi * 2.7 * t) ** 2)
    tone = sum(np.sin(2 * np.pi * f * t + i) / (i + 1) for i, f in enumerate(
        (180.0, 360.0, 720.0, 1080.0, 1440.0)))
    values = 0.16 * envelope * tone + rng.normal(0, 0.002, count)
    return (np.clip(values, -1, 1) * 32767).astype("<i2").tobytes()


def load_clips(args: argparse.Namespace) -> list[Clip]:
    """Use manifest-referenced audition clips, or a labelled synthetic fallback."""
    manifest_path = args.manifest
    entries: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = [row for row in payload.get("samples", []) if isinstance(row, dict)]
        except (OSError, ValueError, TypeError):
            entries = []
    clips: list[Clip] = []
    seen: set[str] = set()
    for row in entries:
        filename = Path(str(row.get("filename", ""))).name
        reference = str(row.get("text", "")).strip()
        phrase = str(row.get("phrase_id", "")).strip()
        if not filename or not reference or not phrase or phrase in seen:
            continue
        path = args.samples_dir / filename
        pcm = read_wav_pcm(path) if path.is_file() else None
        if pcm is None:
            continue
        seen.add(phrase)
        clips.append(Clip(phrase, reference, filename, pcm, len(pcm) / 2 / SAMPLE_RATE))
        if len(clips) >= args.clip_count:
            break
    if len(clips) < args.clip_count:
        fallbacks = (
            "Benchmark sentence one for clean speech recognition.",
            "Benchmark sentence two for noisy speech recognition.",
            "Benchmark sentence three for streaming speech recognition.",
        )
        for index in range(args.clip_count - len(clips)):
            reference = fallbacks[index % len(fallbacks)]
            pcm = synthetic_pcm(reference)
            clips.append(Clip(f"synthetic_{index + 1}", reference, "synthetic", pcm,
                              len(pcm) / 2 / SAMPLE_RATE))
    return clips


def build_variants(clips: list[Clip], scratch_dir: Path) -> list[Variant]:
    """Create clean and deterministic SNR-mixed variants from dataset_builder."""
    variants: list[Variant] = []
    for clip in clips:
        for condition, snr_db, noise_kind in CONDITIONS:
            if snr_db is None:
                pcm = clip.clean_pcm
            else:
                noise = generate_noise_bed(
                    noise_kind, clip.duration_s, SAMPLE_RATE, seed=1729
                )
                pcm = mix_at_snr(clip.clean_pcm, noise, snr_db)
            variant = Variant(clip, condition, snr_db, pcm)
            variants.append(variant)
            if scratch_dir is not None:
                safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", clip.clip_id)
                write_wav(scratch_dir / f"{safe_id}__{condition}.wav", pcm)
    return variants


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def error_record(model: str, condition: str, exc: BaseException) -> dict[str, str]:
    # Do not serialize exception messages: HTTP libraries can echo URLs or headers.
    record = {"model": model, "condition": condition, "error_type": type(exc).__name__}
    status = getattr(exc, "status", None)
    if status is not None:
        record["http_status"] = str(status)
    return record


def transcript_text(transcript: Any) -> str:
    if transcript is None:
        return ""
    return " ".join(
        str(getattr(line, "text", "") or "") for line in getattr(transcript, "lines", [])
    ).strip()


def load_moonshine(label: str, args: argparse.Namespace) -> tuple[Any, str, bool]:
    """Load a streaming architecture, with an explicitly reported base fallback."""
    from moonshine_voice import Transcriber, get_model_for_language
    from moonshine_voice.moonshine_api import ModelArch

    normalized = label.lower().replace("_", "-")
    arch_names = {
        "tiny": ("TINY_STREAMING", "TINY"),
        "base": ("BASE_STREAMING", "BASE"),
        "tiny-streaming": ("TINY_STREAMING",),
        "base-streaming": ("BASE_STREAMING",),
        "small-streaming": ("SMALL_STREAMING",),
        "medium-streaming": ("MEDIUM_STREAMING",),
    }.get(normalized)
    if arch_names is None:
        raise ValueError(f"unsupported local model: {label}")
    fallback = False
    for index, arch_name in enumerate(arch_names):
        try:
            model_path, arch = get_model_for_language(
                "en", getattr(ModelArch, arch_name), cache_root=args.model_cache
            )
            transcriber = Transcriber(
                model_path, arch, update_interval=args.update_interval
            )
            return transcriber, arch.name, fallback or index > 0
        except ValueError:
            if index + 1 < len(arch_names):
                fallback = True
                continue
            raise
    raise ValueError(f"unable to load local model: {label}")


def run_local_clip(transcriber: Any, variant: Variant, args: argparse.Namespace) -> dict[str, Any]:
    """Feed 100 ms PCM blocks and measure native streaming events and stop()."""
    stream = transcriber.create_stream(update_interval=args.update_interval)
    first_partial: float | None = None
    latest_text = ""
    audio_started = time.perf_counter()

    def on_event(event: Any) -> None:
        nonlocal first_partial, latest_text
        line = getattr(event, "line", None)
        text = str(getattr(line, "text", "") or "").strip()
        if text:
            latest_text = text
            if first_partial is None:
                first_partial = time.perf_counter()

    stream.add_listener(on_event)
    try:
        stream.start()
        audio_started = time.perf_counter()
        samples = np.frombuffer(variant.pcm, dtype="<i2").astype(np.float32) / 32768.0
        block_size = round(SAMPLE_RATE * args.block_ms / 1000)
        for offset in range(0, len(samples), block_size):
            stream.add_audio(samples[offset:offset + block_size].tolist(), SAMPLE_RATE)
        stop_started = time.perf_counter()
        final_transcript = stream.stop()
        final_done = time.perf_counter()
        final_latency_ms = (final_done - stop_started) * 1000.0
        if final_transcript is None:
            final_transcript = stream.update_transcription()
            final_done = time.perf_counter()
            final_latency_ms = (final_done - stop_started) * 1000.0
        hypothesis = transcript_text(final_transcript) or latest_text
        total_ms = (final_done - audio_started) * 1000.0
        ttfp_ms = ((first_partial - audio_started) * 1000.0
                   if first_partial is not None else None)
        return {
            "clip_id": variant.clip.clip_id,
            "condition": variant.condition,
            "duration_s": variant.clip.duration_s,
            "ttfp_ms": ttfp_ms,
            "final_latency_ms": final_latency_ms,
            "rtf": total_ms / 1000.0 / variant.clip.duration_s,
            "wer": wer(variant.clip.reference, hypothesis),
        }
    finally:
        stream.close()


def benchmark_local_model(label: str, variants: list[Variant], args: argparse.Namespace,
                          errors: list[dict[str, str]]) -> list[dict[str, Any]]:
    transcriber: Any = None
    try:
        transcriber, architecture, fallback = load_moonshine(label, args)
        rows: list[dict[str, Any]] = []
        for variant in variants:
            try:
                row = run_local_clip(transcriber, variant, args)
                row.update({
                    "model": label, "backend": "moonshine_local",
                    "architecture": architecture, "fallback": fallback,
                })
                rows.append(row)
            except Exception as exc:  # Keep other conditions/models measurable.
                errors.append(error_record(label, variant.condition, exc))
        return rows
    except Exception as exc:
        errors.append(error_record(label, "load", exc))
        return []
    finally:
        if transcriber is not None:
            transcriber.close()


class RemoteHTTPError(RuntimeError):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


def benchmark_remote_model(model: str, variants: list[Variant], args: argparse.Namespace,
                           base_url: str, api_key: str, errors: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Send the identical Variant PCM to each remote model."""
    import httpx

    rows: list[dict[str, Any]] = []
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(timeout=args.timeout) as client:
        for variant in variants:
            try:
                started = time.perf_counter()
                response = client.post(
                    f"{base_url.rstrip('/')}/audio/transcriptions",
                    data={"model": model, "response_format": "json"},
                    files={"file": (f"{variant.clip.clip_id}__{variant.condition}.wav",
                                    pcm_to_wav(variant.pcm), "audio/wav")},
                    headers=headers,
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
                if not 200 <= response.status_code < 300:
                    raise RemoteHTTPError(response.status_code)
                try:
                    payload = response.json()
                except ValueError:
                    hypothesis = response.text
                else:
                    hypothesis = (payload.get("text", "") if isinstance(payload, dict)
                                  else payload if isinstance(payload, str) else "")
                hypothesis = str(hypothesis or "").strip()
                if api_key:
                    hypothesis = hypothesis.replace(api_key, "[redacted]")
                rows.append({
                    "clip_id": variant.clip.clip_id,
                    "condition": variant.condition,
                    "duration_s": variant.clip.duration_s,
                    "ttfp_ms": None,
                    "final_latency_ms": latency_ms,
                    "rtf": latency_ms / 1000.0 / variant.clip.duration_s,
                    "wer": wer(variant.clip.reference, hypothesis),
                    "model": model, "backend": "openai_http",
                    "architecture": model, "fallback": False,
                })
            except Exception as exc:
                errors.append(error_record(model, variant.condition, exc))
    return rows


def summarize(rows: list[dict[str, Any]], errors: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Aggregate measured per-clip rows without inventing missing values."""
    model_keys: list[tuple[str, str]] = []
    for row in rows:
        key = (row["model"], row["backend"])
        if key not in model_keys:
            model_keys.append(key)
    for error in errors:
        key = (error["model"], "openai_http" if error["model"] in REMOTE_MODELS else "moonshine_local")
        if key not in model_keys:
            model_keys.append(key)
    summaries: list[dict[str, Any]] = []
    for model, backend in model_keys:
        for condition, _, _ in CONDITIONS:
            selected = [row for row in rows if row["model"] == model
                        and row["backend"] == backend and row["condition"] == condition]
            has_error = any(error["model"] == model and error["condition"] == condition
                            for error in errors)
            if not selected and not has_error:
                continue
            ttfp = [row["ttfp_ms"] for row in selected if row["ttfp_ms"] is not None]
            final = [row["final_latency_ms"] for row in selected]
            rtf = [row["rtf"] for row in selected]
            scores = [row["wer"] for row in selected]
            summaries.append({
                "model": model, "backend": backend, "condition": condition,
                "samples": len(selected),
                "ttfp_ms": {"mean": mean(ttfp), "p50": percentile(ttfp, 0.50),
                            "p95": percentile(ttfp, 0.95)},
                "final_latency_ms": {"mean": mean(final), "p50": percentile(final, 0.50),
                                     "p95": percentile(final, 0.95)},
                "rtf": {"mean": mean(rtf)},
                "wer": {"mean": mean(scores)},
            })
    return summaries


def fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# M3 streaming ASR CPU benchmark (measured)",
        "",
        f"Generated {report['generated_at']} by `bot/scripts/benchmark_streaming_asr.py`.",
        "",
        "## Method",
        "",
        "- Local Moonshine uses native `Transcriber.create_stream`, `add_audio`, and "
        "`stop()` with 16 kHz mono PCM in 100 ms blocks.",
        "- Clean, kids_home (+10 dB), and conference_babble (+5 dB) variants are "
        "made with `bot/evals/dataset_builder.py`; the same PCM is sent to every backend.",
        "- Local TTFP is the first non-empty streaming event; final latency is the "
        "final `stop()` update. Remote TTFP is not applicable to one-shot HTTP.",
        "- Local RTF is elapsed streaming wall time / audio duration; remote RTF is "
        "HTTP round-trip time / audio duration. WER uses `bot/audition/asr_bakeoff.wer`.",
        "- Noise beds are deterministic synthetic audio, not recorded room noise. "
        "First-clip measurements can include model warm-up.",
        "",
        "## Environment",
        "",
        f"- CPU: {report['environment']['cpu']}",
        f"- Platform: {report['environment']['platform']}",
        f"- Python: {report['environment']['python']} ({report['environment']['logical_cpus']} logical CPUs)",
        "",
        "## Results",
        "",
        "Latency values are milliseconds; RTF and WER are fractions (WER 0.10 = 10%).",
        "",
        "| Backend | Model | Condition | Successful clips | TTFP p50 ms | Final/HTTP p50 ms | RTF mean | WER mean |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["summary"]:
        lines.append(
            f"| {row['backend']} | {row['model']} | {row['condition']} | {row['samples']} "
            f"| {fmt(row['ttfp_ms']['p50'])} | {fmt(row['final_latency_ms']['p50'])} "
            f"| {fmt(row['rtf']['mean'], 3)} | {fmt(row['wer']['mean'], 4)} |"
        )
    fallbacks = sorted({
        (row["model"], row["architecture"]) for row in report["measurements"]
        if row.get("fallback")
    })
    if fallbacks:
        lines.extend(["", "Architecture fallback notes:", ""])
        for model, architecture in fallbacks:
            lines.append(
                f"- `{model}` used `{architecture}` (fallback=true); native streaming "
                "methods were still exercised."
            )
    lines.extend(["", "Per-clip measurements are in the adjacent JSON file.", ""])
    if report["errors"]:
        lines.extend([
            "## Errors (no fabricated metrics)",
            "",
            "| Model | Condition | Error type | HTTP status |",
            "|---|---|---|---:|",
        ])
        for error in report["errors"]:
            lines.append(
                f"| {error['model']} | {error['condition']} | {error['error_type']} "
                f"| {error.get('http_status', 'n/a')} |"
            )
        lines.append("")
    lines.extend([
        "## Reproduce",
        "",
        "```bash",
        "PYTHONPATH=bot bot/.venv/bin/python bot/scripts/benchmark_streaming_asr.py "
        "--out-dir experiments/results",
        "```",
        "",
        "For remote models, set `OPENAI_BASE_URL` and `OPENAI_API_KEY` (or "
        "`LLMC_API_KEY`) in the environment; neither value is written to these reports.",
        "",
    ])
    return "\n".join(lines)


def make_report(args: argparse.Namespace, clips: list[Clip], rows: list[dict[str, Any]],
                errors: list[dict[str, str]], base_url: str | None) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "cpu": cpu_name(), "platform": platform.platform(),
            "python": sys.version.split()[0], "logical_cpus": os.cpu_count(),
        },
        "configuration": {
            "sample_rate_hz": SAMPLE_RATE, "block_ms": args.block_ms,
            "update_interval_s": args.update_interval,
            "conditions": [{"name": name, "snr_db": snr} for name, snr, _ in CONDITIONS],
            "clips": [{"id": clip.clip_id, "source": clip.source,
                       "duration_s": clip.duration_s} for clip in clips],
            "local_models": args.local_models.split(","),
            "local_models_requested": not args.no_local,
            "remote_models": args.remote_models.split(","),
            "remote_configured": bool(base_url),
        },
        "measurements": rows,
        "summary": summarize(rows, errors),
        "errors": errors,
    }


def write_report(report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m3_streaming_asr_cpu.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "m3_streaming_asr_cpu.md").write_text(
        render_markdown(report), encoding="utf-8"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiments/results")
    parser.add_argument("--samples-dir", type=Path,
                        default=REPO_ROOT / "audition_samples/samples")
    parser.add_argument("--manifest", type=Path,
                        default=REPO_ROOT / "audition_samples/manifest.json")
    parser.add_argument("--scratch-dir", type=Path,
                        default=Path(".cache/benchmark_streaming_asr"))
    parser.add_argument("--no-audio-cache", action="store_true",
                        help="Keep mixed WAVs in memory instead of the ignored scratch cache.")
    parser.add_argument("--clip-count", type=int, default=3)
    parser.add_argument("--local-models", default="tiny,base",
                        help="Comma-separated tiny/base/streaming architecture labels.")
    parser.add_argument("--remote-models", default=",".join(REMOTE_MODELS))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"),
                        help="OpenAI-compatible base URL; defaults to OPENAI_BASE_URL.")
    parser.add_argument("--model-cache", type=Path, default=None,
                        help="Optional Moonshine model cache directory.")
    parser.add_argument("--update-interval", type=float, default=0.1)
    parser.add_argument("--block-ms", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--no-local", action="store_true")
    parser.add_argument("--no-remote", action="store_true")
    args = parser.parse_args(argv)
    if args.clip_count < 1 or args.block_ms < 1 or args.update_interval <= 0:
        parser.error("clip-count and block-ms must be positive; update-interval must be > 0")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    clips = load_clips(args)
    scratch_dir = None if args.no_audio_cache else args.scratch_dir
    variants = build_variants(clips, scratch_dir)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    if not args.no_local:
        for label in (item.strip() for item in args.local_models.split(",")):
            if not label:
                continue
            model_rows = benchmark_local_model(label, variants, args, errors)
            rows.extend(model_rows)
            print(f"local {label}: {len(model_rows)} measured clips", file=sys.stderr)
    base_url = args.base_url
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLMC_API_KEY") or ""
    if base_url and not args.no_remote:
        for model in (item.strip() for item in args.remote_models.split(",")):
            if not model:
                continue
            try:
                model_rows = benchmark_remote_model(model, variants, args, base_url, api_key, errors)
                rows.extend(model_rows)
                print(f"remote {model}: {len(model_rows)} measured clips", file=sys.stderr)
            except Exception as exc:
                errors.append(error_record(model, "request", exc))
                print(f"remote {model}: request setup failed ({type(exc).__name__})", file=sys.stderr)
    report = make_report(args, clips, rows, errors, base_url)
    write_report(report, args.out_dir)
    print(f"reports written; {len(rows)} measured clips, {len(errors)} errors", file=sys.stderr)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
