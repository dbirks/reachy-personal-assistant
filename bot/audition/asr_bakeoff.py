"""Word/character metrics and an OpenAI-compatible ASR bake-off."""

from __future__ import annotations

import asyncio
import inspect
import statistics
import time
from collections.abc import Sequence
from typing import Any

import httpx


def _edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance, using one row rather than a full matrix."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left != right),
                )
            )
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    """Return word error rate after case and whitespace normalization.

    Deletions, insertions, and substitutions each count as one error.  An
    empty reference has zero error for an empty hypothesis and error 1
    otherwise, which keeps the result finite for silent clips.
    """
    ref = reference.casefold().split()
    hyp = hypothesis.casefold().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def char_accuracy(reference: str, hypothesis: str) -> float:
    """Return character accuracy in the inclusive range 0..1."""
    ref = reference.strip().casefold()
    hyp = hypothesis.strip().casefold()
    if not ref:
        return 1.0 if not hyp else 0.0
    accuracy = 1.0 - _edit_distance(ref, hyp) / len(ref)
    return max(0.0, min(1.0, accuracy))


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


async def _post(client: Any, *args: Any, **kwargs: Any) -> Any:
    result = client.post(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


async def _run_bakeoff(
    samples: list[tuple[str, bytes]],
    models: Sequence[str],
    base_url: str,
    api_key: str,
    client: Any,
) -> dict[str, Any]:
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=60.0)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    results: dict[str, dict[str, Any]] = {}
    try:
        for model in models:
            rows: list[dict[str, Any]] = []
            for index, (reference, audio) in enumerate(samples):
                started = time.perf_counter()
                response = await _post(
                    client,
                    f"{base_url.rstrip('/')}/audio/transcriptions",
                    data={"model": model, "response_format": "json"},
                    files={"file": (f"sample-{index}.wav", audio, "audio/wav")},
                    headers=headers,
                )
                latency = (time.perf_counter() - started) * 1000.0
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(
                        f"ASR request failed with HTTP {response.status_code}"
                    )
                try:
                    payload = response.json()
                except ValueError:
                    hypothesis = response.text
                else:
                    hypothesis = (
                        payload.get("text", "")
                        if isinstance(payload, dict)
                        else payload if isinstance(payload, str) else ""
                    )
                hypothesis = str(hypothesis or "").strip()
                if api_key:
                    hypothesis = hypothesis.replace(api_key, "[redacted]")
                rows.append(
                    {
                        "sample_index": index,
                        "reference": reference,
                        "hypothesis": hypothesis,
                        "latency_ms": latency,
                        "wer": wer(reference, hypothesis),
                        "char_accuracy": char_accuracy(reference, hypothesis),
                    }
                )
            latencies = [row["latency_ms"] for row in rows]
            results[model] = {
                "model": model,
                "samples": rows,
                "latencies_ms": latencies,
                "latency_ms": {
                    "p50": _percentile(latencies, 0.50),
                    "p95": _percentile(latencies, 0.95),
                    "mean": statistics.fmean(latencies) if latencies else 0.0,
                },
                "p50_ms": _percentile(latencies, 0.50),
                "p95_ms": _percentile(latencies, 0.95),
                "mean_latency_ms": statistics.fmean(latencies) if latencies else 0.0,
                "latency_p50_ms": _percentile(latencies, 0.50),
                "latency_p95_ms": _percentile(latencies, 0.95),
                "latency_mean_ms": statistics.fmean(latencies) if latencies else 0.0,
                "wer_mean": statistics.fmean(row["wer"] for row in rows) if rows else 0.0,
                "wer": statistics.fmean(row["wer"] for row in rows) if rows else 0.0,
                "char_accuracy_mean": statistics.fmean(
                    row["char_accuracy"] for row in rows
                )
                if rows
                else 0.0,
                "char_accuracy": statistics.fmean(
                    row["char_accuracy"] for row in rows
                )
                if rows
                else 0.0,
            }
    finally:
        if owns_client:
            await client.aclose()

    table = [
        "| Model | p50 ms | p95 ms | Mean ms | WER mean | Char accuracy mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, result in results.items():
        latency = result["latency_ms"]
        table.append(
            f"| {model} | {latency['p50']:.2f} | {latency['p95']:.2f} | "
            f"{latency['mean']:.2f} | {result['wer_mean']:.4f} | "
            f"{result['char_accuracy_mean']:.4f} |"
        )
    markdown = "\n".join(table)
    return {
        "models": results,
        "results": list(results.values()),
        "markdown": markdown,
        "markdown_table": markdown,
        "table": markdown,
    }


def run_asr_bakeoff(
    samples: list[tuple[str, bytes]],
    models: Sequence[str],
    *,
    base_url: str,
    api_key: str,
    http_client: Any = None,
) -> dict[str, Any]:
    """Run all models; inside an event loop, return an awaitable run."""
    pending = _run_bakeoff(samples, models, base_url, api_key, http_client)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(pending)
    return pending  # type: ignore[return-value]


async def run_asr_bakeoff_async(
    samples: list[tuple[str, bytes]],
    models: Sequence[str],
    *,
    base_url: str,
    api_key: str,
    http_client: Any = None,
) -> dict[str, Any]:
    """Async counterpart for applications already running an event loop."""
    return await _run_bakeoff(samples, models, base_url, api_key, http_client)
