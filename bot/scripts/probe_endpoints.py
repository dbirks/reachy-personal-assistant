#!/usr/bin/env python3
"""Probe an OpenAI-compatible voice endpoint using only the standard library.

No credentials are printed or persisted.  The probe is deliberately conservative:
it never touches robot hardware and all generated audio stays outside the repo.
Endpoints, models, and API keys are configured only through CLI flags or
environment variables; no private hostnames or paths are hardcoded.
"""
from __future__ import annotations

import argparse
import base64
import difflib
import io
import http.client
import json
import os
import re
import struct
import time
import uuid
import wave
from pathlib import Path
from urllib import error, request
from urllib.parse import quote, urlsplit

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
# Keep generated artifacts out of the repo: default to a generic scratch folder
# under the current working directory, never a hardcoded personal absolute path.
DEFAULT_SCRATCH = Path.cwd() / "probe_output"
SPOKEN_TEXT = "Hello! I'm Reachy, ready to chat whenever you are."
REDACTED = "[REDACTED]"
SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|authorization|token|secret|password|credential)", re.I
)
USAGE_TOKEN_KEY = re.compile(
    r"^(completion|prompt|total|output|reasoning)_tokens$", re.I
)
LLM_VARIANTS = (
    {
        "label": "qwen4-thinking-off",
        "model": "qwen4-35b-a3b",
        "extra": {
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none",
        },
    },
    {
        "label": "mistral-reasoning-low",
        "model": "mistral-5-nano-95b-a7b",
        "extra": {"reasoning_effort": "low"},
    },
)
TTS_MODELS = ("phonon-31m", "kokoro-82m")
ASR_MODELS = (
    "nemotron-3-5-asr-0-6b",
    "qwen3-asr-1-7b",
    "kitten-asr-medium",
)


def redact_secrets(value, secrets=()):
    """Recursively redact sensitive fields and known credential strings."""
    if isinstance(value, dict):
        clean = {}
        for key, item in value.items():
            key_text = str(key)
            if SENSITIVE_KEY.search(key_text) and not USAGE_TOKEN_KEY.fullmatch(key_text):
                clean[key] = REDACTED
            else:
                clean[key] = redact_secrets(item, secrets)
        return clean
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(str(secret), REDACTED)
        return value
    return value


# A short alias is useful to callers and keeps the redaction API obvious.
redact = redact_secrets


def wav_data_info(data):
    """Find the RIFF data chunk without trusting a streaming 0xffffffff size."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    offset = 12
    while offset + 8 <= len(data):
        kind = data[offset:offset + 4]
        size = struct.unpack_from("<I", data, offset + 4)[0]
        offset += 8
        available = max(0, len(data) - offset)
        if kind == b"data":
            return {"declared_bytes": size, "available_bytes": available}
        if size == 0xFFFFFFFF:
            break
        offset += size + (size & 1)
    return None


def parse_wav_header(data):
    """Return WAV format facts and flag placeholder/truncated stream headers."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            facts = {
                "sample_rate": rate, "channels": channels, "sampwidth": width,
                "bits_per_sample": width * 8, "frames": frames,
                "compression": wav.getcomptype(),
            }
        info = wav_data_info(data)
        estimated = None
        if info and channels and width:
            estimated = info["available_bytes"] // (channels * width)
        valid = bool(
            info and frames != 0xFFFFFFFF
            and info["declared_bytes"] != 0xFFFFFFFF
            and (estimated is None or frames == estimated)
        )
        facts.update({
            "valid": valid, "estimated_frames": estimated,
            "declared_data_bytes": info["declared_bytes"] if info else None,
            "available_data_bytes": info["available_bytes"] if info else None,
        })
        duration_frames = frames if valid else estimated
        facts["duration_seconds"] = duration_frames / rate if rate and duration_frames is not None else None
        return facts
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"invalid WAV data: {exc}") from exc


def valid_wav(data):
    try:
        return parse_wav_header(data).get("valid", False)
    except ValueError:
        return False


def parse_sse_delta(payload):
    """Normalize one SSE JSON delta; return None for [DONE].

    Content, reasoning_content, and tool_calls remain separate so reasoning
    tokens cannot be mistaken for user-visible assistant content.
    """
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("data:"):
            text = text[5:].lstrip()
        if text == "[DONE]" or not text:
            return None
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("SSE delta must be a JSON object")
    choices = payload.get("choices") or []
    delta = choices[0].get("delta", {}) if choices else {}
    if not isinstance(delta, dict):
        raise ValueError("SSE choice delta must be an object")
    result = {}
    for key in ("role", "content", "reasoning_content", "tool_calls", "finish_reason"):
        if key in delta:
            result[key] = delta[key]
    if not choices and "finish_reason" in payload:
        result["finish_reason"] = payload["finish_reason"]
    if "usage" in payload:
        result["usage"] = payload["usage"]
    return result


def iter_sse_data(lines):
    """Yield complete SSE data payloads from an iterable of text lines."""
    data_lines = []
    for raw_line in lines:
        if isinstance(raw_line, bytes):
            raw_line = raw_line.decode("utf-8", "replace")
        line = raw_line.rstrip("\r\n")
        if not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        yield "\n".join(data_lines)


def build_multipart(fields, files):
    """Build an OpenAI-style multipart body.

    fields maps names to scalar values. files maps field names to
    (filename, content_type, bytes) tuples. Returns (body, content_type).
    """
    boundary = "----reachy-probe-" + uuid.uuid4().hex
    chunks = []
    for name, value in fields.items():
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
            str(value).encode(),
            b"\r\n",
        ])
    for name, (filename, content_type, content) in files.items():
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            content,
            b"\r\n",
        ])
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def endpoint_url(base_url, path):
    return base_url.rstrip("/") + "/" + path.lstrip("/")


def auth_headers(api_key, content_type=None):
    headers = {"Authorization": "Bearer " + api_key, "Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def response_body(response, limit=2000):
    try:
        body = response.read(limit)
    except Exception:
        return ""
    return body.decode("utf-8", "replace")[:limit]


def http_probe(base_url, api_key, method, path, timeout=30):
    """Small non-streaming probe used for discovery and error reporting."""
    started = time.perf_counter()
    req = request.Request(
        endpoint_url(base_url, path), method=method,
        headers=auth_headers(api_key),
    )
    result = {"method": method, "path": path}
    try:
        with request.urlopen(req, timeout=timeout) as response:
            result.update({
                "status": response.status,
                "content_type": response.headers.get("Content-Type"),
                "allow": response.headers.get("Allow"),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "body": response_body(response),
            })
    except error.HTTPError as exc:
        result.update({
            "status": exc.code,
            "content_type": exc.headers.get("Content-Type") if exc.headers else None,
            "allow": exc.headers.get("Allow") if exc.headers else None,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "body": response_body(exc),
        })
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}"})
    return result


def probe_llm_stream(
    base_url, api_key, variant, trial, timeout=120, tool_test=False, model_override=None
):
    """Measure one streaming chat request and normalize its SSE deltas."""
    if tool_test:
        messages = [{
            "role": "user",
            "content": "Call get_weather for Paris. Return only the tool call.",
        }]
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]
    else:
        messages = [{"role": "user", "content": "Reply with exactly: Reachy probe ready."}]
        tools = None
    actual_model = model_override or variant["model"]
    payload = {
        "model": actual_model, "messages": messages, "stream": True,
        "temperature": 0,
    }
    # OpenAI SDK extra_body values are merged into the top-level JSON body.
    payload.update(variant["extra"])
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    started = time.perf_counter()
    req = request.Request(
        endpoint_url(base_url, "chat/completions"),
        data=json.dumps(payload).encode(), method="POST",
        headers=auth_headers(api_key, "application/json"),
    )
    result = {
        "label": variant["label"] + (f" [{actual_model}]" if actual_model != variant["model"] else ""),
        "model": actual_model, "requested_model": variant["model"], "trial": trial,
        "tool_test": tool_test, "extra_body": variant["extra"],
    }
    content = []
    reasoning = []
    tool_calls = []
    usage = None
    content_chunks = reasoning_chunks = event_chunks = 0
    first_event_ms = first_content_ms = None
    try:
        with request.urlopen(req, timeout=timeout) as response:
            result["status"] = response.status
            result["ttfb_ms"] = round((time.perf_counter() - started) * 1000, 1)
            for data in iter_sse_data(response):
                if data.strip() == "[DONE]":
                    continue
                try:
                    delta = parse_sse_delta(data)
                except (ValueError, json.JSONDecodeError) as exc:
                    result.setdefault("parse_errors", []).append(str(exc))
                    continue
                if not delta:
                    continue
                if delta.get("usage"):
                    usage = delta["usage"]
                event_chunks += 1
                elapsed = (time.perf_counter() - started) * 1000
                if first_event_ms is None:
                    first_event_ms = round(elapsed, 1)
                if delta.get("content"):
                    content.append(delta["content"])
                    content_chunks += 1
                    if first_content_ms is None:
                        first_content_ms = round(elapsed, 1)
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                    reasoning_chunks += 1
                if delta.get("tool_calls"):
                    tool_calls.append(delta["tool_calls"])
                if delta.get("finish_reason"):
                    result["finish_reason"] = delta["finish_reason"]
            result["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    except error.HTTPError as exc:
        result.update({"status": exc.code, "error": response_body(exc, 1000)})
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    joined_content = "".join(content)
    joined_reasoning = "".join(reasoning)
    decode_start_ms = first_event_ms if first_event_ms is not None else first_content_ms
    total_ms = result.get("total_ms")
    decode_seconds = (
        (total_ms - decode_start_ms) / 1000
        if total_ms is not None and decode_start_ms is not None and total_ms > decode_start_ms
        else None
    )
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    decode_tok_s = (
        round(completion_tokens / decode_seconds, 2)
        if completion_tokens is not None and decode_seconds else None
    )
    result.update({
        "first_event_ms": first_event_ms,
        "ttft_ms": first_content_ms if first_content_ms is not None else first_event_ms,
        "output_chars": len(joined_content),
        "output_chunks": content_chunks,
        "event_chunks": event_chunks,
        "output_tokens": completion_tokens,
        "decode_tok_s": decode_tok_s,
        "decode_chars_s": round(len(joined_content) / decode_seconds, 2) if decode_seconds else None,
        "decode_chunks_s": round(event_chunks / decode_seconds, 2) if decode_seconds else None,
        "reasoning_chars": len(joined_reasoning),
        "reasoning_chunks": reasoning_chunks,
        "reasoning_content_appeared": bool(reasoning),
        "reasoning_leaked_to_content": bool(
            joined_reasoning and joined_reasoning in joined_content
        ),
        "content_preview": joined_content[:300],
        "reasoning_preview": joined_reasoning[:300],
        "tool_call_chunks": len(tool_calls),
        "tool_calls": tool_calls,
    })
    return result


def probe_llm_with_retries(base_url, api_key, variant, trial, timeout=120, tool_test=False):
    """Try routing aliases after model_not_found, retaining every attempt."""
    models = (variant["model"],) + tuple(variant.get("fallback_models", ()))
    history = []
    result = None
    for model in models:
        result = probe_llm_stream(
            base_url, api_key, variant, trial, timeout=timeout,
            tool_test=tool_test, model_override=model,
        )
        history.append({
            "attempt": len(history) + 1, "model": model,
            "status": result.get("status"), "error": result.get("error"),
        })
        if result.get("status") == 200 or "model_not_found" not in result.get("error", ""):
            break
    result["retry_count"] = max(0, len(history) - 1)
    result["retry_history"] = history
    return result


def probe_llm(base_url, api_key, timeout=120, variants=None):
    results = []
    for variant in (variants if variants is not None else LLM_VARIANTS):
        for trial in range(1, 4):
            results.append(probe_llm_with_retries(
                base_url, api_key, variant, trial, timeout=timeout
            ))
        results.append(probe_llm_with_retries(
            base_url, api_key, variant, 1, timeout=timeout, tool_test=True
        ))
    return results


def probe_tts_format(base_url, api_key, model, response_format, timeout=120, abort=False):
    """Measure TTS headers/chunks and optionally close after the first chunk."""
    payload = {
        "model": model, "input": SPOKEN_TEXT, "response_format": response_format,
    }
    started = time.perf_counter()
    req = request.Request(
        endpoint_url(base_url, "audio/speech"),
        data=json.dumps(payload).encode(), method="POST",
        headers=auth_headers(api_key, "application/json"),
    )
    result = {
        "model": model, "response_format": response_format,
        "voice": "default (omitted)", "abort_test": abort,
    }
    audio = bytearray()
    chunk_count = 0
    first_chunk_ms = last_chunk_ms = None
    try:
        with request.urlopen(req, timeout=timeout) as response:
            result["status"] = response.status
            result["content_type"] = response.headers.get("Content-Type")
            result["ttfb_ms"] = round((time.perf_counter() - started) * 1000, 1)
            while True:
                chunk = response.read(16384)
                if not chunk:
                    break
                chunk_count += 1
                audio.extend(chunk)
                elapsed = round((time.perf_counter() - started) * 1000, 1)
                if first_chunk_ms is None:
                    first_chunk_ms = elapsed
                last_chunk_ms = elapsed
                if abort:
                    result.update({
                        "aborted": True,
                        "cancellation": "closed_response_after_first_chunk",
                        "bytes_before_abort": len(audio),
                        "total_ms": elapsed,
                    })
                    break
            if not abort:
                result["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    except error.HTTPError as exc:
        result.update({
            "status": exc.code, "error": response_body(exc, 1000),
            "ttfb_ms": round((time.perf_counter() - started) * 1000, 1),
        })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result.update({
        "first_chunk_ms": first_chunk_ms,
        "time_to_last_chunk_ms": last_chunk_ms,
        "chunk_count": chunk_count,
        "total_bytes": len(audio),
    })
    if audio[:4] == b"RIFF":
        try:
            result["wav_header"] = parse_wav_header(bytes(audio))
        except ValueError as exc:
            result["wav_header_error"] = str(exc)
    elif response_format == "wav" and not abort:
        result["wav_header_error"] = "response did not contain a RIFF/WAVE header"
    return result, bytes(audio)


def probe_tts(base_url, api_key, timeout=120):
    results = []
    wav_bytes = None
    for model in TTS_MODELS:
        for response_format in ("pcm", "wav", "mp3"):
            result, audio = probe_tts_format(
                base_url, api_key, model, response_format, timeout=timeout
            )
            results.append(result)
            if wav_bytes is None and response_format == "wav" and valid_wav(audio):
                wav_bytes = audio
        # PCM is usually streamed; closing after one chunk tests cancellation.
        result, _ = probe_tts_format(
            base_url, api_key, model, "pcm", timeout=timeout, abort=True
        )
        results.append(result)
    return results, wav_bytes


def normalized_text(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def probe_asr(base_url, api_key, model, wav_bytes, timeout=120):
    """Send one WAV as multipart form data and measure round-trip latency."""
    body, content_type = build_multipart(
        {"model": model, "response_format": "json"},
        {"file": ("reachy_probe.wav", "audio/wav", wav_bytes)},
    )
    started = time.perf_counter()
    req = request.Request(
        endpoint_url(base_url, "audio/transcriptions"), data=body, method="POST",
        headers=auth_headers(api_key, content_type),
    )
    result = {"model": model, "latency_ms": None, "transcript": ""}
    raw = b""
    try:
        with request.urlopen(req, timeout=timeout) as response:
            result["status"] = response.status
            result["content_type"] = response.headers.get("Content-Type")
            raw = response.read(1000000)
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    except error.HTTPError as exc:
        raw = exc.read(1000000)
        result.update({
            "status": exc.code,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": raw.decode("utf-8", "replace")[:1000],
        })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    text = raw.decode("utf-8", "replace")
    transcript = ""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            transcript = str(parsed.get("text", ""))
            result["response"] = redact_secrets(parsed)
        else:
            transcript = text.strip()
    except json.JSONDecodeError:
        transcript = text.strip()
    result["transcript"] = transcript
    result["exact_match"] = normalized_text(transcript) == normalized_text(SPOKEN_TEXT)
    result["accuracy_percent"] = round(
        100 * difflib.SequenceMatcher(
            None, normalized_text(SPOKEN_TEXT), normalized_text(transcript)
        ).ratio(), 2
    )
    return result


def probe_asr_all(base_url, api_key, wav_bytes, timeout=120):
    return [probe_asr(base_url, api_key, model, wav_bytes, timeout) for model in ASR_MODELS]


def probe_voice_catalog(base_url, api_key, model, timeout=30):
    """Ask for an invalid voice; the API error advertises its voice catalog."""
    payload = {
        "model": model, "input": "Hi", "response_format": "pcm",
        "voice": "__probe_invalid_voice__",
    }
    started = time.perf_counter()
    req = request.Request(
        endpoint_url(base_url, "audio/speech"), data=json.dumps(payload).encode(),
        method="POST", headers=auth_headers(api_key, "application/json"),
    )
    result = {"model": model, "voices": [], "default_voice": None}
    try:
        with request.urlopen(req, timeout=timeout) as response:
            result["status"] = response.status
            response.read(64)
            result["default_voice"] = "server default (voice omitted)"
    except error.HTTPError as exc:
        body = exc.read(2000).decode("utf-8", "replace")
        result.update({"status": exc.code, "error": body[:1000]})
        message = body
        try:
            parsed = json.loads(body)
            message = parsed.get("error", {}).get("message", body)
        except (json.JSONDecodeError, AttributeError):
            pass
        match = re.search(r"this server has (.*)", message, re.I)
        if match:
            catalog = match.group(1).split(";", 1)[0]
            result["voices"] = [v.strip() for v in catalog.split(",") if v.strip()]
            result["catalog_advertised"] = True
            if "default" in result["voices"]:
                result["default_voice"] = "default"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result


def probe_realtime_handshake(base_url, api_key, model="amphionlive-voicecontrol-9b", timeout=30):
    """Check the realtime WebSocket upgrade without sending any audio."""
    url = endpoint_url(base_url, "realtime") + "?model=" + quote(model, safe="/")
    parts = urlsplit(url)
    connection_class = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = connection_class(parts.hostname, parts.port, timeout=timeout)
    started = time.perf_counter()
    result = {"path": "realtime", "model": model, "audio_sent": False}
    try:
        conn.request("GET", parts.path + "?" + parts.query, headers={
            "Authorization": "Bearer " + api_key,
            "Upgrade": "websocket", "Connection": "Upgrade",
            "Sec-WebSocket-Key": base64.b64encode(os.urandom(16)).decode(),
            "Sec-WebSocket-Version": "13",
        })
        response = conn.getresponse()
        result.update({
            "status": response.status,
            "websocket_upgrade": response.status == 101,
            "upgrade_header": response.getheader("Upgrade"),
            "websocket_accept_present": bool(response.getheader("Sec-WebSocket-Accept")),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        })
        if response.status != 101:
            result["body"] = response.read(1000).decode("utf-8", "replace")
    except Exception as exc:
        result.update({
            "error": f"{type(exc).__name__}: {exc}",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        })
    finally:
        conn.close()
    return result


def probe_discovery(base_url, api_key, timeout=30):
    probes = [("GET", "models"), ("OPTIONS", "audio/speech")]
    for path in ("realtime", "audio/transcriptions?stream=true"):
        probes.extend([("GET", path), ("OPTIONS", path)])
    return [http_probe(base_url, api_key, method, path, timeout) for method, path in probes]


def md(value, limit=500):
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")[:limit]


def make_report(results):
    """Create a human-readable, credential-free Markdown report."""
    lines = [
        "# Endpoint probe", "",
        f"Base URL: `{results.get('base_url', '')}`", "",
        "All timings are milliseconds measured with `time.perf_counter()`.", "",
        "## LLM streaming", "",
        "| Variant | Trial | Tool test | Status | Retries | TTFT | Total | Tok/s | Chars | Chunks | Reasoning | Leaked |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for item in results.get("llm", []):
        lines.append(
            f"| {md(item.get('label'))} | {item.get('trial')} | "
            f"{'yes' if item.get('tool_test') else 'no'} | {item.get('status', 'ERR')} | "
            f"{item.get('retry_count', 0)} | {item.get('ttft_ms')} | {item.get('total_ms')} | "
            f"{item.get('decode_tok_s')} | {item.get('output_chars')} | "
            f"{item.get('output_chunks')} | {item.get('reasoning_content_appeared')} | "
            f"{item.get('reasoning_leaked_to_content')} |"
        )
    if any(item.get("requested_model") != item.get("model") for item in results.get("llm", [])):
        lines.extend([
            "", "Note: the unqualified qwen4 alias returned `model_not_found`; "
            "owner-qualified aliases of the same requested model were tried and are "
            "shown in the variant labels and `retry_history`.",
        ])
    lines.extend([
        "", "### Tool-call deltas", "",
        "| Variant | Status | Tool chunks | Tool calls | Error |",
        "|---|---:|---:|---|---|",
    ])
    for item in results.get("llm", []):
        if item.get("tool_test"):
            lines.append(
                f"| {md(item.get('label'))} | {item.get('status', 'ERR')} | "
                f"{item.get('tool_call_chunks')} | {md(item.get('tool_calls'))} | "
                f"{md(item.get('error', ''))} |"
            )
    lines.extend([
        "", "## TTS audio", "",
        "| Model | Format | Abort | Status | Content-Type | TTFB | 1st chunk | Last chunk | Total | Chunks | Bytes | WAV |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for item in results.get("tts", []):
        header = item.get("wav_header") or item.get("wav_header_error") or ""
        lines.append(
            f"| {md(item.get('model'))} | {item.get('response_format')} | "
            f"{'yes (' + str(item.get('bytes_before_abort')) + ' bytes)' if item.get('abort_test') else 'no'} | "
            f"{item.get('status', 'ERR')} | "
            f"{md(item.get('content_type'))} | {item.get('ttfb_ms')} | "
            f"{item.get('first_chunk_ms')} | {item.get('time_to_last_chunk_ms')} | "
            f"{item.get('total_ms')} | {item.get('chunk_count')} | {item.get('total_bytes')} | "
            f"{md(header)} |"
        )
    if any(item.get("chunk_count", 0) > 1 for item in results.get("tts", [])):
        lines.extend(["", "Multiple audio chunks arrived after HTTP headers; TTFB, first-chunk, and EOF timings are therefore distinct (not a single buffered response)."])
    lines.extend([
        "", "## ASR transcription", "",
        "| Model | Status | Round-trip | Accuracy | Exact | Transcript | Error |",
        "|---|---:|---:|---:|---|---|---|",
    ])
    for item in results.get("asr", []):
        lines.append(
            f"| {md(item.get('model'))} | {item.get('status', 'ERR')} | "
            f"{item.get('latency_ms')} | {item.get('accuracy_percent')} | "
            f"{item.get('exact_match')} | {md(item.get('transcript'))} | "
            f"{md(item.get('error', ''))} |"
        )
    lines.extend([
        "", "## TTS voice catalog", "",
        "| Model | Status | Default | Advertised voices |",
        "|---|---:|---|---|",
    ])
    for item in results.get("tts_voices", []):
        lines.append(
            f"| {md(item.get('model'))} | {item.get('status', 'ERR')} | "
            f"{md(item.get('default_voice'))} | {md(', '.join(item.get('voices', [])), 2000)} |"
        )
    lines.extend([
        "", "## Realtime WebSocket", "",
        "| Path | Model | Status | Upgrade | Accept header | Latency | Error |",
        "|---|---|---:|---|---|---:|---|",
    ])
    for item in results.get("realtime_ws", []):
        lines.append(
            f"| {md(item.get('path'))} | {md(item.get('model'))} | "
            f"{item.get('status', 'ERR')} | {item.get('websocket_upgrade')} | "
            f"{item.get('websocket_accept_present')} | {item.get('latency_ms')} | "
            f"{md(item.get('error', item.get('body', '')))} |"
        )
    lines.extend([
        "", "## Endpoint discovery", "",
        "| Method | Path | Status | Latency | Content-Type | Allow | Response preview |",
        "|---|---|---:|---:|---|---|---|",
    ])
    for item in results.get("discovery", []):
        lines.append(
            f"| {item.get('method')} | {md(item.get('path'))} | {item.get('status', 'ERR')} | "
            f"{item.get('latency_ms')} | {md(item.get('content_type'))} | "
            f"{md(item.get('allow'))} | {md(item.get('body', item.get('error', '')))} |"
        )
    lines.extend([
        "", "## Pipecat adapter conventions", "",
        "- **Chat:** `POST {base_url}/chat/completions` with JSON `model`, `messages`, "
        "`stream: true`; send the SDK `extra_body` mapping merged at the top level. "
        "Read SSE `data:` events until `[DONE]`; keep `choices[0].delta.content`, "
        "`reasoning_content`, and `tool_calls` separate; final SSE `usage.completion_tokens` "
        "is used for decode tok/s when supplied.", 
        "- **TTS:** `POST {base_url}/audio/speech` with JSON `model`, `input`, and "
        "`response_format` (`pcm`, `wav`, or `mp3`); voice was omitted to exercise the server "
        "default; an invalid-voice error advertises the catalog. `pcm` is raw audio, "
        "while a RIFF response must be parsed with `wave`; reject placeholder 0xffffffff "
        "stream headers before using a WAV for ASR. Measure headers, first non-empty read, "
        "and EOF separately; closing the response "
        "after the first chunk is the cancellation test.", 
        "- **ASR:** `POST {base_url}/audio/transcriptions` with multipart fields `model` "
        "and `file` (WAV, `audio/wav`). The discovery rows above show whether GET/OPTIONS "
        "expose a realtime/streaming route; the realtime row records an actual upgrade "
        "handshake (no audio was sent). Tool-call arguments may arrive in fragments and "
        "must be accumulated by tool-call index before JSON parsing.", 
        "- **Safety:** credentials come only from the environment and are redacted from "
        "JSON, reports, and console output. Generated WAV files stay in the scratch dir.", 
    ])
    return lines


def write_outputs(results, api_key, out_json=None, output_dir=None):
    """Write sanitized JSON (when requested) and the scratch Markdown report."""
    if output_dir is None:
        output_dir = Path(out_json).parent if out_json else DEFAULT_SCRATCH
    output_dir.mkdir(parents=True, exist_ok=True)
    safe = redact_secrets(results, [api_key])
    if out_json:
        Path(out_json).write_text(json.dumps(safe, indent=2) + "\n", encoding="utf-8")
    report = "\n".join(make_report(safe)) + "\n"
    report_path = output_dir / "report.md"
    report_path.write_text(redact_secrets(report, [api_key]), encoding="utf-8")
    return report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
        help="OpenAI-compatible base URL (default: OPENAI_BASE_URL or http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--api-key-env", default=DEFAULT_API_KEY_ENV,
        help="environment variable holding the API key (default: OPENAI_API_KEY)",
    )
    parser.add_argument("--out-json", help="optional sanitized JSON output path")
    parser.add_argument(
        "--out-dir", help="output directory for report/WAV (default: cwd/probe_output)"
    )
    parser.add_argument(
        "--llm-models",
        help="comma-separated LLM model overrides (replaces the built-in variants)",
    )
    parser.add_argument(
        "--only", choices=("models", "llm", "tts", "asr", "all"), default="all",
        help="models=inventory; llm/tts/asr=one probe group; all=everything",
    )
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        parser.error(f"{args.api_key_env} is not set; provide it through the environment")

    if args.out_dir:
        output_dir = Path(args.out_dir)
    elif args.out_json:
        output_dir = Path(args.out_json).parent
    else:
        output_dir = DEFAULT_SCRATCH
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = LLM_VARIANTS
    if args.llm_models:
        names = [m.strip() for m in args.llm_models.split(",") if m.strip()]
        variants = tuple({"label": name, "model": name, "extra": {}} for name in names)
    results = {
        "base_url": args.base_url, "llm": [], "tts": [], "asr": [],
        "discovery": [], "tts_voices": [], "realtime_ws": [],
    }
    wav_bytes = None
    if args.only == "models":
        results["discovery"] = [http_probe(args.base_url, api_key, "GET", "models")]
    if args.only in ("all", "llm"):
        results["llm"] = probe_llm(args.base_url, api_key, args.timeout, variants=variants)
    if args.only in ("all", "tts"):
        results["tts"], wav_bytes = probe_tts(args.base_url, api_key, args.timeout)
        results["tts_voices"] = [
            probe_voice_catalog(args.base_url, api_key, model) for model in TTS_MODELS
        ]
        for voice_result in results["tts_voices"]:
            omitted_voice_worked = any(
                item.get("model") == voice_result.get("model")
                and item.get("status") == 200 and not item.get("abort_test")
                for item in results["tts"]
            )
            if omitted_voice_worked and not voice_result.get("default_voice"):
                voice_result["default_voice"] = "server default (voice omitted; accepted)"
                voice_result["default_basis"] = "successful TTS request with voice omitted"
    if args.only in ("all", "asr"):
        wav_path = output_dir / "reachy_probe.wav"
        if wav_bytes is None and wav_path.exists():
            candidate = wav_path.read_bytes()
            if valid_wav(candidate):
                wav_bytes = candidate
        if wav_bytes is None:
            # --only=asr is self-contained when no prior synthesized WAV exists.
            for model in TTS_MODELS:
                item, audio = probe_tts_format(
                    args.base_url, api_key, model, "wav", timeout=args.timeout
                )
                results["tts"].append(item)
                if valid_wav(audio):
                    wav_bytes = audio
                    break
        if wav_bytes is not None:
            results["asr"] = probe_asr_all(
                args.base_url, api_key, wav_bytes, timeout=args.timeout
            )
        else:
            results["asr"] = [
                {"model": model, "error": "no valid synthesized WAV available"}
                for model in ASR_MODELS
            ]
    if args.only == "all":
        results["discovery"] = probe_discovery(args.base_url, api_key)
        results["realtime_ws"] = [probe_realtime_handshake(args.base_url, api_key)]

    wav_path = output_dir / "reachy_probe.wav"
    if wav_bytes is not None:
        wav_path.write_bytes(wav_bytes)
        results["wav"] = {
            "path": str(wav_path), "header": parse_wav_header(wav_bytes),
        }
    report_path = write_outputs(results, api_key, args.out_json, output_dir)
    safe = redact_secrets(results, [api_key])
    for item in safe["llm"]:
        print(
            f"LLM {item.get('label')} trial={item.get('trial')} "
            f"tool={item.get('tool_test')} status={item.get('status')} "
            f"ttft_ms={item.get('ttft_ms')} total_ms={item.get('total_ms')} "
            f"chars={item.get('output_chars')} chunks={item.get('output_chunks')} "
            f"tok_s={item.get('decode_tok_s')} "
            f"reasoning={item.get('reasoning_content_appeared')} "
            f"leaked={item.get('reasoning_leaked_to_content')} "
            f"retries={item.get('retry_count', 0)}"
        )
    for item in safe["tts"]:
        print(
            f"TTS {item.get('model')} format={item.get('response_format')} "
            f"abort={item.get('abort_test')} status={item.get('status')} "
            f"ttfb_ms={item.get('ttfb_ms')} first_chunk_ms={item.get('first_chunk_ms')} "
            f"last_chunk_ms={item.get('time_to_last_chunk_ms')} "
            f"chunks={item.get('chunk_count')} bytes={item.get('total_bytes')}"
        )
    for item in safe["asr"]:
        print(
            f"ASR {item.get('model')} status={item.get('status')} "
            f"latency_ms={item.get('latency_ms')} accuracy={item.get('accuracy_percent')} "
            f"transcript={item.get('transcript', '')!r}"
        )
    for item in safe["discovery"]:
        print(
            f"DISCOVERY {item.get('method')} {item.get('path')} "
            f"status={item.get('status')} latency_ms={item.get('latency_ms')}"
        )
    for item in safe["tts_voices"]:
        print(
            f"VOICES {item.get('model')} status={item.get('status')} "
            f"default={item.get('default_voice')} count={len(item.get('voices', []))}"
        )
    for item in safe["realtime_ws"]:
        print(
            f"REALTIME {item.get('path')} status={item.get('status')} "
            f"websocket_upgrade={item.get('websocket_upgrade')} "
            f"latency_ms={item.get('latency_ms')}"
        )
    print(f"REPORT {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
