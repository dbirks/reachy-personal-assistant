"""Native PipeWire audio adapter for the Reachy Mini.

The adapter deliberately uses ``pw-record``/``pw-play`` instead of the
Reachy SDK's GStreamer backend.  All audio is mono, signed 16-bit PCM on the
wire; callers use mono float32 arrays in the range [-1, 1].
"""
from __future__ import annotations

import os
import re
import select
import subprocess
import threading
import time
from typing import Any, Callable

import numpy as np

_REACHY_AUDIO = "Pollen_Robotics_Reachy_Mini_Audio"
_RATE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*Hz", re.IGNORECASE)


def _parse_pactl_short(text: str) -> list[dict[str, Any]]:
    """Parse the tab-separated output of ``pactl list short``."""
    entries: list[dict[str, Any]] = []
    for line in text.splitlines():
        fields = line.strip().split("\t")
        if len(fields) < 3:
            fields = line.split()
        if len(fields) < 3 or not fields[0].strip().isdigit():
            continue
        name = fields[1].strip()
        spec = next((field.strip() for field in fields[2:] if _RATE_RE.search(field)), "")
        match = _RATE_RE.search(spec)
        entries.append({
            "name": name,
            "sample_rate": int(float(match.group(1))) if match else None,
            "spec": spec or None,
        })
    return entries


def _pactl_output(result: Any) -> str:
    if isinstance(result, bytes):
        return result.decode("utf-8", "replace")
    if isinstance(result, str):
        return result
    stdout = getattr(result, "stdout", "")
    if isinstance(stdout, bytes):
        return stdout.decode("utf-8", "replace")
    return stdout if isinstance(stdout, str) else ""


def _default_pactl_runner(command: list[str]) -> Any:
    return subprocess.run(
        command, capture_output=True, text=True, timeout=5, check=False
    )


def _run_pactl(kind: str, runner: Callable[..., Any] | None) -> str:
    run = runner or _default_pactl_runner
    command = ["pactl", "list", "short", kind]
    try:
        if run is subprocess.run:
            result = run(command, capture_output=True, text=True, timeout=5, check=False)
        else:
            result = run(command)
    except TypeError:
        try:
            result = run(command, capture_output=True, text=True, timeout=5)
        except TypeError:
            # Also accept small test/application runners taking just the kind.
            try:
                result = run(kind)
            except Exception:
                return ""
        except Exception:
            return ""
    except Exception:
        return ""
    if getattr(result, "returncode", 0) not in (None, 0):
        return ""
    return _pactl_output(result)


def discover_reachy_pipewire_nodes(
    pactl_runner: Callable[..., Any] | None = None,
) -> tuple[str | None, str | None]:
    """Find Reachy's 16 kHz speaker sink and microphone source.

    Discovery is read-only and deliberately returns ``(None, None)`` when
    ``pactl`` is unavailable or either command fails.
    """
    sinks = _parse_pactl_short(_run_pactl("sinks", pactl_runner))
    sources = _parse_pactl_short(_run_pactl("sources", pactl_runner))

    def matching(entries: list[dict[str, Any]], *, source: bool) -> str | None:
        for entry in entries:
            name = entry["name"]
            if _REACHY_AUDIO not in name or entry["sample_rate"] != 16000:
                continue
            if source and (".monitor" in name or name.startswith("alsa_output")):
                continue
            return name
        return None

    return matching(sinks, source=False), matching(sources, source=True)


class PipeWireReachyMedia:
    """Reachy media manager backed by native PipeWire command-line tools."""

    def __init__(
        self,
        *,
        sink: str | None = None,
        source: str | None = None,
        sample_rate: int = 16000,
        echo_duck_gain: float = 0.0,
        echo_tail_ms: float = 250.0,
        popen_factory=subprocess.Popen,
        clock=time.monotonic,
    ):
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0.0 <= echo_duck_gain <= 1.0:
            raise ValueError("echo_duck_gain must be between 0 and 1")
        if echo_tail_ms < 0:
            raise ValueError("echo_tail_ms must be non-negative")
        if sink is None or source is None:
            discovered_sink, discovered_source = discover_reachy_pipewire_nodes()
            sink = sink if sink is not None else discovered_sink
            source = source if source is not None else discovered_source
        self.sink = sink
        self.source = source
        self.sample_rate = int(sample_rate)
        self.echo_duck_gain = float(echo_duck_gain)
        self.echo_tail_ms = float(echo_tail_ms)
        self._popen_factory = popen_factory
        self._clock = clock
        self._lock = threading.RLock()
        self._record_proc: Any = None
        self._play_proc: Any = None
        self._record_buffer = bytearray()
        self._record_eof = False
        self._playing = False
        self._closed = False
        self._last_play_ts = float("-inf")

    def get_input_audio_samplerate(self) -> int:
        return self.sample_rate

    def get_output_audio_samplerate(self) -> int:
        return self.sample_rate

    def _command(self, program: str, target: str) -> list[str]:
        return [
            program, "--target", target, "--rate", str(self.sample_rate),
            "--channels", "1", "--format", "s16", "--raw", "-",
        ]

    def _spawn(self, command: list[str], *, record: bool) -> Any:
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL if record else subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "bufsize": 0,
        }
        attempts = [
            kwargs,
            {key: value for key, value in kwargs.items() if key != "bufsize"},
            {
                key: value for key, value in kwargs.items()
                if key not in {"bufsize", "stderr"}
            },
        ]
        last_error: TypeError | None = None
        for attempt in attempts:
            try:
                return self._popen_factory(command, **attempt)
            except TypeError as exc:
                last_error = exc
        raise last_error

    @staticmethod
    def _is_running(process: Any) -> bool:
        if process is None:
            return False
        poll = getattr(process, "poll", None)
        return poll is None or poll() is None

    @staticmethod
    def _close_stream(stream: Any) -> None:
        if stream is None:
            return
        try:
            stream.close()
        except Exception:
            pass

    @staticmethod
    def _terminate_process(process: Any) -> None:
        """Terminate and reap one process, without affecting other processes."""
        if process is None:
            return
        try:
            if PipeWireReachyMedia._is_running(process):
                process.terminate()
        except (OSError, AttributeError):
            pass
        try:
            process.wait(timeout=0.5)
        except TypeError:
            try:
                process.wait()
            except Exception:
                pass
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=0.5)
            except Exception:
                pass
        except Exception:
            pass
        for name in ("stdin", "stdout", "stderr"):
            PipeWireReachyMedia._close_stream(getattr(process, name, None))

    def start_recording(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("PipeWire media is closed")
            if self._is_running(self._record_proc):
                return
            if self.source is None:
                raise RuntimeError("Reachy PipeWire input source was not found")
            if self._record_proc is not None:
                self._terminate_process(self._record_proc)
            self._record_buffer.clear()
            self._record_eof = False
            self._record_proc = self._spawn(self._command("pw-record", self.source), record=True)

    def stop_recording(self) -> None:
        with self._lock:
            process, self._record_proc = self._record_proc, None
            self._record_buffer.clear()
            self._record_eof = False
            self._terminate_process(process)

    def start_playing(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("PipeWire media is closed")
            if self._is_running(self._play_proc):
                self._playing = True
                return
            if self.sink is None:
                raise RuntimeError("Reachy PipeWire output sink was not found")
            if self._play_proc is not None:
                self._terminate_process(self._play_proc)
            self._play_proc = self._spawn(self._command("pw-play", self.sink), record=False)
            self._playing = True
            self._last_play_ts = float("-inf")

    def _read_record_bytes(self, max_bytes: int) -> bytes:
        process = self._record_proc
        stream = getattr(process, "stdout", None) if process is not None else None
        if stream is None or self._record_eof:
            return b""
        try:
            stream.fileno()
        except (AttributeError, OSError, ValueError):
            try:
                data = stream.read(max_bytes)
            except (BlockingIOError, OSError, ValueError):
                return b""
            return data if isinstance(data, bytes) else b""
        try:
            readable, _, _ = select.select([stream], [], [], 0)
            if not readable:
                return b""
            data = os.read(stream.fileno(), max_bytes)
        except (BlockingIOError, OSError, ValueError):
            return b""
        if not data:
            self._record_eof = True
        return data

    def get_audio_sample(self) -> np.ndarray | None:
        """Return the next complete 20 ms chunk, or ``None`` if not ready."""
        with self._lock:
            chunk_bytes = int(round(self.sample_rate * 0.020)) * 2
            if len(self._record_buffer) < chunk_bytes:
                self._record_buffer.extend(self._read_record_bytes(chunk_bytes - len(self._record_buffer)))
            if len(self._record_buffer) < chunk_bytes:
                return None
            raw = bytes(self._record_buffer[:chunk_bytes])
            del self._record_buffer[:chunk_bytes]
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if self.echo_duck_gain < 1.0 and self._last_play_ts != float("-inf"):
                elapsed_ms = (self._clock() - self._last_play_ts) * 1000.0
                if elapsed_ms <= self.echo_tail_ms:
                    samples *= self.echo_duck_gain
            return samples

    def stop_playing(self) -> None:
        with self._lock:
            process, self._play_proc = self._play_proc, None
            self._playing = False
            self._last_play_ts = float("-inf")
            self._terminate_process(process)

    def flush_playback(self) -> None:
        """Discard buffered speaker audio and immediately restart the stream."""
        with self._lock:
            if self._closed:
                return
            was_playing = self._playing or self._play_proc is not None
            process, self._play_proc = self._play_proc, None
            self._playing = False
            self._last_play_ts = float("-inf")
            self._terminate_process(process)
            if was_playing:
                self.start_playing()

    def clear_player(self) -> None:
        """Compatibility hook used by ReachyLocalTransport on barge-in."""
        self.flush_playback()

    @staticmethod
    def _float_samples(data: np.ndarray) -> np.ndarray:
        raw = np.asarray(data)
        if np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            samples = raw.astype(np.float32) / float(max(-info.min, info.max))
        else:
            samples = raw.astype(np.float32, copy=False)
        samples = np.array(samples, dtype=np.float32, copy=True).reshape(-1)
        samples = np.nan_to_num(samples, copy=False)
        return np.clip(samples, -1.0, 1.0)

    def push_audio_sample(self, data: np.ndarray) -> None:
        """Convert float32 audio to PCM16 and write it to ``pw-play``."""
        with self._lock:
            process = self._play_proc
            if not self._is_running(process):
                raise RuntimeError("PipeWire playback is not running")
            stream = getattr(process, "stdin", None)
            if stream is None:
                raise RuntimeError("PipeWire playback has no input stream")
            samples = self._float_samples(data)
            pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype(np.int16)
            payload = memoryview(pcm.tobytes())
            while payload:
                written = stream.write(payload)
                if written is None:
                    written = len(payload)
                if written <= 0:
                    raise BrokenPipeError("pw-play accepted no audio")
                payload = payload[written:]
            stream.flush()
            if np.any(samples != 0.0):
                self._last_play_ts = self._clock()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            record, self._record_proc = self._record_proc, None
            play, self._play_proc = self._play_proc, None
            self._playing = False
            self._last_play_ts = float("-inf")
            self._terminate_process(record)
            self._terminate_process(play)

    def __enter__(self) -> "PipeWireReachyMedia":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
