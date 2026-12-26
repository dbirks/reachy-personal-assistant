"""Safe PipeWire speaker-volume controls for Reachy Mini."""

from __future__ import annotations

import re
import subprocess
from typing import Any, Callable

try:
    from ..services.pipewire_media import discover_reachy_pipewire_nodes
except ImportError:  # Support running with the bot directory on PYTHONPATH.
    from services.pipewire_media import discover_reachy_pipewire_nodes

MIN_VOLUME_PCT = 10
MAX_VOLUME_PCT = 100
DEFAULT_STEP_PCT = 15


def _default_pactl_runner(command: list[str]) -> Any:
    return subprocess.run(
        command, capture_output=True, text=True, timeout=5, check=False
    )


def _output_text(result: Any) -> str:
    if isinstance(result, bytes):
        return result.decode("utf-8", "replace")
    if isinstance(result, str):
        return result
    stdout = getattr(result, "stdout", "")
    if isinstance(stdout, bytes):
        return stdout.decode("utf-8", "replace")
    return stdout if isinstance(stdout, str) else ""


class SpeakerVolumeController:
    """Read and adjust a PipeWire sink without exposing command failures."""

    def __init__(
        self, *, sink: str | None = None, runner: Callable[..., Any] | None = None
    ) -> None:
        self.sink = sink
        self._runner = runner if runner is not None else _default_pactl_runner

    def _run(self, command: list[str]) -> Any:
        if self._runner is subprocess.run:
            return self._runner(
                command, capture_output=True, text=True, timeout=5, check=False
            )
        return self._runner(command)

    def _resolve_sink(self) -> str:
        if self.sink:
            return self.sink
        try:
            discovered_sink, _ = discover_reachy_pipewire_nodes(
                pactl_runner=self._runner
            )
        except Exception:
            return "@DEFAULT_SINK@"
        return discovered_sink or "@DEFAULT_SINK@"

    def get_volume(self) -> int | None:
        try:
            result = self._run(
                ["pactl", "get-sink-volume", self._resolve_sink()]
            )
            if getattr(result, "returncode", 0) not in (None, 0):
                return None
            match = re.search(r"(\d+)%", _output_text(result))
            return int(match.group(1)) if match else None
        except Exception:
            return None

    def adjust(
        self, action: str, *, level: int | None = None, step: int | None = None
    ) -> dict[str, Any]:
        try:
            action = str(action or "").strip().lower()
            if action not in {"up", "down", "set", "get"}:
                return {"status": "error", "error": "Unsupported volume action."}
            step_val = (
                max(1, min(50, int(step)))
                if step is not None
                else DEFAULT_STEP_PCT
            )
            if action == "set" and level is None:
                return {"status": "error", "error": "A level is required for set."}

            if action == "get":
                current = self.get_volume()
                if current is None:
                    return {"status": "error", "error": "Volume is unavailable."}
                return {"status": "ok", "volume_percent": current}

            if action in {"up", "down"}:
                current = self.get_volume()
                base = 70 if current is None else current
                if action == "up":
                    target = min(
                        MAX_VOLUME_PCT, max(MIN_VOLUME_PCT, base + step_val)
                    )
                else:
                    target = max(
                        MIN_VOLUME_PCT, min(MAX_VOLUME_PCT, base - step_val)
                    )
            else:
                target = max(MIN_VOLUME_PCT, min(MAX_VOLUME_PCT, int(level)))

            sink = self._resolve_sink()
            mute = self._run(["pactl", "set-sink-mute", sink, "0"])
            if getattr(mute, "returncode", 0) not in (None, 0):
                return {"status": "error", "error": "Could not unmute the speaker."}
            volume = self._run(
                ["pactl", "set-sink-volume", sink, f"{target}%"]
            )
            if getattr(volume, "returncode", 0) not in (None, 0):
                return {"status": "error", "error": "Could not set the volume."}
            return {"status": "ok", "action": action, "volume_percent": target}
        except Exception:
            return {"status": "error", "error": "Volume adjustment failed."}
