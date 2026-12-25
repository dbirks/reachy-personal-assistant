"""Monotonic-clock turn & latency telemetry for conversation turns.

Records per-turn timestamps (user speech, STT, LLM, TTS, barge-in) using an
injectable monotonic clock, computes p50/p95 latency summaries, and exports
anonymized metrics as JSON/CSV. Raw user/assistant transcript text is never
stored or exported unless ``include_text=True`` is explicitly requested.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSStoppedFrame,
    TTSAudioRawFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# Latency metrics derived from turn timestamps, in milliseconds.
LATENCY_METRICS: tuple[str, ...] = (
    "user_end_to_stt_final_ms",
    "user_end_to_llm_ttft_ms",
    "user_end_to_tts_first_audio_ms",
    "user_end_to_bot_speaking_ms",
    "barge_in_stop_ms",
)

# Timestamp fields recorded on every turn, in pipeline order.
TIMESTAMP_FIELDS: tuple[str, ...] = (
    "user_speech_start_ts",
    "user_speech_end_ts",
    "stt_interim_ts",
    "stt_final_ts",
    "llm_start_ts",
    "llm_first_token_ts",
    "llm_end_ts",
    "tts_first_audio_ts",
    "tts_stop_ts",
    "bot_start_speaking_ts",
    "bot_stop_speaking_ts",
    "barge_in_detected_ts",
    "barge_in_stop_ts",
)

# Euphon event names that count as backchannels in summaries.
BACKCHANNEL_EVENTS: frozenset[str] = frozenset({"backchannel", "user_backchannel"})


def percentile(values: Sequence[float], q: float) -> float | None:
    """Return the ``q``-th percentile (0-100 scale) with linear interpolation.

    Returns ``None`` for an empty sequence. Uses the inclusive
    "linear interpolation between closest ranks" method, matching the
    default behavior of ``numpy.percentile``.
    """
    vals = sorted(values)
    if not vals:
        return None
    q = max(0.0, min(100.0, float(q)))
    if len(vals) == 1:
        return float(vals[0])
    pos = (q / 100.0) * (len(vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(vals[lo])
    frac = pos - lo
    return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)


@dataclass
class TurnRecord:
    """Timestamps and derived latencies for a single conversation turn.

    All timestamps are monotonic clock readings (``time.perf_counter`` by
    default) in seconds. Derived ``*_ms`` helpers return milliseconds or
    ``None`` when either endpoint timestamp is missing.
    """

    turn_id: int
    profile: str
    user_speech_start_ts: float | None = None
    user_speech_end_ts: float | None = None
    stt_interim_ts: float | None = None
    stt_final_ts: float | None = None
    llm_start_ts: float | None = None
    llm_first_token_ts: float | None = None
    llm_end_ts: float | None = None
    tts_first_audio_ts: float | None = None
    tts_stop_ts: float | None = None
    bot_start_speaking_ts: float | None = None
    bot_stop_speaking_ts: float | None = None
    barge_in_detected_ts: float | None = None
    barge_in_stop_ts: float | None = None
    euphon_events: list[dict[str, Any]] = field(default_factory=list)
    user_chars: int = 0
    assistant_chars: int = 0
    # Raw text is only populated when the collector runs with include_text=True.
    user_text: str | None = None
    assistant_text: str | None = None

    def _latency(self, start: float | None, end: float | None) -> float | None:
        if start is None or end is None:
            return None
        return (end - start) * 1000.0

    @property
    def user_end_to_stt_final_ms(self) -> float | None:
        return self._latency(self.user_speech_end_ts, self.stt_final_ts)

    @property
    def user_end_to_llm_ttft_ms(self) -> float | None:
        return self._latency(self.user_speech_end_ts, self.llm_first_token_ts)

    @property
    def user_end_to_tts_first_audio_ms(self) -> float | None:
        return self._latency(self.user_speech_end_ts, self.tts_first_audio_ts)

    @property
    def user_end_to_bot_speaking_ms(self) -> float | None:
        return self._latency(self.user_speech_end_ts, self.bot_start_speaking_ts)

    @property
    def barge_in_stop_ms(self) -> float | None:
        return self._latency(self.barge_in_detected_ts, self.barge_in_stop_ts)

    def to_dict(self) -> dict[str, Any]:
        """Return a sanitized dict for export (raw text only if captured)."""
        data: dict[str, Any] = {"turn_id": self.turn_id, "profile": self.profile}
        for name in TIMESTAMP_FIELDS:
            data[name] = getattr(self, name)
        for name in LATENCY_METRICS:
            data[name] = getattr(self, name)
        data["user_chars"] = self.user_chars
        data["assistant_chars"] = self.assistant_chars
        data["euphon_events"] = [dict(event) for event in self.euphon_events]
        if self.user_text is not None:
            data["user_text"] = self.user_text
        if self.assistant_text is not None:
            data["assistant_text"] = self.assistant_text
        return data


class TurnMetricsCollector:
    """Collects per-turn monotonic timestamps and computes latency summaries.

    Events are pushed in via the ``observe_*`` methods (normally by
    :class:`TurnTelemetryProcessor`). A new turn begins on every
    :meth:`observe_user_started`; the previous turn is finalized then.
    """

    def __init__(
        self,
        profile: str = "default",
        clock: Callable[[], float] = time.perf_counter,
        include_text: bool = False,
    ):
        self.profile = profile
        self.clock = clock
        self.include_text = include_text
        self.records: list[TurnRecord] = []
        self.current: TurnRecord | None = None
        self._turn_counter = 0
        self._bot_speaking_turn: TurnRecord | None = None

    def _now(self) -> float:
        return float(self.clock())

    def _new_turn(self) -> TurnRecord:
        self._turn_counter += 1
        return TurnRecord(turn_id=self._turn_counter, profile=self.profile)

    def _ensure_turn(self) -> TurnRecord:
        if self.current is None:
            self.observe_user_started()
        assert self.current is not None
        return self.current

    def finalize_turn(self) -> None:
        """Move the open turn into ``records`` (idempotent)."""
        if self.current is not None:
            self.records.append(self.current)
            self.current = None

    def observe_user_started(self) -> None:
        self.finalize_turn()
        record = self._new_turn()
        record.user_speech_start_ts = self._now()
        self.current = record

    def observe_user_stopped(self) -> None:
        self._ensure_turn().user_speech_end_ts = self._now()

    def observe_interim_transcription(self, text: str) -> None:
        record = self._ensure_turn()
        record.stt_interim_ts = self._now()
        record.user_chars = len(text)
        if self.include_text:
            record.user_text = text

    def observe_final_transcription(self, text: str) -> None:
        record = self._ensure_turn()
        record.stt_final_ts = self._now()
        record.user_chars = len(text)
        if self.include_text:
            record.user_text = text

    def observe_llm_start(self) -> None:
        self._ensure_turn().llm_start_ts = self._now()

    def observe_llm_text(self, text: str) -> None:
        record = self._ensure_turn()
        if record.llm_first_token_ts is None:
            record.llm_first_token_ts = self._now()
        record.assistant_chars += len(text)
        if self.include_text:
            record.assistant_text = (record.assistant_text or "") + text

    def observe_llm_end(self) -> None:
        self._ensure_turn().llm_end_ts = self._now()

    def observe_tts_audio(self) -> None:
        record = self._ensure_turn()
        if record.tts_first_audio_ts is None:
            record.tts_first_audio_ts = self._now()

    def observe_tts_stopped(self) -> None:
        self._ensure_turn().tts_stop_ts = self._now()

    def observe_bot_started(self) -> None:
        record = self._ensure_turn()
        record.bot_start_speaking_ts = self._now()
        self._bot_speaking_turn = record

    def observe_bot_stopped(self) -> None:
        record = self._bot_speaking_turn or self.current
        if record is None:
            return
        record.bot_stop_speaking_ts = self._now()
        if record.barge_in_detected_ts is not None and record.barge_in_stop_ts is None:
            record.barge_in_stop_ts = self._now()
        self._bot_speaking_turn = None

    def observe_interruption(self) -> None:
        record = self._bot_speaking_turn or self.current
        if record is not None and record.barge_in_detected_ts is None:
            record.barge_in_detected_ts = self._now()

    def observe_euphon_event(self, event: str, time_s: float, data: dict[str, Any] | None = None) -> None:
        record = self._ensure_turn()
        entry: dict[str, Any] = {"event": event, "time": float(time_s)}
        if data:
            entry["data"] = dict(data)
        record.euphon_events.append(entry)

    def summarize(self) -> dict[str, Any]:
        """Return trial/interruption/backchannel counts and latency stats.

        Finalizes the open turn first. Each latency metric gets
        ``{count, mean, p50, p95, min, max}`` over its non-``None`` values.
        """
        self.finalize_turn()
        records = self.records
        latencies: dict[str, dict[str, float | int | None]] = {}
        for name in LATENCY_METRICS:
            values = [value for value in (getattr(r, name) for r in records) if value is not None]
            if values:
                latencies[name] = {
                    "count": len(values),
                    "mean": sum(values) / len(values),
                    "p50": percentile(values, 50),
                    "p95": percentile(values, 95),
                    "min": min(values),
                    "max": max(values),
                }
            else:
                latencies[name] = {"count": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
        backchannels = sum(
            1 for record in records for event in record.euphon_events if event.get("event") in BACKCHANNEL_EVENTS
        )
        return {
            "profile": self.profile,
            "trials": len(records),
            "interruptions": sum(1 for r in records if r.barge_in_detected_ts is not None),
            "backchannel_events": backchannels,
            "latency_ms": latencies,
        }

    def export_json(self, path: Path) -> Path:
        """Write sanitized metrics (summary + per-turn records) as JSON."""
        self.finalize_turn()
        path = Path(path)
        payload = {
            "profile": self.profile,
            "include_text": self.include_text,
            "summary": self.summarize(),
            "turns": [record.to_dict() for record in self.records],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    def export_csv(self, path: Path) -> Path:
        """Write one sanitized row per turn as CSV (no raw text by default)."""
        self.finalize_turn()
        path = Path(path)
        columns = ["turn_id", "profile", *TIMESTAMP_FIELDS, *LATENCY_METRICS, "user_chars", "assistant_chars"]
        rows: list[list[Any]] = []
        for record in self.records:
            row = [getattr(record, column) for column in columns]
            row.append(len(record.euphon_events))
            rows.append(row)
        header = [*columns, "euphon_event_count"]
        if self.include_text:
            header += ["user_text", "assistant_text"]
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for record, row in zip(self.records, rows):
                if self.include_text:
                    row += [record.user_text or "", record.assistant_text or ""]
                writer.writerow(row)
        return path


class TurnTelemetryProcessor(FrameProcessor):
    """Observe Pipecat conversation frames and feed a TurnMetricsCollector.

    Every frame is forwarded unchanged; Euphon frames are recognized via a
    lazy import so the processor works with or without the Euphon package.
    """

    def __init__(self, collector: TurnMetricsCollector | None = None):
        super().__init__()
        self.collector = collector if collector is not None else TurnMetricsCollector()
        self._euphon_frame_cls: type | None = None
        self._euphon_checked = False

    def _is_euphon_event(self, frame: Frame) -> bool:
        if not self._euphon_checked:
            self._euphon_checked = True
            try:
                from pipecat_euphon_vad_r.frames import EuphonEventFrame

                self._euphon_frame_cls = EuphonEventFrame
            except ImportError:
                self._euphon_frame_cls = None
        return self._euphon_frame_cls is not None and isinstance(frame, self._euphon_frame_cls)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        collector = self.collector
        if isinstance(frame, UserStartedSpeakingFrame):
            collector.observe_user_started()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            collector.observe_user_stopped()
        elif isinstance(frame, InterimTranscriptionFrame):
            collector.observe_interim_transcription(frame.text)
        elif isinstance(frame, TranscriptionFrame):
            collector.observe_final_transcription(frame.text)
        elif isinstance(frame, LLMFullResponseStartFrame):
            collector.observe_llm_start()
        elif isinstance(frame, LLMTextFrame):
            collector.observe_llm_text(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            collector.observe_llm_end()
        elif isinstance(frame, TTSAudioRawFrame):
            collector.observe_tts_audio()
        elif isinstance(frame, TTSStoppedFrame):
            collector.observe_tts_stopped()
        elif isinstance(frame, BotStartedSpeakingFrame):
            collector.observe_bot_started()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            collector.observe_bot_stopped()
        elif isinstance(frame, InterruptionFrame):
            collector.observe_interruption()
        elif self._is_euphon_event(frame):
            collector.observe_euphon_event(frame.event, frame.time, getattr(frame, "data", None))
        await self.push_frame(frame, direction)
