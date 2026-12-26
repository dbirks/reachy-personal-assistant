"""Pipecat transport for Reachy Mini's local microphone and speaker."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    ClientConnectedFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams


def _media_rate(media: Any, method: str, fallback: int) -> int:
    try:
        rate = int(getattr(media, method)())
        return rate if rate > 0 else fallback
    except Exception:
        return fallback


def _mono_float32(samples: Any) -> np.ndarray:
    array = np.asarray(samples)
    if not array.size:
        return np.zeros(0, dtype=np.float32)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        array = array.astype(np.float32) / float(max(-info.min, info.max))
    else:
        array = array.astype(np.float32, copy=False)
    if array.ndim == 2:
        # Reachy uses (samples, channels); also accept channels-first arrays.
        if array.shape[1] <= 8 and array.shape[0] >= array.shape[1]:
            array = array.mean(axis=1)
        elif array.shape[0] <= 8:
            array = array.mean(axis=0)
        else:
            array = array.mean(axis=1)
    elif array.ndim > 2:
        array = array.reshape(array.shape[0], -1).mean(axis=0)
    return np.clip(array, -1.0, 1.0).astype(np.float32, copy=False)


def _resample_float32(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("audio sample rates must be positive")
    if source_rate == target_rate or not samples.size:
        return samples.astype(np.float32, copy=False)
    output_size = max(1, int(round(samples.size * target_rate / source_rate)))
    source_times = np.arange(samples.size, dtype=np.float32) / source_rate
    target_times = np.arange(output_size, dtype=np.float32) / target_rate
    return np.interp(target_times, source_times, samples).astype(np.float32)


def _pcm16_bytes(samples: np.ndarray) -> bytes:
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype(np.int16)
    return pcm.tobytes()


class _ReachyInputTransport(BaseInputTransport):
    def __init__(
        self,
        media: Any,
        params: TransportParams,
        input_sample_rate: int,
        on_client_connected: Callable[[], Awaitable[None]] | None = None,
        on_client_disconnected: Callable[[], Awaitable[None]] | None = None,
        *,
        watchdog_secs: float = 3.0,
        watchdog_interval_secs: float = 10.0,
    ):
        super().__init__(params)
        self._media = media
        self._input_sample_rate = input_sample_rate
        self._media_input_rate = _media_rate(media, "get_input_audio_samplerate", input_sample_rate)
        self._on_client_connected = on_client_connected
        self._on_client_disconnected = on_client_disconnected
        self._poll_task: asyncio.Task | None = None
        self._running = False
        self._connected = False
        self.watchdog_secs = float(watchdog_secs)
        self.watchdog_interval_secs = float(watchdog_interval_secs)
        self.input_stats = {
            "frames_emitted": 0,
            "empty_polls": 0,
            "watchdog_warnings": 0,
        }
        # Initialized when polling starts; construction may happen long before
        # the transport is started.
        self.last_sample_ts = 0.0
        self._consecutive_empty_polls = 0
        self._last_watchdog_warning_ts = float("-inf")

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._sample_rate = self._input_sample_rate

    async def push_audio_frame(self, frame: InputAudioRawFrame):
        """Use the VAD queue after setup, or emit directly in isolated use."""
        if not hasattr(self, "_audio_in_queue"):
            await self.push_frame(frame)
        else:
            await super().push_audio_frame(frame)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await asyncio.to_thread(self._media.start_recording)
        self._running = True
        await self.set_transport_ready(frame)
        self._poll_task = self.create_task(self._poll_audio())
        if self._on_client_connected:
            await self._on_client_connected()
        self._connected = True
        await self.push_frame(ClientConnectedFrame())

    async def _poll_audio(self):
        # A poll loop is a new capture session, even in isolated tests where
        # callers set ``_running`` directly instead of invoking ``start``.
        self.last_sample_ts = time.monotonic()
        self._consecutive_empty_polls = 0
        self._last_watchdog_warning_ts = float("-inf")
        while self._running:
            poll_failed = False
            try:
                samples = await asyncio.to_thread(self._media.get_audio_sample)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                poll_failed = True
                samples = None
                logger.warning("Reachy audio input failed: %s", exc)

            now = time.monotonic()
            if samples is None:
                self.input_stats["empty_polls"] += 1
                self._consecutive_empty_polls += 1
                silent_for = max(0.0, now - self.last_sample_ts)
                if (
                    silent_for >= self.watchdog_secs
                    and now - self._last_watchdog_warning_ts
                    >= self.watchdog_interval_secs
                ):
                    logger.warning(
                        f"Reachy audio input has produced 0 samples for {silent_for:.1f}s — "
                        "USB audio capture may be wedged in PipeWire or busy; "
                        "try replugging USB or using browser WebRTC mode"
                    )
                    self.input_stats["watchdog_warnings"] += 1
                    self._last_watchdog_warning_ts = now
            else:
                self.last_sample_ts = now
                self._consecutive_empty_polls = 0
                self._last_watchdog_warning_ts = float("-inf")
                mono = _mono_float32(samples)
                pcm = _resample_float32(mono, self._media_input_rate, self._input_sample_rate)
                if pcm.size:
                    await self.push_audio_frame(
                        InputAudioRawFrame(
                            audio=_pcm16_bytes(pcm),
                            sample_rate=self._input_sample_rate,
                            num_channels=1,
                        )
                    )
                    self.input_stats["frames_emitted"] += 1
            await asyncio.sleep(
                0.05 if poll_failed else (0.005 if samples is not None else 0.01)
            )

    async def _stop_input(self) -> None:
        self._running = False
        if self._poll_task is not None:
            await self.cancel_task(self._poll_task)
            self._poll_task = None
        stop_recording = getattr(self._media, "stop_recording", None)
        if stop_recording is not None:
            try:
                await asyncio.to_thread(stop_recording)
            except Exception as exc:
                logger.warning("Could not stop Reachy audio recording: %s", exc)

    async def _notify_disconnected(self) -> None:
        if self._connected and self._on_client_disconnected:
            await self._on_client_disconnected()
        self._connected = False

    async def stop(self, frame: EndFrame):
        await self._stop_input()
        await super().stop(frame)
        await self._notify_disconnected()

    async def cancel(self, frame: CancelFrame):
        await self._stop_input()
        await super().cancel(frame)
        await self._notify_disconnected()

    async def cleanup(self):
        await self._stop_input()
        await self._notify_disconnected()
        await super().cleanup()


class _ReachyOutputTransport(BaseOutputTransport):
    def __init__(
        self,
        media: Any,
        params: TransportParams,
        output_sample_rate: int,
        max_output_queue: int = 64,
        playback_lead_secs: float = 0.04,
    ):
        super().__init__(params)
        if max_output_queue < 1:
            raise ValueError("max_output_queue must be at least 1")
        if playback_lead_secs < 0.0:
            raise ValueError("playback_lead_secs must be non-negative")
        self._media = media
        self._output_sample_rate = output_sample_rate
        self._media_output_rate = _media_rate(media, "get_output_audio_samplerate", output_sample_rate)
        self._max_output_queue = max_output_queue
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reachy-audio-out")
        self._write_lock = asyncio.Lock()
        self._playout_cursor: float | None = None
        self._flush_event = asyncio.Event()
        self._playback_lead_secs = float(playback_lead_secs)
        self._running = False
        self._generation = 0

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self._sample_rate = self._output_sample_rate

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await asyncio.to_thread(self._media.start_playing)
        self._running = True
        self._playout_cursor = None
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if not isinstance(frame, OutputAudioRawFrame):
            return False
        mono = _mono_float32(np.frombuffer(frame.audio, dtype=np.int16))
        converted = _resample_float32(
            mono, frame.sample_rate or self._output_sample_rate, self._media_output_rate
        )
        if not converted.size:
            return True
        async with self._write_lock:
            generation = self._generation
            flush_event = self._flush_event
            loop = asyncio.get_running_loop()
            item = converted.copy()
            try:
                await loop.run_in_executor(self._executor, self._media.push_audio_sample, item)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Reachy audio output failed: %s", exc)
                return False
            if generation != self._generation:
                await self._clear_hardware_playback()
                return False
            now = loop.time()
            duration = item.size / max(1, self._media_output_rate)
            if self._playout_cursor is None or now > self._playout_cursor + self._playback_lead_secs:
                self._playout_cursor = now
            self._playout_cursor += duration
            wait_s = (self._playout_cursor - self._playback_lead_secs) - loop.time()
            if wait_s > 0.0:
                try:
                    await asyncio.wait_for(flush_event.wait(), timeout=wait_s)
                except TimeoutError:
                    pass
            if generation != self._generation:
                return False
            return True

    async def _clear_hardware_playback(self) -> None:
        """Use Reachy's immediate flush hook, with a stop/start fallback."""
        clear_player = getattr(self._media, "clear_player", None)
        if clear_player is None:
            clear_player = getattr(getattr(self._media, "audio", None), "clear_player", None)
        try:
            if clear_player is not None:
                await asyncio.to_thread(clear_player)
                return
            stop_playing = getattr(self._media, "stop_playing", None)
            if stop_playing is not None:
                await asyncio.to_thread(stop_playing)
            if self._running:
                start_playing = getattr(self._media, "start_playing", None)
                if start_playing is not None:
                    await asyncio.to_thread(start_playing)
        except Exception as exc:
            logger.warning("Could not clear Reachy playback buffer: %s", exc)

    async def flush(self) -> None:
        """Wake paced writers and clear any hardware-buffered playback."""
        self._generation += 1
        self._playout_cursor = None
        old_flush_event = self._flush_event
        old_flush_event.set()
        self._flush_event = asyncio.Event()
        await self._clear_hardware_playback()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        self._running = False
        await self.flush()

    async def cancel(self, frame: CancelFrame):
        self._running = False
        await self.flush()
        await super().cancel(frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, InterruptionFrame):
            await self.flush()
        await super().process_frame(frame, direction)

    async def cleanup(self):
        self._running = False
        await self.flush()
        self._executor.shutdown(wait=False)
        await super().cleanup()


class ReachyLocalTransport(BaseTransport):
    """Complete local audio transport backed by ``ReachyMini.media``."""

    def __init__(
        self,
        media: Any,
        params: TransportParams | None = None,
        *,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 16000,
        max_output_queue: int = 64,
        playback_lead_secs: float = 0.04,
        watchdog_secs: float = 3.0,
        watchdog_interval_secs: float = 10.0,
    ):
        super().__init__()
        if params is None:
            params = TransportParams()
        params = params.model_copy(
            update={
                "audio_in_enabled": True,
                "audio_out_enabled": True,
                "audio_in_sample_rate": input_sample_rate,
                "audio_out_sample_rate": output_sample_rate,
                "audio_in_channels": 1,
                "audio_out_channels": 1,
                "audio_in_passthrough": True,
                "audio_out_auto_silence": False,
                "audio_out_end_silence_secs": 0,
            }
        )
        self._media = media
        self._params = params
        self._input_sample_rate = input_sample_rate
        self._output_sample_rate = output_sample_rate
        self._max_output_queue = max_output_queue
        self._playback_lead_secs = float(playback_lead_secs)
        self._watchdog_secs = float(watchdog_secs)
        self._watchdog_interval_secs = float(watchdog_interval_secs)
        self._input: _ReachyInputTransport | None = None
        self._output: _ReachyOutputTransport | None = None
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")

    @property
    def media(self) -> Any:
        return self._media

    @property
    def input_stats(self) -> dict[str, int]:
        """Diagnostics from the lazily created input transport."""
        return self.input().input_stats

    def input(self) -> FrameProcessor:
        if self._input is None:
            self._input = _ReachyInputTransport(
                self._media,
                self._params,
                self._input_sample_rate,
                on_client_connected=self._on_client_connected,
                on_client_disconnected=self._on_client_disconnected,
                watchdog_secs=self._watchdog_secs,
                watchdog_interval_secs=self._watchdog_interval_secs,
            )
        return self._input

    def output(self) -> FrameProcessor:
        if self._output is None:
            self._output = _ReachyOutputTransport(
                self._media,
                self._params,
                self._output_sample_rate,
                self._max_output_queue,
                playback_lead_secs=self._playback_lead_secs,
            )
        return self._output

    async def _on_client_connected(self) -> None:
        await self._call_event_handler("on_client_connected", None)

    async def _on_client_disconnected(self) -> None:
        await self._call_event_handler("on_client_disconnected", None)
