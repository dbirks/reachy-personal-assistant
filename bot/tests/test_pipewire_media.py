"""Offline tests for the native PipeWire Reachy media adapter."""
from __future__ import annotations

import io
import unittest
from types import SimpleNamespace

import numpy as np

from services.pipewire_media import PipeWireReachyMedia, discover_reachy_pipewire_nodes


SINK = "alsa_output.usb-Pollen_Robotics_Reachy_Mini_Audio-00.analog-stereo"
SOURCE = "alsa_input.usb-Pollen_Robotics_Reachy_Mini_Audio-00.analog-stereo"
PACTL_SINKS = (
    "1\talsa_output.pci-analog-stereo\tPipeWire\ts32le 2ch 48000Hz\tRUNNING\n"
    f"2\t{SINK}\tPipeWire\ts16le 2ch 16000Hz\tIDLE\n"
)
PACTL_SOURCES = (
    f"3\t{SOURCE}.monitor\tPipeWire\ts16le 2ch 16000Hz\tRUNNING\n"
    "4\talsa_input.usb-Pollen_Robotics_Reachy_Mini_Audio_Camera-00\tPipeWire"
    "\ts16le 2ch 48000Hz\tRUNNING\n"
    f"5\t{SOURCE}\tPipeWire\ts16le 2ch 16000Hz\tRUNNING\n"
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 10.0

    def __call__(self) -> float:
        return self.now


class FakeInput:
    def __init__(self) -> None:
        self.data = bytearray()
        self.closed = False

    def write(self, data) -> int:
        if self.closed:
            raise BrokenPipeError
        raw = bytes(data)
        self.data.extend(raw)
        return len(raw)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeProcess:
    def __init__(self, command: list[str], record_data: bytes, **kwargs) -> None:
        self.command = command
        self.kwargs = kwargs
        self.stdout = io.BytesIO(record_data if command[0] == "pw-record" else b"")
        self.stdin = None if command[0] == "pw-record" else FakeInput()
        self.stderr = io.BytesIO()
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.wait_count = 0

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.wait_count += 1
        return self.returncode


class FakePopenFactory:
    def __init__(self, record_data: bytes = b"") -> None:
        self.record_data = record_data
        self.processes: list[FakeProcess] = []

    def __call__(self, command: list[str], **kwargs) -> FakeProcess:
        process = FakeProcess(command, self.record_data, **kwargs)
        self.processes.append(process)
        return process


def make_media(factory: FakePopenFactory, clock: FakeClock, **kwargs):
    return PipeWireReachyMedia(
        sink="test-sink", source="test-source", popen_factory=factory,
        clock=clock, **kwargs,
    )


class DiscoveryTests(unittest.TestCase):
    def test_selects_reachy_16khz_sink_and_non_monitor_source(self):
        def runner(command):
            kind = command[-1]
            output = PACTL_SINKS if kind == "sinks" else PACTL_SOURCES
            return SimpleNamespace(stdout=output, returncode=0)

        self.assertEqual(discover_reachy_pipewire_nodes(runner), (SINK, SOURCE))

    def test_missing_pactl_is_not_fatal(self):
        def runner(command):
            raise FileNotFoundError("pactl")

        self.assertEqual(discover_reachy_pipewire_nodes(runner), (None, None))


class MediaTests(unittest.TestCase):
    def test_capture_is_twenty_ms_float32_and_playback_is_pcm16(self):
        pcm = np.linspace(-32768, 32767, 320, dtype=np.int16)
        factory = FakePopenFactory(pcm.tobytes())
        clock = FakeClock()
        media = make_media(factory, clock, echo_duck_gain=1.0)
        self.assertEqual(media.get_input_audio_samplerate(), 16000)
        self.assertEqual(media.get_output_audio_samplerate(), 16000)
        media.start_recording()
        captured = media.get_audio_sample()
        self.assertIsNotNone(captured)
        self.assertEqual(captured.dtype, np.float32)
        self.assertEqual(captured.shape, (320,))
        np.testing.assert_allclose(captured, pcm.astype(np.float32) / 32768.0)

        media.start_playing()
        outgoing = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
        media.push_audio_sample(outgoing)
        written = np.frombuffer(bytes(factory.processes[-1].stdin.data), dtype=np.int16)
        np.testing.assert_array_equal(written, [-32767, -16384, 0, 16384, 32767])
        media.close()

    def test_flush_terminates_and_restarts_only_playback(self):
        factory = FakePopenFactory()
        media = make_media(factory, FakeClock(), echo_duck_gain=1.0)
        media.start_recording()
        media.start_playing()
        recorder = factory.processes[0]
        old_player = factory.processes[1]
        media.flush_playback()
        self.assertTrue(old_player.terminated)
        self.assertTrue(old_player.stdin.closed)
        self.assertEqual(old_player.wait_count, 1)
        self.assertIsNot(media._play_proc, old_player)
        self.assertFalse(recorder.terminated)
        self.assertEqual(len(factory.processes), 3)
        media.close()
        self.assertTrue(recorder.terminated)
        self.assertTrue(media._play_proc is None)

    def test_echo_guard_ducks_during_tail_then_restores_audio(self):
        mic = np.full(320, 16384, dtype=np.int16).tobytes() * 3
        factory = FakePopenFactory(mic)
        clock = FakeClock()
        media = make_media(factory, clock, echo_duck_gain=0.0, echo_tail_ms=250.0)
        media.start_recording()
        media.start_playing()
        media.push_audio_sample(np.array([0.5], dtype=np.float32))
        clock.now += 0.1
        np.testing.assert_array_equal(media.get_audio_sample(), np.zeros(320, dtype=np.float32))
        clock.now = 10.25
        np.testing.assert_array_equal(media.get_audio_sample(), np.zeros(320, dtype=np.float32))
        clock.now = 10.251
        np.testing.assert_allclose(
            media.get_audio_sample(), np.full(320, 0.5, dtype=np.float32)
        )
        media.close()

    def test_silent_playback_does_not_start_echo_tail(self):
        factory = FakePopenFactory(np.full(320, 1000, dtype=np.int16).tobytes())
        clock = FakeClock()
        media = make_media(factory, clock, echo_duck_gain=0.0)
        media.start_recording()
        media.start_playing()
        media.push_audio_sample(np.zeros(10, dtype=np.float32))
        clock.now += 1.0
        self.assertEqual(media.get_audio_sample()[0], 1000 / 32768.0)
        media.close()


if __name__ == "__main__":
    unittest.main()
