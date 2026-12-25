"""Tests for turn profile construction and backchannel reaction safety."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat_euphon_vad_r.frames import EuphonEventFrame

from config import TurnConfig
from turn import factory
from turn.backchannel import BackchannelReactionProcessor
from turn.factory import build_turn_bundle


def config(**values):
    defaults = {
        "detector": "silero",
        "vad_confidence": 0.7,
        "vad_start_secs": 0.2,
        "vad_stop_secs": 0.2,
        "vad_min_volume": 0.6,
        "euphon_variant": "int8",
        "euphon_reaction_rate": "low",
    }
    defaults.update(values)
    return SimpleNamespace(**defaults)


class FakeSilero:
    def __init__(self, *, params):
        self.params = params


class FakeEuphon:
    kwargs = None

    def __init__(self, **kwargs):
        type(self).kwargs = kwargs
        self.vad = object()
        self.strategies = object()
        self.audio = object()
        self.vad_params = None

    def vad_analyzer(self, *, params=None):
        self.vad_params = params
        return self.vad

    def user_turn_strategies(self):
        return self.strategies

    def agent_audio(self):
        return self.audio


class FakeNano:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.nano = object()


class FakeDuplexProcessor:
    kwargs = None

    def __init__(self, **kwargs):
        type(self).kwargs = kwargs


class FactoryTests(unittest.TestCase):
    def test_silero_and_smart_turn(self):
        a0 = build_turn_bundle(config(), silero_cls=FakeSilero)
        self.assertEqual(a0.detector, "silero")
        self.assertIsNone(a0.user_turn_strategies)
        self.assertEqual(a0.interruption_authority, "aggregator")

        class FakeSmartTurn:
            pass

        a1 = build_turn_bundle(
            config(detector="smart_turn"), silero_cls=FakeSilero, smart_turn_cls=FakeSmartTurn
        )
        self.assertIsNotNone(a1.user_turn_strategies)
        self.assertEqual(len(a1.user_turn_strategies.stop), 1)

    def test_euphon_options_and_shared_pieces(self):
        bundle = build_turn_bundle(
            config(
                detector="euphon",
                euphon_eot_min_silence_ms=400,
                euphon_eot_threshold=0.47,
                euphon_reaction_rate="medium",
            ),
            euphon_cls=FakeEuphon,
        )
        self.assertEqual(
            FakeEuphon.kwargs["options"],
            {"reaction_rate": "medium", "eot_min_silence_ms": 400, "eot_threshold": 0.47},
        )
        self.assertFalse(FakeEuphon.kwargs["reactions"])
        self.assertIs(bundle.vad_analyzer, bundle.euphon.vad)
        self.assertEqual(bundle.post_output_processors, [bundle.euphon.audio])

        build_turn_bundle(config(detector="euphon", euphon_reaction_rate="off"), euphon_cls=FakeEuphon)
        self.assertFalse(FakeEuphon.kwargs["reactions"])
        self.assertEqual(FakeEuphon.kwargs["options"]["reaction_rate"], "off")

    def test_euphon_vad_params_reach_engine(self):
        # Calibrated noise-tolerance settings must reach EuphonVADR.vad_analyzer
        # so distant background chatter does not trigger speech starts.
        cfg = TurnConfig(
            detector="euphon",
            vad_confidence=0.72,
            vad_start_secs=0.22,
            vad_stop_secs=0.25,  # live Euphon calibration default
            vad_min_volume=0.45,
        )
        bundle = build_turn_bundle(cfg, euphon_cls=FakeEuphon)
        self.assertIs(bundle.vad_analyzer, bundle.euphon.vad)
        self.assertEqual(
            bundle.euphon.vad_params,
            VADParams(
                confidence=0.72,
                start_secs=0.22,
                stop_secs=0.25,
                min_volume=0.45,
            ),
        )

    def test_euphon_vad_params_fallback_for_legacy_engine(self):
        # Engines (or test fakes) whose vad_analyzer() takes no params must
        # still work; the factory falls back gracefully.
        class LegacyEuphon(FakeEuphon):
            def vad_analyzer(self):  # no ``params`` keyword accepted
                return self.vad

        bundle = build_turn_bundle(
            config(detector="euphon"), euphon_cls=LegacyEuphon
        )
        self.assertIs(bundle.vad_analyzer, bundle.euphon.vad)

    def test_duplex_profiles_and_single_authority(self):
        c1 = build_turn_bundle(
            config(detector="duplexturn_nano", duplexturn_threshold=0.4),
            silero_cls=FakeSilero,
            duplex_nano_cls=FakeNano,
        )
        self.assertEqual(c1.interruption_authority, "aggregator")
        self.assertEqual(c1.post_output_processors, [])

        with patch.object(factory, "DuplexTurnPipecatProcessor", FakeDuplexProcessor):
            c2 = build_turn_bundle(
                config(detector="duplexturn_full"),
                silero_cls=FakeSilero,
                duplex_nano_cls=FakeNano,
            )
        self.assertEqual(c2.interruption_authority, "duplexturn")
        self.assertEqual(len(c2.post_output_processors), 1)
        self.assertTrue(all(not s._enable_interruptions for s in c2.user_turn_strategies.start))
        self.assertIs(FakeDuplexProcessor.kwargs["model"], c2.user_turn_strategies.stop[0]._turn_analyzer.nano)

    def test_invalid_detector_and_conflicting_authority(self):
        with self.assertRaisesRegex(ValueError, "Unknown turn detector"):
            build_turn_bundle(config(detector="unknown"), silero_cls=FakeSilero)
        with self.assertRaisesRegex(ValueError, "Conflicting interruption authority"):
            build_turn_bundle(
                config(detector="duplexturn_full", interruption_authority="aggregator"),
                silero_cls=FakeSilero,
                duplex_nano_cls=FakeNano,
            )


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class BackchannelTests(unittest.IsolatedAsyncioTestCase):
    async def send(self, processor, frame):
        processor.push_frame = AsyncMock()
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        return processor.push_frame

    def make_processor(self, rate="low", clock=None, **kwargs):
        return BackchannelReactionProcessor(
            on_nod=kwargs.pop("on_nod", Mock(return_value=True)),
            reaction_rate=rate,
            clock=clock or FakeClock(),
            **kwargs,
        )

    async def test_off_never_triggers(self):
        clock = FakeClock()
        nod = Mock(return_value=True)
        processor = self.make_processor("off", clock, on_nod=nod)
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        clock.advance(100)
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        nod.assert_not_called()
        self.assertEqual(processor.get_stats()["nods_suppressed"], 2)

    async def test_rate_cooldowns(self):
        for rate, cooldown in (("low", 6.0), ("medium", 3.5), ("high", 2.0)):
            with self.subTest(rate=rate):
                clock = FakeClock()
                nod = Mock(return_value=True)
                processor = self.make_processor(
                    rate, clock, on_nod=nod, min_cooldown_s=0.0
                )
                await self.send(processor, EuphonEventFrame(event="backchannel"))
                clock.advance(cooldown - 0.01)
                await self.send(processor, EuphonEventFrame(event="backchannel"))
                self.assertEqual(nod.call_count, 1)
                clock.advance(0.01)
                await self.send(processor, EuphonEventFrame(event="backchannel"))
                self.assertEqual(nod.call_count, 2)

    async def test_speaking_and_end_of_turn_suppress(self):
        clock = FakeClock()
        nod = Mock(return_value=True)
        processor = self.make_processor(clock=clock, on_nod=nod)
        await self.send(processor, BotStartedSpeakingFrame())
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        nod.assert_not_called()
        await self.send(processor, BotStoppedSpeakingFrame())
        await self.send(processor, EuphonEventFrame(event="end_of_turn"))
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        nod.assert_not_called()
        await self.send(processor, EuphonEventFrame(event="speech_start"))
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        self.assertEqual(nod.call_count, 1)
        self.assertEqual(processor.get_stats()["end_of_turn_count"], 1)

    async def test_user_backchannel_is_forwarded_without_interruption(self):
        processor = self.make_processor()
        frame = EuphonEventFrame(event="user_backchannel")
        pushed = await self.send(processor, frame)
        pushed.assert_awaited_once_with(frame, FrameDirection.DOWNSTREAM)
        self.assertFalse(
            any(isinstance(call.args[0], InterruptionFrame) for call in pushed.await_args_list)
        )
        self.assertEqual(processor.get_stats()["user_backchannel_count"], 1)

    async def test_spoken_cue_is_a_callback_not_a_transcript(self):
        cues = []
        processor = self.make_processor(spoken_enabled=True, on_nod=None)
        processor.on_backchannel_cue = cues.append
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        self.assertEqual([cue.phrase for cue in cues], ["mm-hm"])
        self.assertEqual(len(processor.backchannel_cues), 1)

    async def test_stats_count_barge_in_and_suppression(self):
        processor = self.make_processor()
        await self.send(processor, EuphonEventFrame(event="barge_in"))
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        await self.send(processor, EuphonEventFrame(event="backchannel"))
        self.assertEqual(
            processor.get_stats(),
            {
                "nods_triggered": 1,
                "nods_suppressed": 1,
                "user_backchannel_count": 0,
                "barge_in_count": 1,
                "end_of_turn_count": 0,
            },
        )


class RealLocalAnalyzerTests(unittest.TestCase):
    def test_bundled_onnx_analyzers_instantiate(self):
        # These models are packaged with Pipecat; no network download is needed.
        from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
        from pipecat.audio.vad.silero import SileroVADAnalyzer

        try:
            silero = SileroVADAnalyzer()
            smart_turn = LocalSmartTurnAnalyzerV3()
        except (ImportError, FileNotFoundError) as exc:
            self.skipTest(f"local ONNX model unavailable: {exc}")
        self.assertIsNotNone(silero)
        self.assertIsNotNone(smart_turn)
