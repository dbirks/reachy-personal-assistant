"""Unit tests for the Pipecat 1.19 pipeline factory and CLI entrypoint."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock, patch

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from telemetry.turn_metrics import TurnTelemetryProcessor
from attention.sleep_gate import SleepGateProcessor
from turn.backchannel import BackchannelReactionProcessor
from turn.spoken_backchannel import SpokenBackchannelProcessor

import main
import pipeline_factory as factory
from config import BotConfig
from services.tts_expression import TTSExpressionFrame
from tools.async_tools import ROBOT_MOTION_TOOLS_INSTRUCTION


class MarkerProcessor(FrameProcessor):
    def __init__(self, label: str):
        super().__init__()
        self.label = label


class DummyTransport(BaseTransport):
    def __init__(self):
        super().__init__()
        self.input_processor = MarkerProcessor("input")
        self.output_processor = MarkerProcessor("output")
        self.params = TransportParams()

    def input(self) -> FrameProcessor:
        return self.input_processor

    def output(self) -> FrameProcessor:
        return self.output_processor


class FakeReachyService:
    def __init__(self):
        self.connected = True
        self.disconnected = False
        self.sleeping = []

    def disconnect(self):
        self.disconnected = True
        self.connected = False

    def stop_speaking_motion(self):
        pass

    def set_listening_pose(self, listening=True):
        pass

    def set_sleeping(self, sleeping):
        self.sleeping.append(bool(sleeping))

    def trigger_backchannel_nod(self):
        return True


class FakeWobbler(MarkerProcessor):
    def __init__(self, service, **kwargs):
        super().__init__("wobbler")
        self.service = service
        self.reset_count = 0

    def reset_state(self):
        self.reset_count += 1


class FakeEuphon:
    def __init__(self):
        self.audio_processor = MarkerProcessor("euphon_audio")

    def agent_audio(self):
        return self.audio_processor


class RecordingWorker:
    def __init__(self, pipeline, **kwargs):
        self.pipeline = pipeline
        self.kwargs = kwargs
        self.observers = list(kwargs.get("observers") or [])

    def add_observer(self, observer):
        self.observers.append(observer)


class FakeWhiskerServer:
    def __init__(self, *, host, port):
        self.host = host
        self.port = port
        self.observer = TranscriptionLogObserver()

    def create_observer(self, worker):
        self.worker = worker
        return self.observer


class PipelineFactoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = BotConfig()
        self.transport = DummyTransport()
        self.stt = MarkerProcessor("stt")
        self.llm = MarkerProcessor("llm")
        self.tts = MarkerProcessor("tts")
        self.reachy = FakeReachyService()
        self.vad = object()
        self.strategies = UserTurnStrategies()
        # Keep these tests runnable before the sibling config worker lands.
        if not hasattr(self.config, "attention"):
            self.config.__dict__["attention"] = SimpleNamespace(
                mode="open",
                wake_names=["reachy"],
                engagement_window_secs=20.0,
                use_daemon_gaze=True,
            )
        if not hasattr(self.config, "audio_filter"):
            self.config.__dict__["audio_filter"] = SimpleNamespace(provider="none")

    def build(
        self, *, config=None, euphon=None, whisker_cls=None, worker_cls=None,
        rtvi_enabled=None, enable_async_tools=False, job_manager=None,
        turn_bundle=None, use_default_llm=False, gaze_provider=None,
        doa_provider=None,
    ):
        config = config or self.config
        patches = [patch.object(factory, "ReachyWobblerProcessor", FakeWobbler)]
        if turn_bundle is None:
            patches.append(
                patch.object(
                    factory,
                    "build_turn_components",
                    return_value=(self.vad, self.strategies, euphon),
                )
            )
        else:
            patches.append(
                patch.object(factory, "build_turn_bundle", return_value=turn_bundle)
            )
        if whisker_cls is not None:
            patches.append(patch.object(factory, "WhiskerServer", whisker_cls))
        if worker_cls is not None:
            patches.append(patch.object(factory, "PipelineWorker", worker_cls))
        if rtvi_enabled is not None:
            patches.append(
                patch.object(factory, "_rtvi_enabled", return_value=rtvi_enabled)
            )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        return factory.build_pipeline(
            config,
            self.transport,
            stt=self.stt,
            llm=None if use_default_llm else self.llm,
            tts=self.tts,
            reachy_service=self.reachy,
            environ={},
            enable_async_tools=enable_async_tools,
            job_manager=job_manager,
            gaze_provider=gaze_provider,
            doa_provider=doa_provider,
        )

    def enable_motion_double(self):
        self.reachy.play_dance = Mock(return_value={"status": "ok"})
        self.reachy.play_emotion = Mock(return_value={"status": "ok"})
        self.reachy.queue_peekaboo_hide = Mock(return_value=True)
        self.reachy.queue_peekaboo_pop = Mock(return_value=True)
        self.reachy.queue_peekaboo_neutral = Mock(return_value=True)

    def build_with_captured_llm(self, config, llm):
        captured = {}

        def capture_build(config, *, api_key, base_url):
            captured["config"] = config
            return llm

        with patch.object(factory, "build_llm", side_effect=capture_build):
            built = self.build(
                config=config,
                use_default_llm=True,
                enable_async_tools=True,
                job_manager=object(),
            )
        return built, captured["config"]

    @staticmethod
    def processor_sequence(built):
        # Pipeline adds its own source and sink around the application processors.
        return list(built.pipeline.processors)[1:-1]

    async def test_build_tts_forwards_caesura_expression_options(self):
        config = self.config.tts.model_copy(deep=True)
        config.provider = "openai_http"
        config.stream = True
        config.lang = "en"
        config.level = 2
        config.emotion = "happy"
        config.strength = 0.75
        config.text_strength = 0.5
        service_cls = Mock()
        with patch.object(factory, "OpenAIHttpTTSService", service_cls):
            factory.build_tts(
                config,
                api_key="test-key",
                base_url="http://localhost:8000/v1",
            )
        kwargs = service_cls.call_args.kwargs
        self.assertEqual(
            {key: kwargs[key] for key in (
                "stream", "lang", "level", "emotion", "strength", "text_strength"
            )},
            {
                "stream": True,
                "lang": "en",
                "level": 2,
                "emotion": "happy",
                "strength": 0.75,
                "text_strength": 0.5,
            },
        )

    async def test_build_tts_supports_legacy_test_double_signature(self):
        class LegacyTTS:
            def __init__(
                self, *, base_url, api_key, model, voice, sample_rate, speed
            ):
                self.base_url = base_url
                self.api_key = api_key
                self.model = model
                self.voice = voice
                self.sample_rate = sample_rate
                self.speed = speed

        config = self.config.tts.model_copy(deep=True)
        config.provider = "openai_http"
        with patch.object(factory, "OpenAIHttpTTSService", LegacyTTS):
            service = factory.build_tts(
                config,
                api_key="test-key",
                base_url="http://localhost:8000/v1",
            )
        self.assertEqual(service.base_url, "http://localhost:8000/v1")
        self.assertEqual(service.api_key, "test-key")

    async def test_mock_processor_order_and_user_vad(self):
        built = self.build()
        self.assertIsInstance(built.telemetry, TurnTelemetryProcessor)
        processors = self.processor_sequence(built)
        user = built.context_aggregator.user()
        assistant = built.context_aggregator.assistant()
        self.assertEqual(
            processors,
            [
                self.transport.input_processor,
                built.telemetry,
                self.stt,
                user,
                self.llm,
                self.tts,
                self.transport.output_processor,
                built.wobbler,
                assistant,
            ],
        )
        self.assertIs(user._params.vad_analyzer, self.vad)
        self.assertIs(user._params.user_turn_strategies, self.strategies)
        self.assertFalse(hasattr(self.transport.params, "vad_analyzer"))

    async def test_empty_user_turn_recovery_disabled_and_mute_toggle(self):
        from pipecat.turns.user_mute import AlwaysUserMuteStrategy

        # Default: empty-user-turn recovery is disabled, no mute strategies.
        built = self.build()
        params = built.context_aggregator.user()._params
        self.assertIsNone(params.empty_user_turn)
        self.assertEqual(params.user_mute_strategies, [])

        # mute_while_speaking wires Pipecat's AlwaysUserMuteStrategy.
        muted_config = self.config.model_copy(deep=True)
        muted_config.turn.mute_while_speaking = True
        built = self.build(config=muted_config)
        params = built.context_aggregator.user()._params
        self.assertEqual(len(params.user_mute_strategies), 1)
        self.assertIsInstance(params.user_mute_strategies[0], AlwaysUserMuteStrategy)
        self.assertIsNone(params.empty_user_turn)

    async def test_turn_bundle_post_output_processors_are_preserved(self):
        post_output = MarkerProcessor("duplex")
        bundle = SimpleNamespace(
            vad_analyzer=self.vad,
            user_turn_strategies=self.strategies,
            euphon=None,
            post_output_processors=[post_output],
        )
        built = self.build(turn_bundle=bundle)
        self.assertIn(post_output, self.processor_sequence(built))

    async def test_euphon_audio_is_immediately_after_output(self):
        euphon = FakeEuphon()
        built = self.build(euphon=euphon)
        processors = self.processor_sequence(built)
        output_index = processors.index(self.transport.output_processor)
        self.assertIs(processors[output_index + 1], euphon.audio_processor)
        self.assertIs(processors[output_index + 2], built.backchannel)
        self.assertIs(processors[output_index + 3], built.wobbler)
        self.assertIs(built.euphon, euphon)
        self.assertIsInstance(built.backchannel, BackchannelReactionProcessor)
        self.assertEqual(built.backchannel.on_nod, self.reachy.trigger_backchannel_nod)

    async def test_async_tools_wire_only_for_openai_llm(self):
        self.config.llm.provider = "openai"
        self.llm.register_function = Mock()
        manager = object()
        register = Mock()
        injector = Mock(return_value=MarkerProcessor("injector"))
        with (
            patch.object(factory, "register_async_tools", register),
            patch.object(factory, "NaturalPauseResultInjector", injector),
        ):
            built = self.build(
                enable_async_tools=True, job_manager=manager
            )
        register.assert_called_once_with(self.llm, manager, sleep_handler=ANY)
        injector.assert_called_once_with(manager, context=built.context)
        self.assertIs(built.job_manager, manager)
        self.assertIsNotNone(built.sleep_gate)
        self.assertIn(built.result_injector, self.processor_sequence(built))

        self.config.llm.provider = "mock"
        with patch.object(factory, "register_async_tools") as mock_register:
            mock_built = self.build(enable_async_tools=True)
        mock_register.assert_not_called()
        self.assertIsNone(mock_built.job_manager)
        self.assertIsNone(mock_built.sleep_gate)

    async def test_robot_motion_tools_wire_prompt_schema_and_handlers(self):
        config = self.config.model_copy(deep=True)
        config.llm.provider = "openai"
        config.robot.mode = "robot"
        config.attention.mode = "natural"
        config.attention.use_daemon_gaze = False
        config.attention.use_usb_camera_gaze = False
        config.attention.use_doa = False
        self.enable_motion_double()
        default_llm = MarkerProcessor("motion-llm")
        default_llm.register_function = Mock()
        default_llm.push_frame = AsyncMock()

        with (
            patch.object(
                factory,
                "RoomCueAnnotatorProcessor",
                Mock(return_value=MarkerProcessor("room-cue")),
            ),
            patch.object(
                factory,
                "SemanticIgnoreProcessor",
                Mock(return_value=MarkerProcessor("semantic-ignore")),
            ),
        ):
            built, llm_config = self.build_with_captured_llm(config, default_llm)

        self.assertIn(
            ROBOT_MOTION_TOOLS_INSTRUCTION, llm_config.system_prompt
        )
        motion_names = {"do_dance", "play_emotion", "play_peekaboo"}
        schema_names = {
            tool.name for tool in built.context.tools.standard_tools
        }
        self.assertTrue(motion_names <= schema_names)
        registrations = {
            call.args[0]
            for call in default_llm.register_function.call_args_list
        }
        self.assertTrue(motion_names <= registrations)

    async def test_mock_browser_config_does_not_enable_motion_tools(self):
        config = self.config.model_copy(deep=True)
        config.llm.provider = "openai"
        config.robot.mode = "mock"
        config.transport = "webrtc"
        self.enable_motion_double()
        default_llm = MarkerProcessor("browser-llm")
        default_llm.register_function = Mock()

        built, llm_config = self.build_with_captured_llm(config, default_llm)

        self.assertNotIn(
            ROBOT_MOTION_TOOLS_INSTRUCTION, llm_config.system_prompt
        )
        motion_names = {"do_dance", "play_emotion", "play_peekaboo"}
        schema_names = {
            tool.name for tool in built.context.tools.standard_tools
        }
        self.assertFalse(motion_names & schema_names)
        registrations = {
            call.args[0]
            for call in default_llm.register_function.call_args_list
        }
        self.assertFalse(motion_names & registrations)

    async def test_peekaboo_handler_moves_and_pushes_expression_and_speech(self):
        from tools.peekaboo_tool import PeekabooGame

        async def no_sleep(_duration):
            pass

        class FastPeekabooGame(PeekabooGame):
            def __init__(self, **kwargs):
                super().__init__(sleep_fn=no_sleep, **kwargs)

        config = self.config.model_copy(deep=True)
        config.llm.provider = "openai"
        config.robot.mode = "robot"
        self.enable_motion_double()
        default_llm = MarkerProcessor("peekaboo-llm")
        default_llm.register_function = Mock()
        default_llm.push_frame = AsyncMock()
        with patch.object(factory, "PeekabooGame", FastPeekabooGame):
            built, _ = self.build_with_captured_llm(config, default_llm)

        registrations = {
            call.args[0]: call.args[1]
            for call in default_llm.register_function.call_args_list
        }
        result_callback = AsyncMock()
        params = SimpleNamespace(
            arguments={"rounds": 1}, result_callback=result_callback
        )
        await registrations["play_peekaboo"](params)

        self.reachy.queue_peekaboo_hide.assert_called_once()
        self.reachy.queue_peekaboo_pop.assert_called_once()
        self.reachy.queue_peekaboo_neutral.assert_called_once()
        self.assertEqual(
            result_callback.await_args.args[0]["status"], "completed"
        )
        frames = [
            call.args[0] for call in default_llm.push_frame.await_args_list
        ]
        self.assertEqual(len(frames), 2)
        self.assertIsInstance(frames[0], TTSExpressionFrame)
        self.assertIn(frames[0].emotion, {"happy", "surprised"})
        self.assertEqual(frames[0].level, 1)
        self.assertIsInstance(frames[1], TTSSpeakFrame)
        self.assertTrue(frames[1].text)
        self.assertFalse(frames[1].append_to_context)

    async def test_default_openai_llm_advertises_background_web_search(self):
        self.config.llm.provider = "openai"
        self.config.tools.enabled = True
        original_prompt = self.config.llm.system_prompt
        default_llm = MarkerProcessor("default-llm")
        default_llm.register_function = Mock()
        captured = {}

        def capture_build(config, *, api_key, base_url):
            captured["config"] = config
            default_llm._settings = SimpleNamespace(
                system_instruction=config.system_prompt
            )
            return default_llm

        manager = SimpleNamespace(set_on_job_finished=Mock())
        with patch.object(factory, "build_llm", side_effect=capture_build):
            built = self.build(use_default_llm=True, job_manager=manager)

        self.assertIsNot(captured["config"], self.config.llm)
        self.assertEqual(self.config.llm.system_prompt, original_prompt)
        instruction = default_llm._settings.system_instruction
        self.assertEqual(instruction, captured["config"].system_prompt)
        self.assertIn("delegate_background_task", instruction)
        self.assertIn("live web search", instruction)
        delegate = next(
            tool
            for tool in built.context.tools.standard_tools
            if tool.name == "delegate_background_task"
        )
        self.assertIn("web search", delegate.description)

    async def test_expressive_tts_wires_instruction_and_processor_order(self):
        self.config.llm.provider = "openai"
        self.config.llm.system_prompt = "base prompt"
        self.config.tts.provider = "openai_http"
        self.config.tts.expressive_tags = True
        default_llm = MarkerProcessor("default-llm")
        sanitizer = MarkerProcessor("sanitizer")
        expression = MarkerProcessor("expression")
        captured = {}

        def capture_build(config, *, api_key, base_url):
            captured["config"] = config
            return default_llm

        with (
            patch.object(factory, "build_llm", side_effect=capture_build),
            patch.object(
                factory, "SpokenTextSanitizerProcessor",
                Mock(return_value=sanitizer),
            ),
            patch.object(
                factory, "TTSExpressionProcessor",
                Mock(return_value=expression),
            ) as expression_cls,
            patch.object(
                factory, "EXPRESSIVE_TTS_INSTRUCTION", "expressive instruction"
            ),
        ):
            built = self.build(use_default_llm=True)

        self.assertIs(built.tts_expression, expression)
        expression_cls.assert_called_once_with()
        processors = self.processor_sequence(built)
        self.assertIs(
            processors[processors.index(default_llm) + 1], sanitizer
        )
        self.assertIs(
            processors[processors.index(sanitizer) + 1], expression
        )
        self.assertIs(processors[processors.index(expression) + 1], self.tts)
        self.assertIn("expressive instruction", captured["config"].system_prompt)
        self.assertEqual(self.config.llm.system_prompt, "base prompt")

    async def test_expressive_tts_stays_disabled_without_activation(self):
        for llm_provider, expressive_tags in (("mock", True), ("openai", False)):
            with self.subTest(llm_provider=llm_provider, expressive_tags=expressive_tags):
                self.transport = DummyTransport()
                self.stt = MarkerProcessor("stt")
                self.tts = MarkerProcessor("tts")
                self.reachy = FakeReachyService()
                config = self.config.model_copy(deep=True)
                config.llm.provider = llm_provider
                config.tts.provider = "openai_http"
                config.tts.expressive_tags = expressive_tags
                captured = {}
                default_llm = MarkerProcessor("default-llm")

                def capture_build(config, *, api_key, base_url):
                    captured["config"] = config
                    return default_llm

                expression_cls = Mock()
                with (
                    patch.object(factory, "build_llm", side_effect=capture_build),
                    patch.object(factory, "TTSExpressionProcessor", expression_cls),
                    patch.object(
                        factory, "EXPRESSIVE_TTS_INSTRUCTION", "expressive instruction"
                    ),
                ):
                    built = self.build(config=config, use_default_llm=True)
                self.assertIsNone(built.tts_expression)
                expression_cls.assert_not_called()
                self.assertNotIn(
                    "expressive instruction", captured["config"].system_prompt
                )

    async def test_natural_mode_wires_room_cues_semantic_ignore_and_pruning(self):
        self.config.attention.mode = "natural"
        self.config.attention.use_usb_camera_gaze = True
        self.config.attention.use_doa = True
        self.config.robot.mode = "robot"
        self.config.llm.provider = "openai"
        self.config.tools.enabled = True
        self.config.llm.system_prompt = "original prompt"
        original_prompt = self.config.llm.system_prompt
        gaze_provider = object()
        doa_provider = object()
        room_cue = MarkerProcessor("room-cue")
        semantic_ignore = MarkerProcessor("semantic-ignore")
        default_llm = MarkerProcessor("default-llm")
        captured = {}

        def capture_build(config, *, api_key, base_url):
            captured["config"] = config
            return default_llm

        with (
            patch.object(
                factory, "RoomCueAnnotatorProcessor",
                Mock(return_value=room_cue),
            ) as room_cls,
            patch.object(
                factory, "SemanticIgnoreProcessor",
                Mock(return_value=semantic_ignore),
            ) as semantic_cls,
            patch.object(
                factory, "SEMANTIC_IGNORE_INSTRUCTION",
                "natural ignore instruction",
            ),
            patch.object(
                factory, "ASYNC_WEB_TOOLS_INSTRUCTION",
                "async tools instruction",
            ),
            patch.object(factory, "build_llm", side_effect=capture_build),
        ):
            built = self.build(
                use_default_llm=True,
                gaze_provider=gaze_provider,
                doa_provider=doa_provider,
            )

        processors = self.processor_sequence(built)
        self.assertIsNone(built.attention_gate)
        self.assertIs(built.room_cue_annotator, room_cue)
        self.assertIs(built.semantic_ignore, semantic_ignore)
        room_index = processors.index(room_cue)
        self.assertEqual(processors[room_index - 1], self.stt)
        self.assertIs(
            processors[room_index + 1], built.context_aggregator.user()
        )
        self.assertEqual(
            processors.index(semantic_ignore), processors.index(default_llm) + 1
        )
        self.assertLess(processors.index(semantic_ignore), processors.index(self.tts))
        room_cls.assert_called_once_with(
            gaze_provider=gaze_provider, doa_provider=doa_provider
        )
        prompt = captured["config"].system_prompt
        self.assertIsNot(captured["config"], self.config.llm)
        self.assertEqual(self.config.llm.system_prompt, original_prompt)
        self.assertIn(original_prompt, prompt)
        self.assertIn("natural ignore instruction", prompt)
        self.assertIn("async tools instruction", prompt)

        built.context.set_messages([
            {"role": "user", "content": "accepted"},
            {"role": "user", "content": "background TV"},
            {"role": "assistant", "content": "[IGNORE]"},
        ])
        semantic_cls.call_args.kwargs["on_turn_ignored"]()
        self.assertEqual(
            built.context.messages,
            [{"role": "user", "content": "accepted"}],
        )

    async def test_sleep_gate_sits_after_stt_and_toggles_reachy(self):
        # Natural-profile wiring: openai LLM, tools enabled, registerable LLM.
        self.config.attention.mode = "natural"
        self.config.attention.use_daemon_gaze = False
        self.config.robot.mode = "robot"
        self.config.llm.provider = "openai"
        self.config.tools.enabled = True
        self.config.tools.backend_provider = "mock"
        self.llm.register_function = Mock()
        room_cue = MarkerProcessor("room-cue")
        semantic_ignore = MarkerProcessor("semantic-ignore")
        manager = SimpleNamespace(cancel_all=AsyncMock())
        with (
            patch.object(
                factory, "RoomCueAnnotatorProcessor", Mock(return_value=room_cue)
            ),
            patch.object(
                factory, "SemanticIgnoreProcessor", Mock(return_value=semantic_ignore)
            ),
            patch.object(
                factory, "BackgroundJobManager", Mock(return_value=manager)
            ),
            patch.object(
                factory, "make_mock_slow_runner", Mock(return_value=object())
            ),
        ):
            built = self.build()

        processors = self.processor_sequence(built)
        self.assertIsInstance(built.sleep_gate, SleepGateProcessor)
        stt_index = processors.index(self.stt)
        # Sleep gating drops transcripts immediately after STT, before any
        # room-cue annotation or the user aggregator sees them.
        self.assertIs(processors[stt_index + 1], built.sleep_gate)
        self.assertIs(processors[stt_index + 2], room_cue)
        self.assertIs(processors[stt_index + 3], built.context_aggregator.user())
        self.assertIn(
            "go_to_sleep",
            {tool.name for tool in built.context.tools.standard_tools},
        )

        registrations = {
            call.args[0]: call for call in self.llm.register_function.call_args_list
        }
        self.assertIn("go_to_sleep", registrations)
        self.assertFalse(
            registrations["go_to_sleep"].kwargs["cancel_on_interruption"]
        )
        callback = AsyncMock()
        params = SimpleNamespace(arguments={}, result_callback=callback)
        await registrations["go_to_sleep"].args[1](params)
        self.assertEqual(callback.await_args.args[0]["status"], "sleeping")
        self.assertEqual(self.reachy.sleeping, [True])

        self.assertTrue(built.sleep_gate.wake_up())
        self.assertEqual(self.reachy.sleeping, [True, False])
        self.assertFalse(built.sleep_gate.wake_up())

    async def test_tools_config_auto_wires_schema_injector_and_cleanup(self):
        self.config.llm.provider = "openai"
        self.llm.register_function = Mock()
        self.config.tools.enabled = True
        self.config.tools.backend_provider = "mock"
        self.config.robot.camera_enabled = True
        manager = SimpleNamespace(cancel_all=AsyncMock())
        runner = object()
        manager_cls = Mock(return_value=manager)
        runner_factory = Mock(return_value=runner)
        register = Mock()
        injector = Mock(return_value=MarkerProcessor("injector"))
        with (
            patch.object(factory, "BackgroundJobManager", manager_cls),
            patch.object(factory, "make_mock_slow_runner", runner_factory),
            patch.object(factory, "register_async_tools", register),
            patch.object(factory, "NaturalPauseResultInjector", injector),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            built = self.build()

        manager_cls.assert_called_once_with(runner=runner)
        runner_factory.assert_called_once_with()
        self.assertIs(built.job_manager, manager)
        self.assertIsInstance(built.context.tools, ToolsSchema)
        self.assertEqual(built.context.messages, [])
        self.assertIn("describe_camera_view", {
            tool.name for tool in built.context.tools.standard_tools
        })
        register.assert_called_once_with(self.llm, manager, sleep_handler=ANY)
        injector.assert_called_once_with(manager, context=built.context)
        self.assertIn(built.result_injector, self.processor_sequence(built))
        self.assertFalse([
            warning for warning in caught
            if issubclass(warning.category, DeprecationWarning)
            and "LLMContext" in str(warning.message)
        ])

        built.runner = SimpleNamespace(add_workers=AsyncMock(), run=AsyncMock())
        await factory.run_built_pipeline(built)
        manager.cancel_all.assert_awaited_once()

    async def test_whisker_server_attaches_observer(self):
        self.config.debug.enable_whisker = True
        built = self.build(
            whisker_cls=FakeWhiskerServer, worker_cls=RecordingWorker
        )
        server = built.whisker_server
        self.assertIsInstance(server, FakeWhiskerServer)
        self.assertEqual((server.host, server.port), ("127.0.0.1", 9090))
        self.assertIs(server.worker, built.worker)
        self.assertIs(built.worker.observers[-1], server.observer)

    async def test_webrtc_rtvi_follows_transport_input(self):
        self.config.transport = "webrtc"
        built = self.build(rtvi_enabled=True)
        processors = self.processor_sequence(built)
        self.assertIsNotNone(built.rtvi)
        self.assertIs(processors[0], self.transport.input_processor)
        self.assertIs(processors[1], built.rtvi)
        self.assertIs(processors[2], built.telemetry)
        self.assertIs(processors[3], self.stt)

    async def test_attention_gate_order_and_daemon_gaze(self):
        self.config.attention.mode = "wake_or_gaze"
        self.config.attention.use_daemon_gaze = True
        self.config.robot.mode = "robot"
        gate = MarkerProcessor("attention")
        provider = object()
        provider_cls = Mock(return_value=provider)
        gate_cls = Mock(return_value=gate)
        with (
            patch.object(factory, "ReachyDaemonGazeProvider", provider_cls),
            patch.object(factory, "AttentionGateProcessor", gate_cls),
        ):
            built = self.build()
        processors = self.processor_sequence(built)
        self.assertIs(built.attention_gate, gate)
        self.assertIs(processors[processors.index(self.stt) + 1], gate)
        self.assertIs(
            processors[processors.index(gate) + 1],
            built.context_aggregator.user(),
        )
        provider_cls.assert_called_once_with(
            host=self.config.robot.host, port=self.config.robot.port
        )
        self.assertIs(gate_cls.call_args.kwargs["gaze_provider"], provider)

    async def test_attention_gate_does_not_connect_gaze_in_mock_mode(self):
        self.config.attention.mode = "wake_only"
        self.config.attention.use_daemon_gaze = True
        provider_cls = Mock()
        with (
            patch.object(factory, "ReachyDaemonGazeProvider", provider_cls),
            patch.object(
                factory, "AttentionGateProcessor", Mock(return_value=MarkerProcessor("gate"))
            ) as gate_cls,
        ):
            built = self.build()
        provider_cls.assert_not_called()
        self.assertIsNone(gate_cls.call_args.kwargs["gaze_provider"])
        self.assertIsNotNone(built.attention_gate)

    async def test_spoken_backchannel_order_and_mock_warmup(self):
        self.config.turn.spoken_backchannel = True
        self.config.turn.thinking_filler_enabled = True
        self.config.turn.thinking_delay_ms = 125.0
        built = self.build()
        processors = self.processor_sequence(built)
        spoken = built.spoken_backchannel
        self.assertIsInstance(spoken, SpokenBackchannelProcessor)
        output_index = processors.index(self.transport.output_processor)
        self.assertIs(processors[output_index - 1], spoken)
        self.assertIs(processors[output_index - 2], self.tts)
        self.assertTrue(spoken.enabled)
        self.assertTrue(spoken.thinking_filler_enabled)
        self.assertEqual(spoken.thinking_delay_ms, 125.0)
        self.assertEqual(len(spoken.clip_bank), 0)

        built.runner = SimpleNamespace(add_workers=AsyncMock(), run=AsyncMock())
        await factory.run_built_pipeline(built)
        self.assertEqual(len(spoken.clip_bank), 5)
        built.runner.run.assert_awaited_once()

    async def test_http_backchannel_warmup_uses_config_once(self):
        self.config.tts.provider = "openai_http"
        self.config.tts.base_url = "http://localhost:8000/v1"
        self.config.tts.voice = "test-voice"
        self.config.tts.model = "caesura-0-6b"
        self.config.tts.lang = "en"
        self.config.turn.spoken_backchannel = True
        bank = SimpleNamespace(warm_from_http_tts=AsyncMock())
        built = SimpleNamespace(
            spoken_backchannel=SimpleNamespace(clip_bank=bank),
            config=self.config,
            _environ={},
        )
        await factory._warm_spoken_backchannel(built)
        await factory._warm_spoken_backchannel(built)
        bank.warm_from_http_tts.assert_awaited_once()
        kwargs = bank.warm_from_http_tts.await_args.kwargs
        self.assertEqual(kwargs["base_url"], "http://localhost:8000/v1")
        self.assertEqual(kwargs["voice"], "test-voice")
        self.assertEqual(kwargs["lang"], "en")
        self.assertEqual(kwargs["level"], 0)
        self.assertIn("mm-hm", bank.warm_from_http_tts.await_args.args[0])

    async def test_attention_gate_wires_doa_for_robot(self):
        self.config.attention.mode = "wake_only"
        self.config.attention.use_daemon_gaze = False
        self.config.attention.use_doa = True
        self.config.robot.mode = "robot"
        provider = object()
        gate = MarkerProcessor("attention")
        provider_cls = Mock(return_value=provider)
        gate_cls = Mock(return_value=gate)
        with (
            patch.object(factory, "ReachyDoAProvider", provider_cls),
            patch.object(factory, "AttentionGateProcessor", gate_cls),
        ):
            built = self.build()
        provider_cls.assert_called_once_with()
        self.assertIs(gate_cls.call_args.kwargs["doa_provider"], provider)
        self.assertIs(built.attention_gate, gate)

    async def test_audio_filter_fallback_injection_and_attachment(self):
        self.assertIsNone(factory.build_audio_in_filter(self.config))
        self.config.audio_filter.provider = "rnnoise"
        missing_module = SimpleNamespace(RNNoise=None)
        with (
            patch.object(factory.importlib, "import_module", return_value=missing_module),
            patch.object(factory.logger, "warning") as warning,
        ):
            self.assertIsNone(factory.build_audio_in_filter(self.config))
        warning.assert_called_once()

        filter_instance = object()
        with patch.object(
            factory, "RNNoiseFilter", Mock(return_value=filter_instance)
        ) as filter_cls:
            self.assertIs(factory.build_audio_in_filter(self.config), filter_instance)
        filter_cls.assert_called_once_with()
        with patch.object(factory, "build_audio_in_filter", return_value=filter_instance):
            built = self.build()
        self.assertIs(self.transport.params.audio_in_filter, filter_instance)
        self.assertIs(built.audio_in_filter, filter_instance)


class EntrypointTests(unittest.IsolatedAsyncioTestCase):
    async def test_client_events_accept_direct_single_argument(self):
        transport = DummyTransport()
        transport._register_event_handler("on_client_connected")
        transport._register_event_handler("on_client_disconnected")
        service = FakeReachyService()
        wobbler = FakeWobbler(service)
        worker = SimpleNamespace(queue_frames=AsyncMock(), cancel=AsyncMock())
        built = SimpleNamespace(
            worker=worker, reachy_service=service, wobbler=wobbler
        )
        main._wire_transport_events(transport, built)
        await transport._event_handlers["on_client_connected"].handlers[0](None)
        await transport._event_handlers["on_client_disconnected"].handlers[0](None)
        self.assertEqual(worker.queue_frames.await_count, 1)
        worker.cancel.assert_awaited_once()
        self.assertEqual(wobbler.reset_count, 1)

    async def test_client_connected_waits_when_gate_active_or_context_empty(self):
        async def connect(built) -> AsyncMock:
            transport = DummyTransport()
            transport._register_event_handler("on_client_connected")
            worker = SimpleNamespace(queue_frames=AsyncMock(), cancel=AsyncMock())
            built.worker = worker
            main._wire_transport_events(transport, built)
            await transport._event_handlers["on_client_connected"].handlers[0](None)
            return worker.queue_frames

        # Attention gate active -> wait for wake-word/user speech.
        gated = SimpleNamespace(
            attention_gate=object(), context=SimpleNamespace(messages=[])
        )
        queue_frames = await connect(gated)
        queue_frames.assert_not_awaited()

        # Empty OpenAI-style context -> no empty-context hallucination kickoff.
        empty = SimpleNamespace(
            attention_gate=None, context=SimpleNamespace(messages=[])
        )
        queue_frames = await connect(empty)
        queue_frames.assert_not_awaited()

        # System-only context on a real LLM -> still waits for the user.
        system_only = SimpleNamespace(
            attention_gate=None,
            context=SimpleNamespace(messages=[{"role": "system", "content": "hi"}]),
        )
        queue_frames = await connect(system_only)
        queue_frames.assert_not_awaited()

        # Deterministic mock consumes its initial system message -> autostart.
        mock_built = SimpleNamespace(
            attention_gate=None,
            config=SimpleNamespace(llm=SimpleNamespace(provider="mock")),
            context=SimpleNamespace(
                messages=[{"role": "system", "content": "hi"}]
            ),
        )
        queue_frames = await connect(mock_built)
        self.assertEqual(queue_frames.await_count, 1)

    async def test_whisker_worker_is_added_before_run(self):
        runner = SimpleNamespace(add_workers=AsyncMock(), run=AsyncMock())
        server = object()
        worker = object()
        built = SimpleNamespace(
            whisker_server=server, runner=runner, worker=worker
        )
        await factory.run_built_pipeline(built)
        runner.add_workers.assert_awaited_once_with(worker, server)
        runner.run.assert_awaited_once_with()

    async def test_run_exports_telemetry_and_registers_single_worker(self):
        collector = Mock()
        export_path = Mock()
        runner = SimpleNamespace(add_workers=AsyncMock(), run=AsyncMock())
        worker = object()
        built = SimpleNamespace(
            worker=worker,
            whisker_server=None,
            runner=runner,
            telemetry=SimpleNamespace(collector=collector),
            config=SimpleNamespace(
                debug=SimpleNamespace(telemetry_dir="metrics")
            ),
        )
        with patch.object(factory, "Path") as path_type:
            path_type.return_value.__truediv__.return_value = export_path
            await factory.run_built_pipeline(built)
        runner.add_workers.assert_awaited_once_with(worker)
        runner.run.assert_awaited_once_with()
        collector.export_json.assert_called_once_with(export_path)
        export_path.parent.mkdir.assert_called_once_with(parents=True, exist_ok=True)

    async def test_run_built_pipeline_manages_gaze_provider_on_failure(self):
        for failure in (False, True):
            with self.subTest(failure=failure):
                gaze_provider = SimpleNamespace(start=Mock(), close=Mock())
                runner = SimpleNamespace(
                    add_workers=AsyncMock(),
                    run=AsyncMock(
                        side_effect=RuntimeError("stop") if failure else None
                    ),
                )
                built = SimpleNamespace(
                    worker=object(),
                    whisker_server=None,
                    runner=runner,
                    gaze_provider=gaze_provider,
                )
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "stop"):
                        await factory.run_built_pipeline(built)
                else:
                    await factory.run_built_pipeline(built)
                gaze_provider.start.assert_called_once_with()
                gaze_provider.close.assert_called_once_with()

    async def test_run_bot_disconnects_reachy_on_failure(self):
        service = FakeReachyService()
        built = SimpleNamespace(reachy_service=service)
        runner_args = SimpleNamespace(
            handle_sigint=False, pipeline_idle_timeout_secs=300.0, cli_args=None
        )
        with (
            patch.object(main.factory, "build_pipeline", return_value=built),
            patch.object(main, "_wire_transport_events"),
            patch.object(
                main.factory,
                "run_built_pipeline",
                AsyncMock(side_effect=RuntimeError("stop")),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                await main.run_bot(
                    DummyTransport(), runner_args, config=BotConfig()
                )
        self.assertTrue(service.disconnected)


class RunReachyPipewireTests(unittest.IsolatedAsyncioTestCase):
    """``media_backend == "pipewire"`` bypasses the SDK's GStreamer media."""

    @staticmethod
    def _loaders(service_cls, transport_cls, pipewire_cls=None):
        loaders = {
            "ReachyService": service_cls,
            "ReachyLocalTransport": transport_cls,
        }
        if pipewire_cls is not None:
            loaders["PipeWireReachyMedia"] = pipewire_cls
        return loaders

    async def test_pipewire_backend_uses_no_media_and_native_adapter(self):
        config = BotConfig()
        config.robot.media_backend = "pipewire"
        service = SimpleNamespace(
            connect=AsyncMock(return_value=True), disconnect=AsyncMock()
        )
        media = SimpleNamespace(close=Mock())
        transport = SimpleNamespace()
        built = SimpleNamespace(worker=SimpleNamespace())
        service_cls = Mock(return_value=service)
        pipewire_cls = Mock(return_value=media)
        transport_cls = Mock(return_value=transport)
        loaders = self._loaders(service_cls, transport_cls, pipewire_cls)
        with (
            patch.object(
                factory, "_load", side_effect=lambda name, *a, **k: loaders[name]
            ),
            patch.object(factory, "build_pipeline", return_value=built),
            patch.object(factory, "run_built_pipeline", AsyncMock()) as run_mock,
            patch.object(main, "_wire_transport_events"),
        ):
            await main.run_reachy(config, runner_args=None)

        service_cls.assert_called_once_with(
            mode=config.robot.mode,
            host=config.robot.host,
            port=config.robot.port,
            media_backend="no_media",
        )
        pipewire_cls.assert_called_once_with(
            sample_rate=16000, echo_duck_gain=0.0, echo_tail_ms=500.0
        )
        transport_cls.assert_called_once()
        self.assertIs(transport_cls.call_args.args[0], media)
        self.assertEqual(
            transport_cls.call_args.kwargs["input_sample_rate"],
            config.stt.sample_rate,
        )
        run_mock.assert_awaited_once_with(built)
        media.close.assert_called_once_with()
        service.disconnect.assert_awaited_once()

    async def test_pipewire_backend_forwards_configured_echo_duck_knobs(self):
        config = BotConfig()
        config.robot.media_backend = "pipewire"
        config.robot.echo_duck_gain = 1.0
        config.robot.echo_tail_ms = 150.0
        service = SimpleNamespace(
            connect=AsyncMock(return_value=True), disconnect=AsyncMock()
        )
        media = SimpleNamespace(close=Mock())
        transport = SimpleNamespace()
        built = SimpleNamespace(worker=SimpleNamespace())
        service_cls = Mock(return_value=service)
        pipewire_cls = Mock(return_value=media)
        transport_cls = Mock(return_value=transport)
        loaders = self._loaders(service_cls, transport_cls, pipewire_cls)
        with (
            patch.object(
                factory, "_load", side_effect=lambda name, *a, **k: loaders[name]
            ),
            patch.object(factory, "build_pipeline", return_value=built),
            patch.object(factory, "run_built_pipeline", AsyncMock()),
            patch.object(main, "_wire_transport_events"),
        ):
            await main.run_reachy(config, runner_args=None)

        pipewire_cls.assert_called_once_with(
            sample_rate=16000, echo_duck_gain=1.0, echo_tail_ms=150.0
        )

    async def test_pipewire_backend_cleans_up_when_pipeline_fails(self):
        config = BotConfig()
        config.robot.media_backend = "pipewire"
        service = SimpleNamespace(
            connect=AsyncMock(return_value=True), disconnect=AsyncMock()
        )
        media = SimpleNamespace(close=Mock())
        transport = SimpleNamespace()
        built = SimpleNamespace(worker=SimpleNamespace())
        service_cls = Mock(return_value=service)
        pipewire_cls = Mock(return_value=media)
        transport_cls = Mock(return_value=transport)
        loaders = self._loaders(service_cls, transport_cls, pipewire_cls)
        with (
            patch.object(
                factory, "_load", side_effect=lambda name, *a, **k: loaders[name]
            ),
            patch.object(factory, "build_pipeline", return_value=built),
            patch.object(
                factory,
                "run_built_pipeline",
                AsyncMock(side_effect=RuntimeError("stop")),
            ),
            patch.object(main, "_wire_transport_events"),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                await main.run_reachy(config, runner_args=None)

        media.close.assert_called_once_with()
        service.disconnect.assert_awaited_once()

    async def test_natural_reachy_shares_room_providers_and_closes(self):
        config = BotConfig()
        config.robot.mode = "robot"
        config.robot.media_backend = "local"
        config.robot.enable_gaze_tracking = True
        config.attention.mode = "natural"
        config.attention.use_usb_camera_gaze = True
        config.attention.use_doa = True
        gaze_provider = SimpleNamespace(close=Mock())
        doa_provider = object()
        media = object()
        service = SimpleNamespace(
            connect=AsyncMock(return_value=True),
            disconnect=AsyncMock(),
            robot=SimpleNamespace(media=media),
        )
        transport = SimpleNamespace()
        built = SimpleNamespace(worker=SimpleNamespace())
        service_cls = Mock(return_value=service)
        transport_cls = Mock(return_value=transport)
        loaders = self._loaders(service_cls, transport_cls)
        with (
            patch.object(
                factory, "_load", side_effect=lambda name, *a, **k: loaders[name]
            ),
            patch.object(
                factory, "_make_room_providers",
                return_value=(gaze_provider, doa_provider),
            ) as make_room,
            patch.object(factory, "build_pipeline", return_value=built) as build_mock,
            patch.object(factory, "run_built_pipeline", AsyncMock()),
            patch.object(main, "_wire_transport_events"),
        ):
            await main.run_reachy(config, runner_args=None)

        make_room.assert_called_once_with(config)
        service_cls.assert_called_once_with(
            mode=config.robot.mode,
            host=config.robot.host,
            port=config.robot.port,
            media_backend="local",
            enable_gaze_tracking=True,
            gaze_provider=gaze_provider,
            doa_provider=doa_provider,
        )
        self.assertIs(
            build_mock.call_args.kwargs["gaze_provider"], gaze_provider
        )
        self.assertIs(build_mock.call_args.kwargs["doa_provider"], doa_provider)
        gaze_provider.close.assert_called_once_with()
        service.disconnect.assert_awaited_once()

    async def test_non_pipewire_backend_keeps_sdk_media_unchanged(self):
        config = BotConfig()
        config.robot.media_backend = "local"
        media_manager = object()
        service = SimpleNamespace(
            connect=AsyncMock(return_value=True),
            disconnect=AsyncMock(),
            robot=SimpleNamespace(media=media_manager),
        )
        transport = SimpleNamespace()
        built = SimpleNamespace(worker=SimpleNamespace())
        service_cls = Mock(return_value=service)
        transport_cls = Mock(return_value=transport)
        # No "PipeWireReachyMedia" entry: the loader would raise KeyError if
        # the native adapter were requested for a non-PipeWire backend.
        loaders = self._loaders(service_cls, transport_cls)
        with (
            patch.object(
                factory, "_load", side_effect=lambda name, *a, **k: loaders[name]
            ),
            patch.object(factory, "build_pipeline", return_value=built),
            patch.object(factory, "run_built_pipeline", AsyncMock()),
            patch.object(main, "_wire_transport_events"),
        ):
            await main.run_reachy(config, runner_args=None)

        service_cls.assert_called_once_with(
            mode=config.robot.mode,
            host=config.robot.host,
            port=config.robot.port,
            media_backend="local",
        )
        self.assertIs(transport_cls.call_args.args[0], media_manager)
        service.disconnect.assert_awaited_once()


class CommandLineTests(unittest.TestCase):
    def clean_environment(self):
        bot_dir = Path(__file__).resolve().parents[1]
        return {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": str(bot_dir),
        }

    def test_main_imports_with_zero_environment(self):
        bot_dir = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-c", "import main; assert callable(main.bot)"],
            cwd=bot_dir.parent,
            env=self.clean_environment(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_help_exits_zero_with_zero_environment(self):
        bot_dir = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, str(bot_dir / "main.py"), "--help"],
            cwd=bot_dir.parent,
            env=self.clean_environment(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--profile", result.stdout)
        self.assertIn("--reachy-audio", result.stdout)

    def test_browser_params_are_audio_only_without_vad(self):
        params = main.transport_params["webrtc"]()
        self.assertTrue(params.audio_in_enabled)
        self.assertTrue(params.audio_out_enabled)
        self.assertFalse(params.video_in_enabled)
        self.assertFalse(hasattr(params, "vad_analyzer"))

    def test_custom_cli_flags_parse(self):
        args = main.create_parser().parse_args(
            ["--profile", "mock", "--reachy-audio"]
        )
        self.assertEqual(args.profile, "mock")
        self.assertTrue(args.reachy_audio)


if __name__ == "__main__":
    unittest.main()
