"""Unit tests for bot/config.py — YAML profiles, env overrides, key resolution."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from pydantic import ValidationError

import config as cfg

PROFILES_DIR = Path(cfg.PROFILES_DIR)
ALL_PROFILE_NAMES = [
    "mock",
    "local_fast",
    "euphon",
    "smart_turn",
    "duplexturn",
    "robot",
    "conference",
    "natural",
]


class TestListProfiles(unittest.TestCase):
    def test_list_profiles_finds_all_eight(self):
        names = cfg.list_profiles()
        self.assertEqual(sorted(names), sorted(ALL_PROFILE_NAMES))

    def test_list_profiles_missing_dir_returns_empty(self):
        self.assertEqual(cfg.list_profiles(Path("/nonexistent/profiles")), [])


class TestLoadProfiles(unittest.TestCase):
    def test_every_profile_loads(self):
        for name in ALL_PROFILE_NAMES:
            with self.subTest(profile=name):
                loaded = cfg.load_config(profile=name, environ={})
                self.assertEqual(loaded.profile, name)
                self.assertIsInstance(loaded, cfg.BotConfig)

    def test_default_profile_is_mock(self):
        loaded = cfg.load_config(environ={})
        self.assertEqual(loaded.profile, "mock")
        self.assertEqual(loaded.stt.provider, "mock")
        self.assertEqual(loaded.tts.provider, "mock")
        self.assertEqual(loaded.llm.provider, "mock")
        self.assertEqual(loaded.turn.detector, "silero")
        self.assertEqual(loaded.attention.mode, "open")
        self.assertEqual(loaded.audio_filter.provider, "none")
        self.assertEqual(loaded.robot.mode, "mock")
        self.assertEqual(loaded.transport, "webrtc")
        self.assertFalse(loaded.tools.enabled)
        self.assertEqual(loaded.tools.backend_provider, "mock")

    def test_bot_profile_env_selects_profile(self):
        loaded = cfg.load_config(environ={"BOT_PROFILE": "euphon"})
        self.assertEqual(loaded.profile, "euphon")

    def test_hyphen_normalization(self):
        hyphen = cfg.load_config(profile="local-fast", environ={})
        underscore = cfg.load_config(profile="local_fast", environ={})
        self.assertEqual(hyphen, underscore)
        self.assertEqual(hyphen.profile, "local_fast")

    def test_missing_profile_raises(self):
        with self.assertRaises(FileNotFoundError):
            cfg.load_config(profile="does_not_exist", environ={})

    def test_explicit_config_path_wins(self):
        path = PROFILES_DIR / "mock.yaml"
        loaded = cfg.load_config(profile="robot", config_path=path, environ={})
        self.assertEqual(loaded.profile, "robot")  # profile label kept
        self.assertEqual(loaded.stt.provider, "mock")  # mock.yaml content

    def test_profile_specific_values(self):
        lf = cfg.load_config(profile="local_fast", environ={})
        self.assertEqual(lf.stt.provider, "openai_http")
        self.assertEqual(lf.stt.model, "nemotron-3-5-asr-0-6b")
        self.assertEqual(lf.tts.provider, "openai_http")
        self.assertEqual(lf.tts.model, "caesura-0-6b")
        self.assertEqual(lf.tts.voice, "grace")
        self.assertEqual(lf.llm.provider, "openai")
        self.assertEqual(lf.llm.model, "qwen4-35b-a3b")
        self.assertEqual(lf.llm.reasoning_effort, "none")
        self.assertFalse(lf.llm.enable_thinking)
        self.assertEqual(lf.turn.detector, "euphon")
        self.assertEqual(lf.turn.vad_confidence, 0.65)
        self.assertEqual(lf.turn.vad_start_secs, 0.18)
        self.assertEqual(lf.turn.vad_stop_secs, 0.25)
        self.assertEqual(lf.turn.vad_min_volume, 0.0)
        self.assertTrue(lf.tools.enabled)
        self.assertEqual(lf.tools.backend_provider, "openai")
        self.assertEqual(lf.tools.backend_model, "mistral-5-nano-95b-a7b")
        self.assertIsNone(lf.tools.backend_base_url)
        self.assertEqual(lf.tools.backend_reasoning_effort, "medium")
        self.assertTrue(lf.tools.enable_web_search)

        st = cfg.load_config(profile="smart_turn", environ={})
        self.assertEqual(st.turn.detector, "smart_turn")
        # Fair A/B: audio + LLM identical to euphon profile.
        eup = cfg.load_config(profile="euphon", environ={})
        self.assertEqual(st.stt, eup.stt)
        self.assertEqual(st.tts, eup.tts)
        self.assertEqual(st.llm, eup.llm)

        dt = cfg.load_config(profile="duplexturn", environ={})
        self.assertEqual(dt.turn.detector, "duplexturn_nano")
        self.assertEqual(dt.stt, eup.stt)
        self.assertEqual(dt.tts, eup.tts)
        self.assertEqual(dt.llm, eup.llm)

        rb = cfg.load_config(profile="robot", environ={})
        self.assertEqual(rb.robot.mode, "robot")
        self.assertEqual(rb.robot.audio_mode, "reachy")
        self.assertEqual(rb.robot.media_backend, "local")
        self.assertEqual(rb.transport, "reachy_local")
        self.assertEqual(rb.turn.detector, "euphon")
        self.assertTrue(rb.tools.enabled)

        cf = cfg.load_config(profile="conference", environ={})
        # Conference swaps in the far-field qwen3-asr STT; TTS/LLM stay on
        # the fast stack shared with local_fast.
        self.assertEqual(cf.stt.model, "qwen3-asr-1-7b")
        self.assertEqual(cf.tts, lf.tts)
        self.assertEqual(cf.llm, lf.llm)
        self.assertEqual(cf.turn.detector, "euphon")
        self.assertEqual(cf.turn.vad_min_volume, 0.0)
        self.assertEqual(cf.turn.vad_confidence, 0.65)
        self.assertEqual(cf.turn.vad_start_secs, 0.18)
        self.assertTrue(cf.tools.enabled)
        self.assertEqual(cf.tools.backend_model, "mistral-5-nano-95b-a7b")
        # Conference extras: RNNoise filtering + attention gating + real robot.
        self.assertEqual(cf.audio_filter.provider, "rnnoise")
        self.assertEqual(cf.attention.mode, "conference")
        self.assertEqual(cf.attention.engagement_window_secs, 20.0)
        self.assertTrue(cf.attention.use_daemon_gaze)
        self.assertEqual(cf.robot.mode, "robot")
        self.assertEqual(cf.robot.audio_mode, "reachy")
        self.assertEqual(cf.robot.media_backend, "local")
        self.assertEqual(cf.transport, "reachy_local")

    def test_natural_profile_fields(self):
        nat = cfg.load_config(profile="natural", environ={})
        self.assertEqual(nat.profile, "natural")
        self.assertEqual(nat.transport, "reachy_local")
        self.assertEqual(nat.stt.provider, "openai_http")
        self.assertEqual(nat.stt.model, "qwen3-asr-1-7b")
        self.assertEqual(nat.tts.model, "caesura-0-6b")
        self.assertEqual(nat.llm.model, "qwen4-35b-a3b")
        self.assertEqual(nat.turn.detector, "euphon")
        self.assertTrue(nat.turn.spoken_backchannel)
        self.assertTrue(nat.turn.thinking_filler_enabled)
        self.assertEqual(nat.attention.mode, "natural")
        self.assertFalse(nat.attention.use_daemon_gaze)
        self.assertTrue(nat.attention.use_usb_camera_gaze)
        self.assertTrue(nat.attention.use_doa)
        self.assertEqual(nat.attention.engagement_window_secs, 20.0)
        self.assertEqual(nat.robot.mode, "robot")
        self.assertEqual(nat.robot.audio_mode, "reachy")
        self.assertEqual(nat.robot.media_backend, "pipewire")
        self.assertEqual(nat.robot.echo_duck_gain, 1.0)
        self.assertEqual(nat.robot.echo_tail_ms, 500.0)
        self.assertTrue(nat.robot.enable_gaze_tracking)
        self.assertFalse(nat.debug.enable_whisker)
        self.assertTrue(nat.tools.enabled)
        self.assertEqual(nat.tools.backend_model, "mistral-5-nano-95b-a7b")
        self.assertTrue(nat.tools.enable_web_search)

    def test_no_profile_hardcodes_base_url(self):
        for name in ALL_PROFILE_NAMES:
            loaded = cfg.load_config(profile=name, environ={})
            self.assertIsNone(loaded.stt.base_url, name)
            self.assertIsNone(loaded.tts.base_url, name)
            self.assertIsNone(loaded.llm.base_url, name)


class TestEnvOverrides(unittest.TestCase):
    def test_openai_base_url_fills_nulls(self):
        env = {"OPENAI_BASE_URL": "http://localhost:9999/v1"}
        loaded = cfg.load_config(profile="mock", environ=env)
        self.assertEqual(loaded.stt.base_url, "http://localhost:9999/v1")
        self.assertEqual(loaded.tts.base_url, "http://localhost:9999/v1")
        self.assertEqual(loaded.llm.base_url, "http://localhost:9999/v1")
        self.assertEqual(loaded.tools.backend_base_url, "http://localhost:9999/v1")

    def test_openai_base_url_does_not_override_explicit(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "explicit.yaml"
            path.write_text(
                yaml.safe_dump(
                    {
                        "stt": {"base_url": "http://explicit.example/v1"},
                        "tools": {
                            "backend_base_url": "http://tools-explicit.example/v1"
                        },
                    }
                )
            )
            env = {"OPENAI_BASE_URL": "http://env.example/v1"}
            loaded = cfg.load_config(config_path=path, environ=env)
            self.assertEqual(loaded.stt.base_url, "http://explicit.example/v1")
            self.assertEqual(
                loaded.tools.backend_base_url, "http://tools-explicit.example/v1"
            )

    def test_provider_model_voice_overrides(self):
        env = {
            "BOT_STT_PROVIDER": "moonshine",
            "BOT_STT_MODEL": "tiny-en",
            "BOT_TTS_PROVIDER": "kokoro",
            "BOT_TTS_MODEL": "kokoro-model",
            "BOT_TTS_VOICE": "af_heart",
            "BOT_LLM_PROVIDER": "openai",
            "BOT_LLM_MODEL": "some-model",
            "BOT_LLM_REASONING_EFFORT": "high",
            "BOT_TURN_DETECTOR": "smart_turn",
            "BOT_TRANSPORT": "reachy_local",
        }
        loaded = cfg.load_config(profile="mock", environ=env)
        self.assertEqual(loaded.stt.provider, "moonshine")
        self.assertEqual(loaded.stt.model, "tiny-en")
        self.assertEqual(loaded.tts.provider, "kokoro")
        self.assertEqual(loaded.tts.model, "kokoro-model")
        self.assertEqual(loaded.tts.voice, "af_heart")
        self.assertEqual(loaded.llm.provider, "openai")
        self.assertEqual(loaded.llm.model, "some-model")
        self.assertEqual(loaded.llm.reasoning_effort, "high")
        self.assertEqual(loaded.turn.detector, "smart_turn")
        self.assertEqual(loaded.transport, "reachy_local")

    def test_spoken_backchannel_and_doa_env_overrides(self):
        loaded = cfg.load_config(
            profile="mock",
            environ={
                "BOT_SPOKEN_BACKCHANNEL": "1",
                "BOT_THINKING_FILLER": "true",
                "BOT_ATTENTION_USE_DOA": "yes",
            },
        )
        self.assertTrue(loaded.turn.spoken_backchannel)
        self.assertTrue(loaded.turn.thinking_filler_enabled)
        self.assertTrue(loaded.attention.use_doa)

        loaded = cfg.load_config(
            profile="mock",
            environ={
                "BOT_SPOKEN_BACKCHANNEL": "off",
                "BOT_THINKING_FILLER": "0",
                "BOT_ATTENTION_USE_DOA": "false",
            },
        )
        self.assertFalse(loaded.turn.spoken_backchannel)
        self.assertFalse(loaded.turn.thinking_filler_enabled)
        self.assertFalse(loaded.attention.use_doa)
        with self.assertRaises(ValueError):
            cfg.load_config(
                profile="mock", environ={"BOT_SPOKEN_BACKCHANNEL": "maybe"}
            )

    def test_gaze_camera_env_overrides(self):
        loaded = cfg.load_config(profile="mock", environ={})
        self.assertFalse(loaded.attention.use_usb_camera_gaze)
        self.assertFalse(loaded.robot.enable_gaze_tracking)

        loaded = cfg.load_config(
            profile="mock",
            environ={"BOT_CAMERA_GAZE": "1", "BOT_GAZE_TRACKING": "1"},
        )
        self.assertTrue(loaded.attention.use_usb_camera_gaze)
        self.assertTrue(loaded.robot.enable_gaze_tracking)

        # REACHY_GAZE_TRACKING works with either prefix and can turn it off.
        loaded = cfg.load_config(
            profile="mock", environ={"REACHY_GAZE_TRACKING": "true"}
        )
        self.assertTrue(loaded.robot.enable_gaze_tracking)
        loaded = cfg.load_config(
            profile="mock",
            environ={"BOT_GAZE_TRACKING": "1", "REACHY_GAZE_TRACKING": "0"},
        )
        self.assertFalse(loaded.robot.enable_gaze_tracking)
        with self.assertRaises(ValueError):
            cfg.load_config(
                profile="mock", environ={"BOT_CAMERA_GAZE": "maybe"}
            )
        with self.assertRaises(ValueError):
            cfg.load_config(
                profile="mock", environ={"REACHY_GAZE_TRACKING": "maybe"}
            )

    def test_natural_profile_defaults_respect_env(self):
        loaded = cfg.load_config(
            profile="natural",
            environ={"BOT_CAMERA_GAZE": "0", "REACHY_GAZE_TRACKING": "false"},
        )
        self.assertFalse(loaded.attention.use_usb_camera_gaze)
        self.assertFalse(loaded.robot.enable_gaze_tracking)

    def test_mute_while_speaking_env_override(self):
        loaded = cfg.load_config(profile="mock", environ={})
        self.assertFalse(loaded.turn.mute_while_speaking)

        loaded = cfg.load_config(
            profile="mock", environ={"BOT_MUTE_WHILE_SPEAKING": "1"}
        )
        self.assertTrue(loaded.turn.mute_while_speaking)

        loaded = cfg.load_config(
            profile="mock", environ={"BOT_MUTE_WHILE_SPEAKING": "0"}
        )
        self.assertFalse(loaded.turn.mute_while_speaking)

    def test_reachy_and_whisker_overrides(self):
        env = {
            "REACHY_MODE": "robot",
            "REACHY_AUDIO_MODE": "reachy",
            "REACHY_HOST": "192.0.2.44",
            "REACHY_PORT": "8123",
            "ENABLE_WHISKER": "1",
            "WHISKER_PORT": "9191",
        }
        loaded = cfg.load_config(profile="mock", environ=env)
        self.assertEqual(loaded.robot.mode, "robot")
        self.assertEqual(loaded.robot.audio_mode, "reachy")
        self.assertEqual(loaded.robot.host, "192.0.2.44")
        self.assertEqual(loaded.robot.port, 8123)
        self.assertTrue(loaded.debug.enable_whisker)
        self.assertEqual(loaded.debug.whisker_port, 9191)

    def test_reachy_media_backend_override(self):
        loaded = cfg.load_config(
            profile="robot", environ={"REACHY_MEDIA_BACKEND": "default"}
        )
        self.assertEqual(loaded.robot.media_backend, "default")

        # Empty values leave the robot profile's local backend untouched.
        loaded = cfg.load_config(
            profile="robot", environ={"REACHY_MEDIA_BACKEND": "   "}
        )
        self.assertEqual(loaded.robot.media_backend, "local")

    def test_reachy_echo_duck_defaults(self):
        loaded = cfg.load_config(profile="mock", environ={})
        self.assertEqual(loaded.robot.echo_duck_gain, 0.0)
        self.assertEqual(loaded.robot.echo_tail_ms, 500.0)

    def test_reachy_echo_duck_env_overrides(self):
        loaded = cfg.load_config(
            profile="mock",
            environ={
                "REACHY_ECHO_DUCK_GAIN": "1.0",
                "REACHY_ECHO_TAIL_MS": "150",
            },
        )
        self.assertEqual(loaded.robot.echo_duck_gain, 1.0)
        self.assertEqual(loaded.robot.echo_tail_ms, 150.0)

    def test_reachy_echo_duck_empty_env_ignored(self):
        loaded = cfg.load_config(
            profile="mock",
            environ={"REACHY_ECHO_DUCK_GAIN": "", "REACHY_ECHO_TAIL_MS": "  "},
        )
        self.assertEqual(loaded.robot.echo_duck_gain, 0.0)
        self.assertEqual(loaded.robot.echo_tail_ms, 500.0)

    def test_enable_whisker_false_variants(self):
        for value in ("0", "false", "no", "off", "FALSE"):
            loaded = cfg.load_config(profile="mock", environ={"ENABLE_WHISKER": value})
            self.assertFalse(loaded.debug.enable_whisker, value)

    def test_enable_whisker_invalid_raises(self):
        with self.assertRaises(ValueError):
            cfg.load_config(profile="mock", environ={"ENABLE_WHISKER": "maybe"})

    def test_empty_env_values_are_ignored(self):
        env = {
            "BOT_STT_MODEL": "",
            "BOT_TTS_VOICE": "   ",
            "REACHY_PORT": "",
            "OPENAI_BASE_URL": "",
        }
        loaded = cfg.load_config(profile="mock", environ=env)
        self.assertEqual(loaded.stt.model, "nemotron-3-5-asr-0-6b")
        self.assertEqual(loaded.tts.voice, "grace")
        self.assertEqual(loaded.robot.port, 8000)
        self.assertIsNone(loaded.stt.base_url)

    def test_tools_and_vad_env_overrides(self):
        env = {
            "BOT_TOOLS_ENABLED": "true",
            "BOT_BACKEND_LLM_MODEL": "backend-model-x",
            "BOT_BACKEND_REASONING_EFFORT": "high",
            "BOT_VAD_MIN_VOLUME": "0.4",
            "BOT_VAD_CONFIDENCE": "0.85",
            "BOT_VAD_START_SECS": "0.35",
        }
        loaded = cfg.load_config(profile="mock", environ=env)
        self.assertTrue(loaded.tools.enabled)
        self.assertEqual(loaded.tools.backend_model, "backend-model-x")
        self.assertEqual(loaded.tools.backend_reasoning_effort, "high")
        self.assertEqual(loaded.turn.vad_min_volume, 0.4)
        self.assertEqual(loaded.turn.vad_confidence, 0.85)
        self.assertEqual(loaded.turn.vad_start_secs, 0.35)

    def test_attention_and_audio_filter_env_overrides(self):
        env = {
            "BOT_ATTENTION_MODE": "wake_only",
            "BOT_AUDIO_FILTER": "rnnoise",
            "BOT_ENGAGEMENT_WINDOW_SECS": "12.5",
        }
        loaded = cfg.load_config(profile="mock", environ=env)
        self.assertEqual(loaded.attention.mode, "wake_only")
        self.assertEqual(loaded.audio_filter.provider, "rnnoise")
        self.assertEqual(loaded.attention.engagement_window_secs, 12.5)

    def test_attention_and_audio_filter_overrides_win_over_profile(self):
        loaded = cfg.load_config(
            profile="conference",
            environ={
                "BOT_ATTENTION_MODE": "open",
                "BOT_AUDIO_FILTER": "none",
            },
        )
        self.assertEqual(loaded.attention.mode, "open")
        self.assertEqual(loaded.audio_filter.provider, "none")

    def test_invalid_attention_and_filter_env_overrides_raise(self):
        with self.assertRaises(ValidationError):
            cfg.load_config(
                profile="mock", environ={"BOT_ATTENTION_MODE": "telepathy"}
            )
        with self.assertRaises(ValidationError):
            cfg.load_config(
                profile="mock", environ={"BOT_AUDIO_FILTER": "democratis"}
            )
        with self.assertRaises(ValueError):
            cfg.load_config(
                profile="mock", environ={"BOT_ENGAGEMENT_WINDOW_SECS": "soon"}
            )

    def test_bot_tools_enabled_false_and_invalid(self):
        loaded = cfg.load_config(
            profile="local_fast", environ={"BOT_TOOLS_ENABLED": "off"}
        )
        self.assertFalse(loaded.tools.enabled)
        with self.assertRaises(ValueError):
            cfg.load_config(
                profile="mock", environ={"BOT_TOOLS_ENABLED": "maybe"}
            )

    def test_moonshine_provider_normalizes_foreign_model(self):
        # robot.yaml ships the OpenAI-compatible ASR model; switching the
        # provider alone must not leave Moonshine with that name.
        loaded = cfg.load_config(
            profile="robot", environ={"BOT_STT_PROVIDER": "moonshine"}
        )
        self.assertEqual(loaded.stt.provider, "moonshine")
        self.assertEqual(loaded.stt.model, "base")

    def test_moonshine_explicit_model_is_preserved(self):
        loaded = cfg.load_config(
            profile="robot",
            environ={"BOT_STT_PROVIDER": "moonshine", "BOT_STT_MODEL": "tiny"},
        )
        self.assertEqual(loaded.stt.provider, "moonshine")
        self.assertEqual(loaded.stt.model, "tiny")

    def test_moonshine_namespaced_model_is_preserved(self):
        loaded = cfg.load_config(
            profile="robot",
            environ={
                "BOT_STT_PROVIDER": "moonshine",
                "BOT_STT_MODEL": "moonshine/small",
            },
        )
        self.assertEqual(loaded.stt.model, "moonshine/small")


class TestNewDefaults(unittest.TestCase):
    def test_llm_defaults_zero_reasoning(self):
        defaults = cfg.LLMConfig()
        self.assertEqual(defaults.model, "qwen4-35b-a3b")
        self.assertEqual(defaults.reasoning_effort, "none")
        self.assertFalse(defaults.enable_thinking)

    def test_turn_defaults_match_live_euphon_calibration(self):
        turn = cfg.TurnConfig()
        self.assertEqual(turn.vad_min_volume, 0.0)
        self.assertEqual(turn.vad_confidence, 0.65)
        self.assertEqual(turn.vad_start_secs, 0.18)
        self.assertEqual(turn.vad_stop_secs, 0.25)
        self.assertFalse(turn.spoken_backchannel)
        self.assertFalse(turn.thinking_filler_enabled)
        self.assertEqual(turn.thinking_delay_ms, 750.0)

    def test_attention_defaults(self):
        attention = cfg.AttentionConfig()
        self.assertEqual(attention.mode, "open")
        self.assertEqual(
            attention.wake_names,
            [
                "reachy",
                "hey reachy",
                "riki",
                "ricky",
                "richie",
                "ritchie",
                "richy",
                "reiki",
                "reechy",
                "reach you",
            ],
        )
        self.assertEqual(attention.engagement_window_secs, 20.0)
        self.assertTrue(attention.use_daemon_gaze)
        self.assertFalse(attention.use_doa)
        self.assertEqual(cfg.BotConfig().attention, attention)

    def test_audio_filter_defaults(self):
        audio_filter = cfg.AudioFilterConfig()
        self.assertEqual(audio_filter.provider, "none")
        self.assertEqual(cfg.BotConfig().audio_filter, audio_filter)

    def test_tools_defaults(self):
        tools = cfg.ToolsConfig()
        self.assertFalse(tools.enabled)
        self.assertEqual(tools.backend_provider, "openai")
        self.assertEqual(tools.backend_model, "mistral-5-nano-95b-a7b")
        self.assertIsNone(tools.backend_base_url)
        self.assertEqual(tools.backend_api_key_env, "OPENAI_API_KEY")
        self.assertEqual(tools.backend_reasoning_effort, "medium")
        self.assertTrue(tools.enable_web_search)
        self.assertEqual(tools.timeout_s, 45.0)
        self.assertEqual(cfg.BotConfig().tools, tools)


class TestTTSConfigCaesuraDefaults(unittest.TestCase):
    """Caesura 0.6B (v1.3) is the default TTS backend across profiles."""

    def test_tts_config_defaults(self):
        tts = cfg.TTSConfig()
        self.assertEqual(tts.model, "caesura-0-6b")
        self.assertEqual(tts.voice, "grace")
        self.assertEqual(tts.sample_rate, 24000)
        self.assertEqual(tts.speed, 1.0)
        self.assertTrue(tts.stream)
        self.assertEqual(tts.lang, "en")
        self.assertEqual(tts.level, 0)
        self.assertIsNone(tts.emotion)
        self.assertEqual(tts.strength, 1.8)
        self.assertEqual(tts.text_strength, 2.0)
        self.assertTrue(tts.expressive_tags)
        self.assertEqual(cfg.BotConfig().tts, tts)

    def test_live_profiles_all_use_caesura(self):
        live = [
            "natural",
            "robot",
            "conference",
            "local_fast",
            "euphon",
            "smart_turn",
            "duplexturn",
        ]
        for name in live:
            with self.subTest(profile=name):
                tts = cfg.load_config(profile=name, environ={}).tts
                self.assertEqual(tts.model, "caesura-0-6b", name)
                self.assertEqual(tts.voice, "grace", name)
                self.assertTrue(tts.stream, name)
                self.assertEqual(tts.lang, "en", name)
                self.assertEqual(tts.level, 0, name)
                self.assertEqual(tts.strength, 1.8, name)
                self.assertEqual(tts.text_strength, 2.0, name)
                self.assertTrue(tts.expressive_tags, name)
                self.assertIsNone(tts.base_url, name)

    def test_mock_profile_stays_on_mock_tts(self):
        tts = cfg.load_config(profile="mock", environ={}).tts
        self.assertEqual(tts.provider, "mock")
        self.assertEqual(tts.model, "phonon-31m")

    def test_level_bounds_are_validated(self):
        for good in (0, 1, 2):
            self.assertEqual(cfg.TTSConfig(level=good).level, good)
        self.assertIsNone(cfg.TTSConfig(level=None).level)
        with self.assertRaises(ValidationError):
            cfg.TTSConfig(level=3)  # type: ignore[call-arg]
        with self.assertRaises(ValidationError):
            cfg.TTSConfig(level=-1)  # type: ignore[call-arg]

    def test_invalid_emotion_rejected(self):
        with self.assertRaises(ValidationError):
            cfg.TTSConfig(emotion="ecstatic")  # type: ignore[call-arg]
        for good in ("happy", "sad", "angry", "surprised", "fearful"):
            self.assertEqual(cfg.TTSConfig(emotion=good).emotion, good)

    def test_caesura_env_overrides(self):
        env = {
            "BOT_TTS_STREAM": "false",
            "BOT_TTS_LANG": "de",
            "BOT_TTS_LEVEL": "2",
            "BOT_TTS_EMOTION": "happy",
            "BOT_TTS_STRENGTH": "0.8",
            "BOT_TTS_TEXT_STRENGTH": "1.2",
            "BOT_TTS_EXPRESSIVE_TAGS": "0",
        }
        loaded = cfg.load_config(profile="natural", environ=env)
        self.assertFalse(loaded.tts.stream)
        self.assertEqual(loaded.tts.lang, "de")
        self.assertEqual(loaded.tts.level, 2)
        self.assertEqual(loaded.tts.emotion, "happy")
        self.assertEqual(loaded.tts.strength, 0.8)
        self.assertEqual(loaded.tts.text_strength, 1.2)
        self.assertFalse(loaded.tts.expressive_tags)

    def test_caesura_env_auto_none_sentinels(self):
        loaded = cfg.load_config(
            profile="natural",
            environ={
                "BOT_TTS_LANG": "auto",
                "BOT_TTS_EMOTION": "none",
                "BOT_TTS_LEVEL": "none",
            },
        )
        self.assertIsNone(loaded.tts.lang)
        self.assertIsNone(loaded.tts.emotion)
        self.assertIsNone(loaded.tts.level)

    def test_caesura_env_invalid_values_raise(self):
        with self.assertRaises(ValidationError):
            cfg.load_config(
                profile="mock", environ={"BOT_TTS_EMOTION": "ecstatic"}
            )
        with self.assertRaises(ValidationError):
            cfg.load_config(profile="mock", environ={"BOT_TTS_LEVEL": "9"})
        with self.assertRaises(ValueError):
            cfg.load_config(profile="mock", environ={"BOT_TTS_STREAM": "maybe"})
        with self.assertRaises(ValueError):
            cfg.load_config(
                profile="mock", environ={"BOT_TTS_EXPRESSIVE_TAGS": "maybe"}
            )
        with self.assertRaises(ValueError):
            cfg.load_config(profile="mock", environ={"BOT_TTS_STRENGTH": "loud"})

    def test_caesura_env_empty_values_ignored(self):
        loaded = cfg.load_config(
            profile="natural",
            environ={
                "BOT_TTS_STREAM": "",
                "BOT_TTS_LANG": "   ",
                "BOT_TTS_LEVEL": "",
                "BOT_TTS_EMOTION": "",
                "BOT_TTS_STRENGTH": "",
                "BOT_TTS_TEXT_STRENGTH": "  ",
                "BOT_TTS_EXPRESSIVE_TAGS": "",
            },
        )
        self.assertTrue(loaded.tts.stream)
        self.assertEqual(loaded.tts.lang, "en")
        self.assertEqual(loaded.tts.level, 0)
        self.assertIsNone(loaded.tts.emotion)
        self.assertEqual(loaded.tts.strength, 1.8)
        self.assertEqual(loaded.tts.text_strength, 2.0)
        self.assertTrue(loaded.tts.expressive_tags)


class TestResolveApiKey(unittest.TestCase):
    def test_primary_key_wins(self):
        env = {"OPENAI_API_KEY": "primary", "LLMC_API_KEY": "fallback"}
        self.assertEqual(cfg.resolve_api_key(environ=env), "primary")

    def test_fallback_to_llmc_api_key(self):
        env = {"LLMC_API_KEY": "fallback"}
        self.assertEqual(cfg.resolve_api_key(environ=env), "fallback")

    def test_empty_primary_falls_back(self):
        env = {"OPENAI_API_KEY": "", "LLMC_API_KEY": "fallback"}
        self.assertEqual(cfg.resolve_api_key(environ=env), "fallback")

    def test_no_fallback_for_other_env_names(self):
        env = {"MY_KEY": "x", "LLMC_API_KEY": "fallback"}
        self.assertEqual(cfg.resolve_api_key(env_name="MY_KEY", environ=env), "x")
        env2 = {"LLMC_API_KEY": "fallback"}
        self.assertEqual(cfg.resolve_api_key(env_name="MY_KEY", environ=env2), "")

    def test_missing_keys_return_empty_string(self):
        self.assertEqual(cfg.resolve_api_key(environ={}), "")

    def test_key_never_logged(self):
        import io
        from contextlib import redirect_stdout

        env = {"OPENAI_API_KEY": "secret-value-123"}
        buf = io.StringIO()
        with redirect_stdout(buf):
            cfg.resolve_api_key(environ=env)
        self.assertNotIn("secret-value-123", buf.getvalue())


class TestResolveBaseUrl(unittest.TestCase):
    def test_explicit_wins(self):
        env = {"OPENAI_BASE_URL": "http://env.example/v1"}
        self.assertEqual(
            cfg.resolve_base_url("http://explicit/v1", environ=env),
            "http://explicit/v1",
        )

    def test_env_used_when_service_none(self):
        env = {"OPENAI_BASE_URL": "http://env.example/v1"}
        self.assertEqual(cfg.resolve_base_url(None, environ=env), "http://env.example/v1")

    def test_default_when_everything_missing(self):
        self.assertEqual(cfg.resolve_base_url(None, environ={}), "http://localhost:8000/v1")


class TestValidationErrors(unittest.TestCase):
    def test_invalid_stt_provider_raises(self):
        with self.assertRaises(ValidationError):
            cfg.STTConfig(provider="whisper_cloud")  # type: ignore[call-arg]

    def test_invalid_tts_provider_raises(self):
        with self.assertRaises(ValidationError):
            cfg.TTSConfig(provider="elevenlabs")  # type: ignore[call-arg]

    def test_invalid_llm_provider_raises(self):
        with self.assertRaises(ValidationError):
            cfg.LLMConfig(provider="anthropic")  # type: ignore[call-arg]

    def test_invalid_tools_backend_provider_raises(self):
        with self.assertRaises(ValidationError):
            cfg.ToolsConfig(backend_provider="anthropic")  # type: ignore[call-arg]

    def test_invalid_turn_detector_raises(self):
        with self.assertRaises(ValidationError):
            cfg.TurnConfig(detector="magic")  # type: ignore[call-arg]

    def test_invalid_attention_mode_raises(self):
        with self.assertRaises(ValidationError):
            cfg.AttentionConfig(mode="always_on")  # type: ignore[call-arg]

    def test_invalid_audio_filter_provider_raises(self):
        with self.assertRaises(ValidationError):
            cfg.AudioFilterConfig(provider="speex")  # type: ignore[call-arg]

    def test_invalid_robot_mode_raises(self):
        with self.assertRaises(ValidationError):
            cfg.RobotConfig(mode="real")  # type: ignore[call-arg]

    def test_invalid_transport_raises(self):
        with self.assertRaises(ValidationError):
            cfg.BotConfig(transport="carrier_pigeon")  # type: ignore[call-arg]

    def test_bad_yaml_via_env_override_raises(self):
        with self.assertRaises(ValidationError):
            cfg.load_config(
                profile="mock", environ={"BOT_TURN_DETECTOR": "crystal_ball"}
            )


class TestProfileHygiene(unittest.TestCase):
    """No secrets, private hostnames, or personal paths in committed YAML."""

    # Generic hygiene checks only: this test file is committed to a public repo,
    # so it must not itself contain personal names, org names, or private hosts.
    FORBIDDEN_PATTERNS = [
        re.compile(r"/home/"),
        re.compile(r"/Users/"),
        re.compile(r"\.ts\.net", re.I),
        re.compile(r"\b(?:10|192\.168)\.\d+\.\d+\.\d+\b"),  # RFC1918 private IPs
        re.compile(r"sk-[A-Za-z0-9]"),
        re.compile(r"bearer\s+[A-Za-z0-9]", re.I),
        re.compile(r"https?://(?!localhost|127\.0\.0\.1)([^/\s]+)\.", re.I),
    ]

    def test_yaml_files_have_no_private_content(self):
        yaml_files = sorted(PROFILES_DIR.glob("*.yaml"))
        self.assertTrue(yaml_files, "profiles directory is empty")
        for path in yaml_files:
            text = path.read_text(encoding="utf-8")
            for pattern in self.FORBIDDEN_PATTERNS:
                self.assertIsNone(
                    pattern.search(text),
                    f"{path.name}: forbidden pattern {pattern.pattern!r}",
                )

    def test_yaml_base_urls_are_null(self):
        for path in sorted(PROFILES_DIR.glob("*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            for section in ("stt", "tts", "llm"):
                self.assertIsNone(
                    data.get(section, {}).get("base_url"),
                    f"{path.name}: {section}.base_url must be null",
                )
            self.assertIsNone(
                data.get("tools", {}).get("backend_base_url"),
                f"{path.name}: tools.backend_base_url must be null",
            )

    def test_config_module_has_no_private_defaults(self):
        source = (Path(cfg.__file__)).read_text(encoding="utf-8")
        for pattern in self.FORBIDDEN_PATTERNS:
            self.assertIsNone(pattern.search(source), f"config.py: {pattern.pattern!r}")


if __name__ == "__main__":
    unittest.main()
