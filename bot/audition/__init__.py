"""Offline-friendly voice audition and ASR comparison helpers."""

from .asr_bakeoff import char_accuracy, run_asr_bakeoff, wer
from .tts_audition import (
    AUDITION_PHRASES,
    AuditionManifest,
    CandidateSpec,
    run_tts_audition,
)

__all__ = [
    "AUDITION_PHRASES",
    "AuditionManifest",
    "CandidateSpec",
    "char_accuracy",
    "run_asr_bakeoff",
    "run_tts_audition",
    "wer",
]
