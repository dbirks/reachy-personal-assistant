"""Attention and addressee gating for natural voice conversations."""

from .attention_gate import (
    DEFAULT_WAKE_NAMES,
    AttentionGateProcessor,
    contains_wake_name,
)
from .gaze_source import (
    GazeProvider,
    GazeReading,
    ReachyDaemonGazeProvider,
    StaticGazeProvider,
)
from .doa_source import (
    DoAProvider,
    DoAReading,
    ReachyDoAProvider,
    StaticDoAProvider,
)

__all__ = [
    "DEFAULT_WAKE_NAMES",
    "AttentionGateProcessor",
    "DoAProvider",
    "DoAReading",
    "ReachyDoAProvider",
    "StaticDoAProvider",
    "GazeProvider",
    "GazeReading",
    "ReachyDaemonGazeProvider",
    "StaticGazeProvider",
    "contains_wake_name",
]
