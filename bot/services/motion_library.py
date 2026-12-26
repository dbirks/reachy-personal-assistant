"""Safe access to Pollen Robotics dance, emotion, and peekaboo motions.

The official recorded-emotion dataset is loaded lazily and never downloads in
normal playback.  Callers can inject a recorded-move object for tests or for an
application-managed preload.
"""

from __future__ import annotations

import logging
import math
import random
import re
import threading
from collections.abc import Sequence
from typing import Any

from reachy_mini.utils import create_head_pose

from .dance_emotion_moves import DanceQueueMove, EmotionQueueMove, GotoQueueMove

logger = logging.getLogger(__name__)

EMOTIONS_DATASET_ID = "pollen-robotics/reachy-mini-emotions-library"

CURATED_FUN_DANCES: tuple[str, ...] = (
    "groovy_sway_and_roll",
    "jackson_square",
    "side_to_side_sway",
    "pendulum_swing",
    "headbanger_combo",
    "polyrhythm_combo",
    "chicken_peck",
    "interwoven_spirals",
    "side_peekaboo",
    "grid_snap",
    "head_tilt_roll",
    "stumble_and_recover",
)

EMOTION_ALIASES: dict[str, str] = {
    "sleep": "sleep1",
    "deep_sleep": "mini-deep-sleep",
    "wake": "wake-mini-up",
    "wake_up": "wake-mini-up",
    "happy": "cheerful1",
    "cheerful": "cheerful1",
    "excited": "enthusiastic1",
    "laugh": "laughing1",
    "laughing": "laughing1",
    "surprised": "amazed1",
    "amazed": "amazed1",
    "curious": "curious1",
    "sad": "sad1",
    "shy": "shy1",
    "proud": "proud1",
    "loving": "loving1",
    "love": "loving1",
    "grateful": "grateful1",
    "welcome": "welcoming1",
    "welcoming": "welcoming1",
    "confused": "confused1",
    "thoughtful": "thoughtful1",
    "tired": "tired1",
    "dance": "dance1",
}

# Keep the same gravity-loaded rest pose as MovementManager.  This module is
# imported by moves.py, so importing moves.py back here would be circular.
REST_ANTENNAS = (-0.1745, 0.1745)

_recorded_moves_cache: Any | None = None
_recorded_moves_cache_attempted = False
_recorded_moves_lock = threading.Lock()


def list_available_dances() -> list[str]:
    """Return installed dance names, or an empty list if the library is absent."""
    try:
        from reachy_mini_dances_library.collection.dance import AVAILABLE_MOVES

        return sorted(str(name) for name in AVAILABLE_MOVES)
    except Exception as exc:
        logger.debug("Dance library unavailable: %s", exc)
        return []


def get_recorded_emotions(*, allow_download: bool = False) -> Any | None:
    """Load and cache recorded emotions without network access by default.

    ``RecordedMoves`` itself falls back to a network download when the dataset
    is not cached.  A local-only ``snapshot_download`` probe prevents that
    fallback during ordinary unit tests and playback.
    """
    global _recorded_moves_cache, _recorded_moves_cache_attempted
    with _recorded_moves_lock:
        if _recorded_moves_cache is not None:
            return _recorded_moves_cache
        if _recorded_moves_cache_attempted and not allow_download:
            return None
        try:
            if not allow_download:
                from huggingface_hub import snapshot_download

                snapshot_download(
                    EMOTIONS_DATASET_ID,
                    repo_type="dataset",
                    local_files_only=True,
                    token=False,
                )
            from reachy_mini.motion.recorded_move import RecordedMoves

            _recorded_moves_cache = RecordedMoves(EMOTIONS_DATASET_ID)
            _recorded_moves_cache_attempted = True
            return _recorded_moves_cache
        except Exception as exc:
            logger.debug("Recorded emotions unavailable: %s", exc)
            _recorded_moves_cache = None
            _recorded_moves_cache_attempted = True
            return None


def _normalize_name(value: str) -> str:
    """Normalize case and separators for user-facing motion names."""
    return re.sub(r"[_\s-]+", "_", value.strip().lower())


def resolve_dance_name(
    name: str | None = None, *, rng: random.Random | None = None
) -> str | None:
    """Resolve a random, exact, or unambiguous substring dance name."""
    available = list_available_dances()
    if not available:
        return None

    requested = "" if name is None else _normalize_name(str(name))
    if requested in {"", "random", "any"}:
        curated = {_normalize_name(dance) for dance in CURATED_FUN_DANCES}
        candidates = [dance for dance in available if _normalize_name(dance) in curated]
        if not candidates:
            candidates = available
        chooser = random if rng is None else rng
        return chooser.choice(candidates)

    exact = [dance for dance in available if _normalize_name(dance) == requested]
    if exact:
        return exact[0]

    substring = [
        dance
        for dance in available
        if requested and requested in _normalize_name(dance)
    ]
    return substring[0] if len(substring) == 1 else None


def build_dance_move(
    name: str | None = None, *, rng: random.Random | None = None
) -> tuple[str, DanceQueueMove] | None:
    """Build a dance queue move, returning None when it cannot be constructed."""
    try:
        resolved = resolve_dance_name(name, rng=rng)
        if resolved is None:
            return None
        return resolved, DanceQueueMove(resolved)
    except Exception as exc:
        logger.debug("Could not build dance move: %s", exc)
        return None


def _recorded_move_names(recorded_moves: Any) -> list[str]:
    """Read names from the different recorded-move container interfaces."""
    if recorded_moves is None:
        return []
    if isinstance(recorded_moves, dict):
        return [str(name) for name in recorded_moves]

    # Prefer a real mapping: unittest.Mock objects fabricate missing methods,
    # so probing list_moves() first can hide an injected .moves dictionary.
    moves = getattr(recorded_moves, "moves", None)
    if isinstance(moves, dict):
        return [str(name) for name in moves]
    list_moves = getattr(recorded_moves, "list_moves", None)
    if callable(list_moves):
        try:
            return [str(name) for name in list(list_moves())]
        except Exception:
            pass
    try:
        if moves is not None:
            return [str(name) for name in moves]
        return [str(name) for name in recorded_moves]
    except Exception:
        return []


def resolve_emotion_name(name: str, available: Sequence[str]) -> str | None:
    """Resolve aliases and exact names against the available recorded moves."""
    names = [str(item) for item in available]
    if not names:
        return None
    requested = _normalize_name(str(name))
    if not requested:
        return None

    aliases = {_normalize_name(key): value for key, value in EMOTION_ALIASES.items()}
    candidates = [aliases[requested]] if requested in aliases else []
    candidates.extend((str(name), f"{requested}1"))
    for candidate in candidates:
        normalized = _normalize_name(candidate)
        for actual in names:
            if _normalize_name(actual) == normalized:
                return actual
    return None


def build_emotion_move(
    name: str, *, recorded_moves: Any = None
) -> tuple[str, EmotionQueueMove] | None:
    """Build an emotion queue move without allowing loader errors to escape."""
    try:
        moves = recorded_moves if recorded_moves is not None else get_recorded_emotions()
        if moves is None:
            return None
        resolved = resolve_emotion_name(name, _recorded_move_names(moves))
        if resolved is None:
            return None
        return resolved, EmotionQueueMove(resolved, moves)
    except Exception as exc:
        logger.debug("Could not build emotion move %r: %s", name, exc)
        return None


def _clamp_angle(value: float, limit: float) -> float:
    """Return a finite angle clamped to ``[-limit, limit]``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(-limit, min(limit, number))


def build_peekaboo_hide_move(
    start_head: Any,
    start_antennas: Sequence[float],
    start_body_yaw: float = 0.0,
    *,
    yaw_deg: float = 0.0,
    duration: float = 0.55,
) -> GotoQueueMove:
    """Build a small, bounded peekaboo hide pose."""
    yaw = _clamp_angle(yaw_deg, 25.0)
    return GotoQueueMove(
        target_head_pose=create_head_pose(
            x=0, y=0, z=-0.012, roll=0, pitch=26.0, yaw=yaw,
            degrees=True, mm=False,
        ),
        start_head_pose=start_head,
        target_antennas=(-0.60, 0.60),
        start_antennas=(float(start_antennas[0]), float(start_antennas[1])),
        target_body_yaw=start_body_yaw,
        start_body_yaw=start_body_yaw,
        duration=duration,
    )


def build_peekaboo_pop_move(
    start_head: Any,
    start_antennas: Sequence[float],
    start_body_yaw: float = 0.0,
    *,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    duration: float = 0.35,
) -> GotoQueueMove:
    """Build a bounded peekaboo pop pose with clamped yaw and roll."""
    yaw = _clamp_angle(yaw_deg, 25.0)
    roll = _clamp_angle(roll_deg, 15.0)
    return GotoQueueMove(
        target_head_pose=create_head_pose(
            x=0, y=0, z=0.008, roll=roll, pitch=-8.0, yaw=yaw,
            degrees=True, mm=False,
        ),
        start_head_pose=start_head,
        target_antennas=(0.45, -0.45),
        start_antennas=(float(start_antennas[0]), float(start_antennas[1])),
        target_body_yaw=start_body_yaw,
        start_body_yaw=start_body_yaw,
        duration=duration,
    )


def build_peekaboo_neutral_move(
    start_head: Any,
    start_antennas: Sequence[float],
    start_body_yaw: float = 0.0,
    *,
    duration: float = 0.5,
) -> GotoQueueMove:
    """Build a bounded return to the neutral head and antenna pose."""
    return GotoQueueMove(
        target_head_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        start_head_pose=start_head,
        target_antennas=REST_ANTENNAS,
        start_antennas=(float(start_antennas[0]), float(start_antennas[1])),
        target_body_yaw=0.0,
        start_body_yaw=start_body_yaw,
        duration=duration,
    )
