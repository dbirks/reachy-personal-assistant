"""Hardware-safe embodied gaze & base-swivel state machine for Reachy Mini.

Pure-Python, hardware-independent controller that fuses direction-of-arrival
(DoA) speech bearings and normalized face detections into smooth, safety-clamped
head + base swivel targets.  It is designed to be composed with a 50 Hz
``MovementManager``; this module never touches motors itself.

Safety invariants (enforced on every ``step``):
* Head yaw/pitch are slew-rate limited and clamped to neck comfort bounds.
* Base (body) yaw is slew-rate limited and clamped well inside USB-cable
  wrap limits.
* All outputs are finite even for NaN / inf / extreme inputs.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

GazeMode = Literal["idle", "doa_glance", "face_lock", "thinking_avert", "room_scan"]


@dataclass
class GazeTargets:
    """Smoothed gaze setpoints handed to the movement layer each tick."""

    head_yaw_rad: float = 0.0  # relative to body, clamped to +-max_head_yaw_rad
    head_pitch_rad: float = 0.0  # clamped to +-max_head_pitch_rad
    body_yaw_rad: float = 0.0  # world/base yaw, clamped to +-max_body_yaw_rad
    mode: GazeMode = "idle"


@dataclass
class GazeControllerConfig:
    """Tunable safety + behavior bounds (all angles in radians)."""

    max_head_yaw_rad: float = 0.55  # ~31.5 deg relative neck comfort limit
    max_head_pitch_rad: float = 0.35  # ~20 deg
    max_body_yaw_rad: float = 1.40  # ~80 deg each side (USB cable safety!)
    body_follow_deadzone_rad: float = 0.35  # ~20 deg neck offset before base swivels
    max_head_speed_rad_s: float = 1.6  # smooth, non-startling slew rate
    max_body_speed_rad_s: float = 0.9  # slower, weighty base rotation
    face_gain_yaw: float = 0.45
    face_gain_pitch: float = 0.30
    face_deadband: float = 0.08  # ignores slight face-bbox noise
    doa_hold_secs: float = 2.5
    face_hold_secs: float = 2.0
    scan_waypoints_rad: tuple[float, ...] = (-0.65, 0.0, 0.65, 0.0)
    scan_dwell_secs: float = 2.5
    thinking_avert_yaw_rad: float = 0.22
    thinking_avert_pitch_rad: float = 0.14


def _finite(value: float, default: float = 0.0) -> float:
    """Return ``value`` as a finite float, or ``default`` for NaN/inf/junk."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _slew(current: float, goal: float, max_delta: float) -> float:
    """Move ``current`` toward ``goal`` by at most ``max_delta``."""
    delta = goal - current
    if not math.isfinite(delta):
        return goal if math.isfinite(goal) else current
    if delta > max_delta:
        delta = max_delta
    elif delta < -max_delta:
        delta = -max_delta
    return current + delta


class EmbodiedGazeController:
    """Fuses DoA + face observations into smooth, clamped gaze targets.

    Mode priority: ``face_lock`` (with ``thinking_avert`` glances layered
    gently over an active face lock) > ``thinking_avert`` > ``doa_glance`` >
    ``room_scan`` > ``idle``.  All state updates are guarded by a re-entrant
    lock so the controller may be fed from an audio/DoA thread while ``step``
    runs on the 50 Hz movement loop.
    """

    # Once base-following has latched, it keeps going until the neck offset is
    # essentially zero so the head naturally unwinds back toward center.
    _BODY_FOLLOW_RELEASE_RAD = 1e-3

    def __init__(
        self,
        config: GazeControllerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = config or GazeControllerConfig()
        self._clock = clock
        self._lock = threading.RLock()
        # Current (smoothed) actuator state.
        self._head_yaw = 0.0
        self._head_pitch = 0.0
        self._body_yaw = 0.0
        # Observation state.
        self._doa_world_yaw = 0.0
        self._last_doa_t: float | None = None
        self._last_face_t: float | None = None
        self._face_x = 0.0
        self._face_y = 0.0
        # Latched visual steering targets (updated once per camera tick).
        self._face_world_yaw = 0.0
        self._face_pitch = 0.0
        self._looking_at_robot = False
        self._thinking = False
        # Room-scan state.
        self._scanning = False
        self._scan_index = 0
        self._scan_waypoint = 0.0
        self._scan_next_t = 0.0
        # Base-follow latch (head-leads-body coordination).
        self._body_following = False

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    def observe_doa(
        self,
        angle_rad: float,
        *,
        speech_detected: bool,
        ignore_zones: Sequence[tuple[float, float]] = (),
    ) -> bool:
        """Record a speech bearing (world yaw). Returns whether accepted.

        Rejected when no speech is detected, the angle is not finite, or the
        angle falls inside any ignored ``(min_rad, max_rad)`` zone (e.g. a TV).
        """
        if not speech_detected:
            return False
        try:
            angle = float(angle_rad)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(angle):
            return False
        for zone in ignore_zones or ():
            try:
                lo, hi = float(zone[0]), float(zone[1])
            except (TypeError, ValueError, IndexError):
                continue
            if lo <= angle <= hi:
                return False
        with self._lock:
            # Store the raw bearing: body slew and head offset are clamped
            # separately in step(), so unreachable targets still get the neck
            # leaned maximally toward them.
            self._doa_world_yaw = angle
            self._last_doa_t = self._clock()
        return True

    def observe_face(
        self,
        x: float,
        y: float,
        *,
        detected: bool,
        looking_at_robot: bool = False,
    ) -> None:
        """Record a normalized face detection (``x``/``y`` in ``[-1, 1]``).

        While detections stay fresh the controller switches to ``face_lock``
        and steers toward the face outside ``face_deadband``.  The steering
        target is latched ONCE per observation: the camera is head-mounted, so
        the correction is relative to the current head+body pose, and folding
        it into the 50 Hz movement tick instead would wind up between the
        ~3 Hz camera observations.
        """
        xf = _clamp(_finite(x, 0.0), -1.0, 1.0)
        yf = _clamp(_finite(y, 0.0), -1.0, 1.0)
        with self._lock:
            if detected:
                self._face_x = xf
                self._face_y = yf
                self._last_face_t = self._clock()
                cfg = self._cfg
                if abs(xf) > cfg.face_deadband:
                    # Camera x > 0 means the face is on the RIGHT in the image;
                    # Reachy +yaw turns LEFT, so steer with a MINUS sign toward
                    # the user (face left -> +yaw, face right -> -yaw).
                    limit = cfg.max_body_yaw_rad + cfg.max_head_yaw_rad
                    self._face_world_yaw = _clamp(
                        (self._body_yaw + self._head_yaw) - cfg.face_gain_yaw * xf,
                        -limit,
                        limit,
                    )
                if abs(yf) > cfg.face_deadband:
                    # Camera y > 0 means the face is LOWER in the image; the
                    # positive pitch tilts the head DOWN toward the user.
                    self._face_pitch = _clamp(
                        self._head_pitch + cfg.face_gain_pitch * yf,
                        -cfg.max_head_pitch_rad,
                        cfg.max_head_pitch_rad,
                    )
            self._looking_at_robot = bool(looking_at_robot) and detected

    def set_thinking(self, thinking: bool) -> None:
        """Toggle the subtle HRI thinking gaze-aversion bias."""
        with self._lock:
            self._thinking = bool(thinking)

    def set_scanning(self, enabled: bool) -> None:
        """Enable/disable gentle room scanning (yields to face/DoA)."""
        with self._lock:
            self._scanning = bool(enabled)
            if enabled:
                self._scan_index = 0
                self._scan_waypoint = 0.0
                self._scan_next_t = self._clock()
            else:
                self._scan_index = 0

    def reset(self) -> None:
        """Drop all attention targets; outputs slew smoothly back to neutral."""
        with self._lock:
            self._doa_world_yaw = 0.0
            self._last_doa_t = None
            self._last_face_t = None
            self._face_x = 0.0
            self._face_y = 0.0
            self._face_world_yaw = 0.0
            self._face_pitch = 0.0
            self._looking_at_robot = False
            self._thinking = False
            self._scanning = False
            self._scan_index = 0
            self._body_following = False

    @property
    def current_scan_waypoint_rad(self) -> float:
        with self._lock:
            return self._scan_waypoint

    # ------------------------------------------------------------------
    # Simulation step
    # ------------------------------------------------------------------
    def _resolve_goals(self, now: float) -> tuple[GazeMode, float, float]:
        """Return ``(mode, desired_world_yaw, head_pitch_goal)`` for ``now``.

        Must be called with ``self._lock`` held.
        """
        cfg = self._cfg
        face_active = (
            self._last_face_t is not None
            and (now - self._last_face_t) <= cfg.face_hold_secs
        )
        doa_active = (
            self._last_doa_t is not None
            and (now - self._last_doa_t) <= cfg.doa_hold_secs
        )
        if face_active:
            # The latched target already has the deadband shaping applied (once
            # per camera tick), so bbox jitter produces no drift here.
            if self._thinking:
                # Layer a gentle up-and-aside glance over the face lock instead
                # of hiding thinking behavior whenever the user is in view.
                mode = "thinking_avert"
                world = self._face_world_yaw + cfg.thinking_avert_yaw_rad
                pitch = self._face_pitch - abs(cfg.thinking_avert_pitch_rad)
            else:
                mode: GazeMode = "face_lock"
                world = self._face_world_yaw
                pitch = self._face_pitch
        elif self._thinking:
            mode = "thinking_avert"
            base = self._doa_world_yaw if doa_active else 0.0
            world = base + cfg.thinking_avert_yaw_rad
            pitch = -abs(cfg.thinking_avert_pitch_rad)
        elif doa_active:
            mode = "doa_glance"
            world = self._doa_world_yaw
            pitch = 0.0
        elif self._scanning:
            wps = cfg.scan_waypoints_rad
            if wps and now >= self._scan_next_t:
                self._scan_waypoint = _finite(wps[self._scan_index % len(wps)])
                self._scan_index += 1
                self._scan_next_t = now + max(0.0, cfg.scan_dwell_secs)
            mode = "room_scan"
            world = self._scan_waypoint
            pitch = 0.0
        else:
            mode = "idle"
            world = 0.0
            pitch = 0.0
        world = _finite(world)
        pitch = _finite(pitch)
        pitch = _clamp(pitch, -cfg.max_head_pitch_rad, cfg.max_head_pitch_rad)
        return mode, world, pitch

    def step(self, dt: float) -> GazeTargets:
        """Advance the smoothed gaze state by ``dt`` seconds and return targets.

        Coordinated head-then-base kinematics: the head tracks
        ``desired_world_yaw - body_yaw`` within neck bounds; once the neck
        offset exceeds ``body_follow_deadzone_rad`` the base swivels toward
        the target (within cable-safe bounds) and the neck unwinds.
        """
        cfg = self._cfg
        dt = max(0.0, _finite(dt, 0.0))
        with self._lock:
            now = self._clock()
            mode, world, pitch_goal = self._resolve_goals(now)

            head_budget = cfg.max_head_speed_rad_s * dt
            body_budget = cfg.max_body_speed_rad_s * dt
            head_goal = _clamp(
                world - self._body_yaw,
                -cfg.max_head_yaw_rad,
                cfg.max_head_yaw_rad,
            )

            # Latch base-following: engage past the deadzone, disengage only
            # once the neck offset is essentially zero (unwinds to center).
            offset = world - self._body_yaw
            if self._body_following:
                if abs(offset) <= self._BODY_FOLLOW_RELEASE_RAD:
                    self._body_following = False
            elif abs(offset) > cfg.body_follow_deadzone_rad:
                self._body_following = True

            # Head leads first (total per-step head motion stays <= budget).
            used = min(abs(head_goal - self._head_yaw), head_budget)
            self._head_yaw = _slew(self._head_yaw, head_goal, head_budget)
            remaining = max(0.0, head_budget - used)

            # Then the weighty base catches up, unwinding the neck.
            if self._body_following:
                self._body_yaw = _clamp(
                    _slew(self._body_yaw, world, body_budget),
                    -cfg.max_body_yaw_rad,
                    cfg.max_body_yaw_rad,
                )
                head_goal = _clamp(
                    world - self._body_yaw,
                    -cfg.max_head_yaw_rad,
                    cfg.max_head_yaw_rad,
                )
                self._head_yaw = _slew(self._head_yaw, head_goal, remaining)

            self._head_pitch = _slew(self._head_pitch, pitch_goal, head_budget)

            return GazeTargets(
                head_yaw_rad=self._head_yaw,
                head_pitch_rad=self._head_pitch,
                body_yaw_rad=self._body_yaw,
                mode=mode,
            )
