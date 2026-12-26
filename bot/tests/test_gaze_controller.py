"""Offline deterministic tests for the embodied gaze & base-swivel controller.

These tests never touch real hardware: the controller is pure Python and all
timing comes from an injected fake clock.  Safety bounds, slew limits, head-
leads-body coordination, ignore-zone masking, face deadband, thinking gaze
aversion, and room scanning are all verified numerically.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.gaze_controller import (
    EmbodiedGazeController,
    GazeControllerConfig,
    GazeTargets,
)

DT = 0.02  # 50 Hz movement loop
EPS = 1e-9


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def run_ticks(
    ctrl: EmbodiedGazeController, clock: FakeClock, n: int, dt: float = DT
) -> list[GazeTargets]:
    out = []
    for _ in range(n):
        clock.advance(dt)
        out.append(ctrl.step(dt))
    return out


class TestSlewRateAndSafetyBounds(unittest.TestCase):
    def test_extreme_positive_doa_stays_within_bounds(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        cfg = ctrl._cfg
        self.assertTrue(ctrl.observe_doa(3.0, speech_detected=True))
        prev = ctrl.step(0.0)
        for _ in range(200):
            clock.advance(DT)
            ctrl.observe_doa(3.0, speech_detected=True)  # speech continues
            t = ctrl.step(DT)
            dh = abs(t.head_yaw_rad - prev.head_yaw_rad)
            db = abs(t.body_yaw_rad - prev.body_yaw_rad)
            self.assertLessEqual(dh, cfg.max_head_speed_rad_s * DT + EPS)
            self.assertLessEqual(db, cfg.max_body_speed_rad_s * DT + EPS)
            self.assertLessEqual(abs(t.head_yaw_rad), cfg.max_head_yaw_rad + EPS)
            self.assertLessEqual(abs(t.head_pitch_rad), cfg.max_head_pitch_rad + EPS)
            self.assertLessEqual(abs(t.body_yaw_rad), cfg.max_body_yaw_rad + EPS)
            for v in (t.head_yaw_rad, t.head_pitch_rad, t.body_yaw_rad):
                self.assertTrue(math.isfinite(v))
            prev = t
        # Body saturates at the cable-safe clamp; neck holds its comfort limit.
        self.assertAlmostEqual(prev.body_yaw_rad, cfg.max_body_yaw_rad, places=6)
        self.assertAlmostEqual(prev.head_yaw_rad, cfg.max_head_yaw_rad, places=6)

    def test_extreme_negative_doa_stays_within_bounds(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        cfg = ctrl._cfg
        self.assertTrue(ctrl.observe_doa(-3.0, speech_detected=True))
        prev = ctrl.step(0.0)
        for _ in range(200):
            clock.advance(DT)
            ctrl.observe_doa(-3.0, speech_detected=True)
            t = ctrl.step(DT)
            self.assertLessEqual(
                abs(t.head_yaw_rad - prev.head_yaw_rad),
                cfg.max_head_speed_rad_s * DT + EPS,
            )
            self.assertLessEqual(
                abs(t.body_yaw_rad - prev.body_yaw_rad),
                cfg.max_body_speed_rad_s * DT + EPS,
            )
            self.assertLessEqual(abs(t.body_yaw_rad), cfg.max_body_yaw_rad + EPS)
            self.assertLessEqual(abs(t.head_yaw_rad), cfg.max_head_yaw_rad + EPS)
            prev = t
        self.assertAlmostEqual(prev.body_yaw_rad, -cfg.max_body_yaw_rad, places=6)
        self.assertAlmostEqual(prev.head_yaw_rad, -cfg.max_head_yaw_rad, places=6)

    def test_reset_slews_back_to_neutral(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        ctrl.observe_doa(1.0, speech_detected=True)
        run_ticks(ctrl, clock, 40)
        ctrl.reset()
        for t in run_ticks(ctrl, clock, 200):
            self.assertEqual(t.mode, "idle")
        last = run_ticks(ctrl, clock, 1)[-1]
        self.assertAlmostEqual(last.head_yaw_rad, 0.0, places=6)
        self.assertAlmostEqual(last.body_yaw_rad, 0.0, places=6)

    def test_nan_and_junk_inputs_never_produce_bad_outputs(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        self.assertFalse(ctrl.observe_doa(float("nan"), speech_detected=True))
        self.assertFalse(ctrl.observe_doa(float("inf"), speech_detected=True))
        ctrl.observe_face(float("nan"), float("inf"), detected=True)
        for dt in (float("nan"), -1.0, 0.0, float("inf")):
            t = ctrl.step(dt)
            for v in (t.head_yaw_rad, t.head_pitch_rad, t.body_yaw_rad):
                self.assertTrue(math.isfinite(v))
        # Huge but finite DoA is accepted yet still clamped hard.
        ctrl.reset()  # drop the NaN face observation first
        self.assertTrue(ctrl.observe_doa(1e9, speech_detected=True))
        t = run_ticks(ctrl, clock, 50)[-1]
        self.assertLessEqual(abs(t.body_yaw_rad), 1.40 + EPS)
        self.assertLessEqual(abs(t.head_yaw_rad), 0.55 + EPS)


class TestHeadLeadsBodyCoordination(unittest.TestCase):
    def test_moderate_target_moves_head_only(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        self.assertTrue(ctrl.observe_doa(0.25, speech_detected=True))
        targets = run_ticks(ctrl, clock, 100)
        last = targets[-1]
        self.assertEqual(last.body_yaw_rad, 0.0)  # inside deadzone: base stays put
        self.assertAlmostEqual(last.head_yaw_rad, 0.25, places=6)
        self.assertEqual(last.mode, "doa_glance")

    def test_wide_target_head_leads_then_body_catches_up_and_unwinds(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        self.assertTrue(ctrl.observe_doa(1.0, speech_detected=True))
        clock.advance(DT)
        first = ctrl.step(DT)
        # Head leads immediately; base is slower and lags behind it.
        self.assertGreater(first.head_yaw_rad, 0.0)
        self.assertGreater(first.head_yaw_rad, first.body_yaw_rad)
        targets = []
        for _ in range(400):
            clock.advance(DT)
            ctrl.observe_doa(1.0, speech_detected=True)  # speech continues
            targets.append(ctrl.step(DT))
        last = targets[-1]
        # Base caught up to the world target and the neck unwound to center.
        self.assertAlmostEqual(last.body_yaw_rad, 1.0, places=2)
        self.assertLess(abs(last.head_yaw_rad), 0.05)
        # Monotone-ish smooth catch-up: body never runs ahead of the target.
        self.assertTrue(all(t.body_yaw_rad <= 1.0 + EPS for t in targets))


class TestDoaIgnoreZones(unittest.TestCase):
    def test_tv_ignore_zone_masks_doa(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        self.assertFalse(
            ctrl.observe_doa(1.2, speech_detected=True, ignore_zones=[(1.0, 1.5)])
        )
        # Target unchanged: outputs stay neutral.
        t = run_ticks(ctrl, clock, 10)[-1]
        self.assertEqual(t.head_yaw_rad, 0.0)
        self.assertEqual(t.body_yaw_rad, 0.0)
        self.assertEqual(t.mode, "idle")

    def test_doa_outside_zone_and_speech_gate(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        self.assertFalse(ctrl.observe_doa(0.5, speech_detected=False))
        self.assertTrue(
            ctrl.observe_doa(0.5, speech_detected=True, ignore_zones=[(1.0, 1.5)])
        )
        t = run_ticks(ctrl, clock, 50)[-1]
        # 0.5 rad > 0.35 deadzone: base swivels to the speaker, neck unwinds.
        self.assertAlmostEqual(t.body_yaw_rad, 0.5, places=6)
        self.assertAlmostEqual(t.head_yaw_rad, 0.0, places=6)


class TestFaceLockAndDeadband(unittest.TestCase):
    def test_centered_jitter_within_deadband_produces_no_drift(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        for _ in range(50):
            ctrl.observe_face(0.05, 0.02, detected=True)  # inside 0.08 deadband
            clock.advance(DT)
            ctrl.step(DT)
        t = ctrl.step(DT)
        self.assertEqual(t.head_yaw_rad, 0.0)
        self.assertEqual(t.head_pitch_rad, 0.0)
        self.assertEqual(t.body_yaw_rad, 0.0)
        self.assertEqual(t.mode, "face_lock")

    def test_offcenter_face_tracks_smoothly(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        cfg = ctrl._cfg
        ctrl.observe_face(0.5, 0.0, detected=True)
        prev = ctrl.step(0.0)
        for t in run_ticks(ctrl, clock, 60):
            self.assertLessEqual(
                abs(t.head_yaw_rad - prev.head_yaw_rad),
                cfg.max_head_speed_rad_s * DT + EPS,
            )
            prev = t
        last = run_ticks(ctrl, clock, 1)[-1]
        # Offset 0.45*0.5 = 0.225 rad is inside the body deadzone: head only.
        # Face on the RIGHT (x > 0) steers RIGHT: Reachy -yaw turns right.
        self.assertLess(last.head_yaw_rad, 0.0)
        self.assertAlmostEqual(last.head_yaw_rad, -cfg.face_gain_yaw * 0.5, places=6)
        self.assertEqual(last.body_yaw_rad, 0.0)
        self.assertEqual(last.mode, "face_lock")

    def test_face_right_steers_right_toward_user(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        ctrl.observe_face(0.8, 0.0, detected=True)  # face on the RIGHT
        t = run_ticks(ctrl, clock, 10)[-1]  # 0.2 s in: head leads toward it
        self.assertEqual(t.mode, "face_lock")
        # Reachy -yaw turns RIGHT: steering toward the user is negative.
        self.assertLess(t.head_yaw_rad, 0.0)
        self.assertLess(t.body_yaw_rad, 0.0)

    def test_face_left_steers_left_toward_user(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        ctrl.observe_face(-0.8, 0.0, detected=True)  # face on the LEFT
        t = run_ticks(ctrl, clock, 10)[-1]
        self.assertEqual(t.mode, "face_lock")
        # Reachy +yaw turns LEFT: steering toward the user is positive.
        self.assertGreater(t.head_yaw_rad, 0.0)
        self.assertGreater(t.body_yaw_rad, 0.0)

    def test_face_low_tilts_head_down_toward_user(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        cfg = ctrl._cfg
        ctrl.observe_face(0.0, 0.9, detected=True)  # face LOWER in frame
        t = run_ticks(ctrl, clock, 30)[-1]
        # Positive pitch tilts the head DOWN toward the user.
        self.assertGreater(t.head_pitch_rad, 0.0)
        self.assertLessEqual(t.head_pitch_rad, cfg.max_head_pitch_rad + EPS)

    def test_wide_face_offset_engages_body_follow(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        cfg = ctrl._cfg
        # gain*1.0 = 0.45 rad offset > 0.35 deadzone: base swivels toward it.
        # Face on the RIGHT -> negative (rightward) world yaw.
        ctrl.observe_face(1.0, 0.0, detected=True)
        targets = []
        for i in range(200):
            clock.advance(DT)
            if i % 15 == 0:
                # Keepalive inside the deadband: keeps the face fresh without
                # re-latching the target (no windup between camera ticks).
                ctrl.observe_face(0.02, 0.0, detected=True)
            targets.append(ctrl.step(DT))
        last = targets[-1]
        self.assertEqual(last.mode, "face_lock")
        self.assertLess(last.body_yaw_rad, -0.4)
        self.assertGreaterEqual(last.body_yaw_rad, -cfg.max_body_yaw_rad - EPS)
        # Base caught up to the latched target and the neck unwound to center.
        self.assertAlmostEqual(last.head_yaw_rad, 0.0, places=2)


class TestThinkingGazeAversion(unittest.TestCase):
    def test_thinking_glances_away_then_returns(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        cfg = ctrl._cfg
        ctrl.set_thinking(True)
        targets = run_ticks(ctrl, clock, 60)
        last = targets[-1]
        self.assertEqual(last.mode, "thinking_avert")
        self.assertAlmostEqual(last.head_yaw_rad, cfg.thinking_avert_yaw_rad, places=6)
        # Averting glances tilt gently UP (negative pitch), never down.
        self.assertAlmostEqual(
            last.head_pitch_rad, -cfg.thinking_avert_pitch_rad, places=6
        )
        self.assertEqual(last.body_yaw_rad, 0.0)  # subtle: base never swivels
        ctrl.set_thinking(False)
        last = run_ticks(ctrl, clock, 60)[-1]
        self.assertAlmostEqual(last.head_yaw_rad, 0.0, places=6)
        self.assertAlmostEqual(last.head_pitch_rad, 0.0, places=6)
        self.assertEqual(last.mode, "idle")


class TestThinkingLayersOverFaceLock(unittest.TestCase):
    """Thinking glances must NOT be masked by an actively tracked face."""

    @staticmethod
    def _keep_face_fresh(
        ctrl: EmbodiedGazeController, clock: FakeClock, n: int
    ) -> list[GazeTargets]:
        """Run ``n`` ticks with ~3 Hz keepalives inside the face deadband."""
        out: list[GazeTargets] = []
        for i in range(n):
            clock.advance(DT)
            if i % 15 == 0:
                ctrl.observe_face(0.02, 0.02, detected=True)  # deadband: no drift
            out.append(ctrl.step(DT))
        return out

    def test_thinking_glance_over_active_face_then_smooth_return(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        # Face on the LEFT -> latched world yaw is positive (turned left).
        ctrl.observe_face(-0.5, 0.0, detected=True)
        settled = self._keep_face_fresh(ctrl, clock, 40)[-1]
        self.assertEqual(settled.mode, "face_lock")
        self.assertGreater(settled.head_yaw_rad, 0.1)

        # Thinking ON while the face is still tracked: gentle glance aside,
        # never suppressed by face_active.
        ctrl.set_thinking(True)
        glanced = self._keep_face_fresh(ctrl, clock, 40)[-1]
        self.assertEqual(glanced.mode, "thinking_avert")
        self.assertLess(glanced.head_pitch_rad, 0.0)  # gently UP, not down
        self.assertGreater(
            glanced.head_yaw_rad + glanced.body_yaw_rad,
            settled.head_yaw_rad + settled.body_yaw_rad + 0.1,
        )

        # Thinking OFF: smoothly returns to locking the user's face.
        ctrl.set_thinking(False)
        back = self._keep_face_fresh(ctrl, clock, 120)[-1]
        self.assertEqual(back.mode, "face_lock")
        self.assertAlmostEqual(
            back.head_yaw_rad + back.body_yaw_rad, 0.45 * 0.5, places=2
        )
        self.assertLess(abs(back.head_pitch_rad), 0.02)


class TestRoomScan(unittest.TestCase):
    def test_scan_dwells_at_waypoints_and_yields_to_face(self) -> None:
        clock = FakeClock()
        ctrl = EmbodiedGazeController(clock=clock)
        ctrl.set_scanning(True)
        first = run_ticks(ctrl, clock, 1)[0]
        self.assertEqual(first.mode, "room_scan")
        self.assertEqual(ctrl.current_scan_waypoint_rad, -0.65)
        # Dwell: waypoint holds for scan_dwell_secs (2.5 s).
        run_ticks(ctrl, clock, 50)  # +1.0 s
        self.assertEqual(ctrl.current_scan_waypoint_rad, -0.65)
        run_ticks(ctrl, clock, 50)  # +2.0 s, still dwelling
        self.assertEqual(ctrl.current_scan_waypoint_rad, -0.65)
        run_ticks(ctrl, clock, 30)  # past 2.5 s dwell -> next waypoint
        self.assertEqual(ctrl.current_scan_waypoint_rad, 0.0)
        # Motion stays smooth and bounded while scanning.
        for t in run_ticks(ctrl, clock, 50):
            self.assertLessEqual(abs(t.head_yaw_rad), 0.55 + EPS)
            self.assertLessEqual(abs(t.body_yaw_rad), 1.40 + EPS)
        # A face detection yields immediately: mode flips to face_lock.
        ctrl.observe_face(0.3, 0.0, detected=True)
        t = ctrl.step(DT)
        self.assertEqual(t.mode, "face_lock")
        last = run_ticks(ctrl, clock, 30)[-1]  # let the nudge settle
        self.assertEqual(last.mode, "face_lock")
        self.assertAlmostEqual(last.head_yaw_rad, -0.45 * 0.3, places=6)


if __name__ == "__main__":
    unittest.main()
