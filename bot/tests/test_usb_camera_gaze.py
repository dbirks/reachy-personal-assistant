"""Offline deterministic tests for the USB camera gaze provider.

These tests never open real ``/dev/video*`` hardware: all capture objects and
face detectors are fakes injected through ``capture_factory`` / ``detector``.
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention.gaze_source import GazeReading
from attention.usb_camera_gaze import (
    UsbCameraGazeProvider,
    discover_reachy_camera_device,
)


def make_frame(width: int = 640, height: int = 480) -> np.ndarray:
    return np.zeros((height, width), dtype=np.uint8)


class FakeCapture:
    def __init__(self, frames=(), opened: bool = True):
        self._frames = list(frames)
        self._opened = opened
        self.release_calls = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self):
        self.release_calls += 1


class BlockAfterFramesCapture(FakeCapture):
    """Like FakeCapture but blocks in read() once frames run out."""

    def __init__(self, frames, gate: threading.Event):
        super().__init__(frames)
        self._gate = gate

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        self._gate.wait(timeout=5.0)
        return False, None


class FakeDetector:
    def __init__(self, faces=None):
        self.faces = [] if faces is None else faces
        self.calls = 0
        self.last_shape = None

    def detectMultiScale(self, image, **kwargs):
        self.calls += 1
        self.last_shape = image.shape
        return self.faces


class FakeFace:
    """Mimics ``reachy_mini.vision.face_detector.Face`` (bbox + landmarks)."""

    def __init__(self, bbox, left_eye, right_eye, nose, score: float = 0.9):
        self.bbox = bbox
        self.left_eye = left_eye
        self.right_eye = right_eye
        self.nose = nose
        self.score = score


class FakeYunetDetector:
    """YuNet-style detector: ``detect(bgr) -> sequence of Face-like objects``."""

    def __init__(self, faces=()):
        self.faces = list(faces)
        self.calls = 0
        self.last_shape = None

    def detect(self, frame_bgr):
        self.calls += 1
        self.last_shape = frame_bgr.shape
        return self.faces


class FakeClock:
    def __init__(self, now: float = 100.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class DiscoverReachyCameraDeviceTests(unittest.TestCase):
    def _fake_v4l(self, entries: dict[str, str]) -> Path:
        root = Path(self.enterContext(TemporaryDirectory()))
        for name, label in entries.items():
            entry = root / name
            entry.mkdir()
            (entry / "name").write_text(label)
        return root

    def test_finds_lowest_reachy_camera_index(self):
        root = self._fake_v4l(
            {
                "video0": "HD Pro Webcam",
                "video1": "USB 2.0 Camera",
                "video2": "Reachy Mini Camera",
                "video3": "Reachy Mini Audio",
            }
        )
        self.assertEqual(discover_reachy_camera_device(root), "/dev/video2")

    def test_match_is_case_insensitive(self):
        root = self._fake_v4l({"video5": "REACHY MINI CAMERA"})
        self.assertEqual(discover_reachy_camera_device(root), "/dev/video5")

    def test_falls_back_to_reachy_without_camera_word(self):
        root = self._fake_v4l(
            {"video0": "Reachy Mini Dock", "video1": "Reachy Mini Sensor"}
        )
        self.assertEqual(discover_reachy_camera_device(root), "/dev/video0")

    def test_returns_none_when_no_reachy_device(self):
        root = self._fake_v4l({"video0": "HD Pro Webcam", "video1": "USB Camera"})
        self.assertIsNone(discover_reachy_camera_device(root))

    def test_returns_none_for_missing_directory(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "nope"
        self.assertIsNone(discover_reachy_camera_device(root))


class PollOnceGeometryTests(unittest.TestCase):
    def _provider(self, faces, frame=None, **overrides):
        frame = make_frame() if frame is None else frame
        capture = FakeCapture([frame])
        detector = FakeDetector(faces)
        provider = UsbCameraGazeProvider(
            device="/dev/fake-video",
            capture_factory=lambda device: capture,
            detector=detector,
            clock=FakeClock(),
            **overrides,
        )
        # Inject without start() so geometry assertions stay deterministic.
        provider._capture = capture
        provider._detector = detector
        return provider, capture, detector

    def test_centered_face_is_looking_at_robot(self):
        # 640x480 frame is at MAX_WIDTH, so no downscale; face centred.
        provider, _, detector = self._provider(np.array([[270, 190, 100, 100]]))
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertTrue(reading.looking_at_robot)
        self.assertAlmostEqual(reading.x, 0.0, places=6)
        self.assertAlmostEqual(reading.y, 0.0, places=6)
        self.assertEqual(detector.last_shape, (480, 640))  # grayscale, full width

    def test_color_frames_are_converted(self):
        color = np.zeros((480, 640, 3), dtype=np.uint8)
        provider, _, detector = self._provider(
            np.array([[270, 190, 100, 100]]), frame=color
        )
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertEqual(detector.last_shape, (480, 640))

    def test_off_center_face_not_looking(self):
        # centre x = 530/640 -> x = 0.65625 > max_offset (0.65 default)
        provider, _, _ = self._provider(np.array([[500, 100, 60, 60]]))
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertFalse(reading.looking_at_robot)
        self.assertGreater(abs(reading.x), 0.45)

    def test_tiny_distant_face_not_looking(self):
        # width ratio 20/640 = 0.03125; below the explicit 0.08 threshold
        # (the 0.025 default accepts it, so pin the stricter value here).
        provider, _, _ = self._provider(
            np.array([[150, 100, 20, 20]]), min_face_ratio=0.08
        )
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertFalse(reading.looking_at_robot)

    def test_largest_face_wins(self):
        faces = np.array([[10, 10, 20, 20], [270, 190, 100, 100]])
        provider, _, _ = self._provider(faces)
        reading = provider.poll_once()
        self.assertAlmostEqual(reading.x, 0.0, places=6)  # the big centred face
        self.assertTrue(reading.looking_at_robot)

    def test_no_faces(self):
        provider, _, _ = self._provider([])
        reading = provider.poll_once()
        self.assertFalse(reading.face_detected)
        self.assertFalse(reading.looking_at_robot)
        self.assertIsNone(reading.x)
        self.assertIsNone(reading.y)


class StalenessTests(unittest.TestCase):
    def test_stale_face_expires_to_empty_reading(self):
        clock = FakeClock()
        gate = threading.Event()
        capture = BlockAfterFramesCapture([make_frame()], gate)
        detector = FakeDetector(np.array([[110, 70, 100, 100]]))
        provider = UsbCameraGazeProvider(
            device="/dev/fake-video",
            poll_hz=20.0,
            stale_after_s=1.5,
            capture_factory=lambda device: capture,
            detector=detector,
            clock=clock,
        )
        self.assertTrue(provider.start())
        try:
            self.assertTrue(
                wait_for(lambda: provider.current_gaze().face_detected),
                "thread never produced a face reading",
            )
            self.assertTrue(provider.current_gaze().looking_at_robot)
            clock.now += 2.0  # past stale_after_s
            stale = provider.current_gaze()
            self.assertFalse(stale.face_detected)
            self.assertFalse(stale.looking_at_robot)
            self.assertIsNone(stale.x)
            self.assertIsNone(stale.y)
        finally:
            gate.set()
            provider.close()


class DegradedStartTests(unittest.TestCase):
    def test_unopened_capture_returns_false_without_raising(self):
        capture = FakeCapture(opened=False)
        seen = []

        def factory(device):
            seen.append(device)
            return capture

        provider = UsbCameraGazeProvider(
            device="/dev/fake-video", capture_factory=factory
        )
        self.assertFalse(provider.start())
        self.assertEqual(seen, ["/dev/fake-video"])
        self.assertEqual(capture.release_calls, 1)
        self.assertEqual(provider.current_gaze(), GazeReading())

    def test_factory_exception_returns_false(self):
        def factory(device):
            raise OSError("no such device")

        provider = UsbCameraGazeProvider(device="/dev/fake-video", capture_factory=factory)
        self.assertFalse(provider.start())
        self.assertEqual(provider.current_gaze(), GazeReading())

    def test_no_device_discovered_returns_false(self):
        with patch(
            "attention.usb_camera_gaze.discover_reachy_camera_device",
            return_value=None,
        ):
            provider = UsbCameraGazeProvider()
            self.assertFalse(provider.start())
        self.assertEqual(provider.current_gaze(), GazeReading())


class ThreadLifecycleTests(unittest.TestCase):
    def test_start_polls_in_background_and_close_releases(self):
        frames = [make_frame() for _ in range(4)]
        capture = FakeCapture(frames)
        detector = FakeDetector(np.array([[110, 70, 100, 100]]))
        opened = []

        def factory(device):
            opened.append(device)
            return capture

        provider = UsbCameraGazeProvider(
            device="/dev/fake-video",
            poll_hz=50.0,
            capture_factory=factory,
            detector=detector,
        )
        self.assertTrue(provider.start())
        self.assertTrue(provider.start())  # idempotent
        self.assertEqual(opened, ["/dev/fake-video"])
        thread = provider._thread
        self.assertTrue(thread.is_alive())
        try:
            self.assertTrue(wait_for(lambda: detector.calls >= 2))
            self.assertTrue(provider.current_gaze().face_detected)
        finally:
            provider.close()
        self.assertFalse(thread.is_alive())
        self.assertIsNone(provider._thread)
        self.assertEqual(capture.release_calls, 1)
        self.assertEqual(provider.current_gaze(), GazeReading())
        provider.close()  # second close is a safe no-op
        self.assertEqual(capture.release_calls, 1)

    def test_context_manager_starts_and_closes(self):
        capture = FakeCapture([make_frame()])
        detector = FakeDetector([])
        with UsbCameraGazeProvider(
            device="/dev/fake-video",
            poll_hz=20.0,
            capture_factory=lambda device: capture,
            detector=detector,
        ) as provider:
            self.assertTrue(provider.start())
            self.assertTrue(wait_for(lambda: detector.calls >= 1))
        self.assertEqual(capture.release_calls, 1)
        self.assertIsNone(provider._thread)
        self.assertEqual(provider.current_gaze(), GazeReading())


class YunetGeometryTests(unittest.TestCase):
    """Geometry for injected YuNet-style detectors (``detect`` + Face objects)."""

    def _provider(self, faces):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)  # color BGR frame
        capture = FakeCapture([frame])
        detector = FakeYunetDetector(faces)
        provider = UsbCameraGazeProvider(
            device="/dev/fake-video",
            capture_factory=lambda device: capture,
            detector=detector,
            clock=FakeClock(),
        )
        provider._capture = capture
        provider._detector = detector
        return provider, detector

    def test_centered_frontal_face_is_looking(self):
        # 640x480 frame is at MAX_WIDTH, so no downscale; face centred.
        face = FakeFace(
            bbox=(270.0, 190.0, 100.0, 100.0),
            left_eye=(295.0, 220.0),
            right_eye=(345.0, 220.0),
            nose=(320.0, 250.0),  # symmetric: on the eye midpoint
        )
        provider, detector = self._provider([face])
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertTrue(reading.looking_at_robot)
        self.assertAlmostEqual(reading.x, 0.0, places=6)
        self.assertAlmostEqual(reading.y, 0.0, places=6)
        self.assertEqual(detector.last_shape, (480, 640, 3))  # BGR, full width

    def test_wide_angle_desk_distance_face_is_looking(self):
        # Reachy Mini's ~120 deg lens: at ~1 m a face is only ~4.4 % of the
        # frame width (fw=28 on the 640x360 downscaled frame) -- the old
        # 0.05 min_face_ratio rejected this; the 0.025 default accepts it.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        capture = FakeCapture([frame])
        detector = FakeYunetDetector(
            [
                FakeFace(
                    bbox=(306.0, 166.0, 28.0, 28.0),  # centred in 640x360
                    left_eye=(313.0, 174.0),
                    right_eye=(327.0, 174.0),
                    nose=(320.0, 182.0),
                    score=0.884,
                )
            ]
        )
        provider = UsbCameraGazeProvider(
            device="/dev/fake-video",
            capture_factory=lambda device: capture,
            detector=detector,
            clock=FakeClock(),
        )
        provider._capture = capture
        provider._detector = detector
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertTrue(reading.looking_at_robot)
        self.assertAlmostEqual(reading.x, 0.0, places=6)
        self.assertAlmostEqual(reading.y, 0.0, places=6)
        self.assertEqual(detector.last_shape, (360, 640, 3))  # downscaled BGR

    def test_profile_face_detected_but_not_looking(self):
        face = FakeFace(
            bbox=(270.0, 190.0, 100.0, 100.0),
            left_eye=(295.0, 220.0),
            right_eye=(345.0, 220.0),
            nose=(365.0, 250.0),  # 45 px off midpoint > 0.35 * 100 -> turned
        )
        provider, _ = self._provider([face])
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertFalse(reading.looking_at_robot)

    def test_largest_face_wins(self):
        small = FakeFace(
            bbox=(10.0, 10.0, 20.0, 20.0),
            left_eye=(14.0, 16.0),
            right_eye=(26.0, 16.0),
            nose=(20.0, 24.0),
        )
        big = FakeFace(
            bbox=(270.0, 190.0, 100.0, 100.0),
            left_eye=(295.0, 220.0),
            right_eye=(345.0, 220.0),
            nose=(320.0, 250.0),
        )
        provider, _ = self._provider([small, big])
        reading = provider.poll_once()
        self.assertAlmostEqual(reading.x, 0.0, places=6)  # the big centred face
        self.assertTrue(reading.looking_at_robot)

    def test_missing_landmarks_treated_as_frontal(self):
        face = FakeFace(
            bbox=(270.0, 190.0, 100.0, 100.0),
            left_eye=None,
            right_eye=None,
            nose=None,
        )
        provider, _ = self._provider([face])
        reading = provider.poll_once()
        self.assertTrue(reading.face_detected)
        self.assertTrue(reading.looking_at_robot)

    def test_no_faces(self):
        provider, _ = self._provider([])
        reading = provider.poll_once()
        self.assertFalse(reading.face_detected)
        self.assertIsNone(reading.x)


class DetectorSelectionTests(unittest.TestCase):
    """Auto-selection: prefer bundled YuNet, fall back to Haar on failure."""

    def test_yunet_preferred_when_available(self):
        capture = FakeCapture([np.zeros((480, 640, 3), dtype=np.uint8)])
        fake = FakeYunetDetector()
        with patch(
            "reachy_mini.vision.face_detector.FaceDetector", return_value=fake
        ) as ctor:
            provider = UsbCameraGazeProvider(
                device="/dev/fake-video",
                capture_factory=lambda device: capture,
                clock=FakeClock(),
            )
            self.assertTrue(provider.start())
        try:
            self.assertEqual(provider._detector_kind, "yunet")
            self.assertIs(provider._detector, fake)
            ctor.assert_called_once_with(score_threshold=0.5)
        finally:
            provider.close()

    def test_yunet_constructor_failure_falls_back_to_haar(self):
        capture = FakeCapture([make_frame()])
        with patch(
            "reachy_mini.vision.face_detector.FaceDetector",
            side_effect=RuntimeError("model unavailable"),
        ):
            provider = UsbCameraGazeProvider(
                device="/dev/fake-video",
                capture_factory=lambda device: capture,
                clock=FakeClock(),
            )
            self.assertTrue(provider.start())
        try:
            self.assertEqual(provider._detector_kind, "haar")
            self.assertTrue(hasattr(provider._detector, "detectMultiScale"))
        finally:
            provider.close()

    def test_custom_score_threshold_reaches_yunet(self):
        capture = FakeCapture([np.zeros((480, 640, 3), dtype=np.uint8)])
        fake = FakeYunetDetector()
        with patch(
            "reachy_mini.vision.face_detector.FaceDetector", return_value=fake
        ) as ctor:
            provider = UsbCameraGazeProvider(
                device="/dev/fake-video",
                score_threshold=0.75,
                capture_factory=lambda device: capture,
                clock=FakeClock(),
            )
            self.assertTrue(provider.start())
        try:
            ctor.assert_called_once_with(score_threshold=0.75)
        finally:
            provider.close()


if __name__ == "__main__":
    unittest.main()