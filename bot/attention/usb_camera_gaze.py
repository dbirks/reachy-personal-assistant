"""Lightweight USB-camera gaze provider (no GStreamer, no frame persistence).

Reachy Mini's USB camera is exposed directly as V4L2 (e.g. ``/dev/video2``)
and can be polled at low FPS.  Detection prefers the bundled Pollen Robotics
YuNet ONNX face detector (``reachy_mini.vision.face_detector.FaceDetector``) and
automatically falls back to OpenCV's Haar cascade when YuNet is unavailable.
This provider keeps a tiny CPU footprint: frames are downscaled to <= 640 px
wide, processed by a single daemon thread, and are never written to disk.
Every failure mode degrades to "no face" instead of raising.

Reachy Mini ships an ultra-wide (~120 deg) lens, so at a normal desk distance
(~1 m) a face occupies only ~4-5 % of the frame width.  The detection width
and default ``min_face_ratio`` are tuned for that geometry: 640 px keeps the
detector crisp while 0.025 lets desk-distance faces count as "looking".
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .gaze_source import GazeReading

_LOGGER = logging.getLogger(__name__)


def discover_reachy_camera_device(
    v4l_dir: Path | str = "/sys/class/video4linux",
) -> str | None:
    """Return ``/dev/videoN`` for the first Reachy camera device, or None.

    Scans sorted ``video*`` entries under ``v4l_dir`` and reads each entry's
    ``name`` file.  The first entry whose name contains "reachy" *and*
    "camera" (case-insensitive) wins; otherwise the first entry containing
    "reachy" is returned as a fallback.  Missing/unreadable directories and
    no-match cases return ``None``.
    """
    root = Path(v4l_dir)
    if not root.is_dir():
        return None
    try:
        entries = sorted(root.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return None
    fallback: str | None = None
    for entry in entries:
        if not entry.name.startswith("video"):
            continue
        try:
            name = (entry / "name").read_text(errors="replace").strip().lower()
        except OSError:
            continue
        if "reachy" not in name:
            continue
        if "camera" in name:
            return f"/dev/{entry.name}"
        if fallback is None:
            fallback = f"/dev/{entry.name}"
    return fallback


class UsbCameraGazeProvider:
    """Low-FPS :class:`~attention.gaze_source.GazeProvider` from a USB webcam.

    Implements the ``GazeProvider`` protocol (``current_gaze() ->
    GazeReading``) on top of plain V4L2 via OpenCV.  ``start()`` spawns one
    daemon thread that polls ``poll_hz`` frames per second; ``current_gaze()``
    is a non-blocking O(1) read of the latest result and expires stale faces
    after ``stale_after_s`` seconds.
    """

    #: Frames are downscaled to this width (or less) before detection.
    MAX_WIDTH = 640

    def __init__(
        self,
        device: str | int | None = None,
        *,
        poll_hz: float = 3.0,
        max_offset: float = 0.65,
        min_face_ratio: float = 0.025,
        stale_after_s: float = 1.5,
        score_threshold: float = 0.5,
        capture_factory: Callable[[Any], Any] | None = None,
        detector: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.device = device
        self.poll_hz = max(float(poll_hz), 0.1)
        self.max_offset = float(max_offset)
        self.min_face_ratio = float(min_face_ratio)
        self.stale_after_s = float(stale_after_s)
        self.score_threshold = float(score_threshold)
        self._capture_factory = capture_factory
        self._detector = detector
        #: "yunet", "haar", or None until a detector is loaded/injected.
        self._detector_kind: str | None = None
        self._clock = clock
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture: Any | None = None
        self._last_reading = GazeReading()
        self._last_state: tuple[bool, bool] = (False, False)
        self._running = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> bool:
        """Open the camera and start polling.  Idempotent; never raises."""
        if self._running:
            return True
        device = self.device
        if device is None:
            device = discover_reachy_camera_device()
        if device is None:
            return False
        capture = None
        try:
            capture = self._open_capture(device)
            if capture is None:
                return False
            if self._detector is None and not self._load_detector():
                capture.release()
                return False
            self._capture = capture
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop, name="usb-camera-gaze", daemon=True
            )
            self._thread.start()
            self._running = True
            _LOGGER.info(
                "UsbCameraGazeProvider started on %s using %s detector",
                device,
                self._detector_kind or "injected",
            )
            return True
        except Exception:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            return False

    def _open_capture(self, device: str | int) -> Any | None:
        if self._capture_factory is not None:
            capture = self._capture_factory(device)
        else:
            import cv2

            capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not capture.isOpened():
                try:
                    capture.release()
                except Exception:
                    pass
                capture = cv2.VideoCapture(device)
            if capture is not None and capture.isOpened():
                # Keep V4L2 returning the freshest frame, never a stale
                # multi-frame buffer (best-effort; not all backends
                # support CAP_PROP_BUFFERSIZE).
                try:
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
        if capture is None or not capture.isOpened():
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            return None
        return capture

    def _load_detector(self) -> bool:
        """Prefer the bundled YuNet detector; fall back to a Haar cascade."""
        if self._try_load_yunet():
            return True
        return self._try_load_haar()

    def _try_load_yunet(self) -> bool:
        """Instantiate Pollen Robotics' YuNet detector, or return False."""
        try:
            from reachy_mini.vision.face_detector import FaceDetector

            detector = FaceDetector(score_threshold=self.score_threshold)
            self._detector = detector
            self._detector_kind = "yunet"
            return True
        except Exception:
            return False

    def _try_load_haar(self) -> bool:
        """Load OpenCV's bundled frontal-face Haar cascade, or return False."""
        try:
            import cv2

            cascade_path = (
                str(cv2.data.haarcascades) + "haarcascade_frontalface_default.xml"
            )
            detector = cv2.CascadeClassifier(cascade_path)
            if detector.empty():
                return False
            self._detector = detector
            self._detector_kind = "haar"
            return True
        except Exception:
            return False

    def _poll_loop(self) -> None:
        interval = 1.0 / self.poll_hz
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception:
                pass  # degrade silently; staleness handles any gap
            self._stop_event.wait(interval)

    def close(self) -> None:
        """Stop the poll thread, release the capture, and clear state."""
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        capture = self._capture
        self._capture = None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        with self._lock:
            self._last_reading = GazeReading()
            self._last_state = (False, False)
        self._running = False

    def __enter__(self) -> "UsbCameraGazeProvider":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # -- sampling ----------------------------------------------------------

    def poll_once(self) -> GazeReading:
        """Read and analyse one frame synchronously.  Never persists frames."""
        now = self._clock()
        reading = GazeReading(timestamp=now)
        capture = self._capture
        if capture is not None and self._detector is not None:
            try:
                ok, frame = capture.read()
            except Exception:
                ok, frame = False, None
            if ok and frame is not None:
                reading = self._analyze(frame, now)
        changed = False
        with self._lock:
            self._last_reading = reading
            state = (reading.face_detected, reading.looking_at_robot)
            if state != self._last_state:
                self._last_state = state
                changed = True
        if changed:
            # Privacy-safe: booleans and rounded coordinates only, never frames.
            _LOGGER.info(
                "usb gaze state: face_detected=%s looking_at_robot=%s x=%s y=%s",
                reading.face_detected,
                reading.looking_at_robot,
                None if reading.x is None else round(reading.x, 2),
                None if reading.y is None else round(reading.y, 2),
            )
        return reading

    def _analyze(self, frame: Any, now: float) -> GazeReading:
        import cv2

        small = frame
        height, width = small.shape[:2]
        if width > self.MAX_WIDTH:
            new_width = self.MAX_WIDTH
            new_height = max(1, int(round(height * new_width / width)))
            small = cv2.resize(
                small, (new_width, new_height), interpolation=cv2.INTER_AREA
            )
            height, width = small.shape[:2]
        if width <= 0 or height <= 0:
            return GazeReading(timestamp=now)
        detector = self._detector
        if detector is None:
            return GazeReading(timestamp=now)
        if hasattr(detector, "detect"):
            return self._analyze_yunet(small, now)
        if hasattr(detector, "detectMultiScale"):
            gray = small
            if getattr(gray, "ndim", 2) == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(24, 24)
            )
            if faces is None or len(faces) == 0:
                return GazeReading(timestamp=now)
            largest = max(faces, key=lambda face: face[2] * face[3])
            fx, fy, fw, fh = (float(value) for value in largest[:4])
            x = ((fx + fw / 2.0) / width) * 2.0 - 1.0
            y = ((fy + fh / 2.0) / height) * 2.0 - 1.0
            face_ratio = fw / width
            looking = (
                abs(x) <= self.max_offset
                and abs(y) <= self.max_offset
                and face_ratio >= self.min_face_ratio
            )
            return GazeReading(True, looking, x, y, now)
        return GazeReading(timestamp=now)

    def _analyze_yunet(self, frame_bgr: Any, now: float) -> GazeReading:
        """Geometry for YuNet-style detectors returning ``Face`` objects."""
        import cv2

        if getattr(frame_bgr, "ndim", 2) == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        faces = self._detector.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return GazeReading(timestamp=now)
        height, width = frame_bgr.shape[:2]
        largest = max(faces, key=lambda face: face.bbox[2] * face.bbox[3])
        fx, fy, fw, fh = (float(value) for value in largest.bbox)
        cx = fx + fw / 2.0
        cy = fy + fh / 2.0
        x = (cx / width) * 2.0 - 1.0
        y = (cy / height) * 2.0 - 1.0
        face_ratio = fw / width
        frontal_pose = True
        left_eye = getattr(largest, "left_eye", None)
        right_eye = getattr(largest, "right_eye", None)
        nose = getattr(largest, "nose", None)
        if left_eye is not None and right_eye is not None and nose is not None:
            eye_mid_x = (float(left_eye[0]) + float(right_eye[0])) / 2.0
            frontal_pose = abs(float(nose[0]) - eye_mid_x) <= 0.35 * max(1.0, fw)
        looking = (
            abs(x) <= self.max_offset
            and abs(y) <= self.max_offset
            and face_ratio >= self.min_face_ratio
            and frontal_pose
        )
        return GazeReading(True, looking, x, y, now)

    def current_gaze(self) -> GazeReading:
        """Thread-safe, non-blocking latest reading with staleness expiry."""
        with self._lock:
            reading = self._last_reading
        if (
            reading.face_detected
            and self._clock() - reading.timestamp > self.stale_after_s
        ):
            return GazeReading()
        return reading